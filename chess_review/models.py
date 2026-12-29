"""Send one prompt to Gemini or Claude and return the JSON text of the answer."""

from __future__ import annotations

import http.client
import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Model id -> provider. The first one is the default. Both Gemini models have a free tier; Claude is always paid.
MODELS = {"gemini-helium": "gemini", "gemini-4-hydrogen": "gemini", "claude-opus-5-5": "claude"}
DEFAULT_MODEL = "gemini-helium"

GEMINI_URL = "https://generativelanguage.googleapis.com/v1/interactions"
GEMINI_KEY_VAR = "GEMINI_API_KEY"
GEMINI_EFFORTS = ("low", "medium", "high", "xhigh")
GEMINI_TIMEOUT_S = 300
GEMINI_BLOCKED_CODES = {
    "safety", "recitation", "language", "prohibited_content", "spii", "blocklist", "content_blocked",
}

CLAUDE_MAX_TOKENS = 32_000
# List prices in USD per million tokens, used only for the rough cost estimate that gets logged.
CLAUDE_PRICE_IN, CLAUDE_PRICE_OUT = 4.0, 20.0
# If the model declines a request, the API retries it on a fallback model inside the same call.
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
CLAUDE_CREDENTIAL_VARS = (
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
    "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE",
)


class ExplainError(RuntimeError):
    """The model call failed or returned something unusable.

    `retryable` is for trouble before an answer arrived (network, rate limits, server errors). Once a model has
    answered, asking again uses up quota or money, so a bad answer is not retried automatically.
    """

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class UnusableAnswer(ExplainError):
    """The model did reply to this prompt, but declined or gave nothing that can be used. Another prompt may work."""


@dataclass(frozen=True)
class Answer:
    text: str
    input_tokens: int
    output_tokens: int


def missing_credentials(model: str) -> str | None:
    """Cheap check so a missing key fails before the slow engine run. Returns what to set, or None if all is well."""
    if MODELS[model] == "gemini":
        key = os.environ.get(GEMINI_KEY_VAR, "").strip()
        if key and not (key.isascii() and key.isprintable() and " " not in key):
            return f"{GEMINI_KEY_VAR} contains characters that cannot be part of a key. Copy it again."
        if key:
            return None
        return f"No Gemini API key found. Create a free one at aistudio.google.com and set {GEMINI_KEY_VAR}."
    if any(os.environ.get(name) for name in CLAUDE_CREDENTIAL_VARS):
        return None
    if (Path.home() / ".config" / "anthropic").is_dir():  # profiles saved by `ant auth login`
        return None
    return "No Anthropic API key found. Set ANTHROPIC_API_KEY."


def usage_note(model: str, tokens_in: int, tokens_out: int) -> str:
    used = f"{model} used {tokens_in} input and {tokens_out} output tokens"
    if MODELS.get(model) == "claude":
        cost = (tokens_in * CLAUDE_PRICE_IN + tokens_out * CLAUDE_PRICE_OUT) / 1_000_000
        return f"{used} (about ${cost:.2f} at list price)"
    return f"{used} (free unless billing is turned on for your Google project)"


def ask(model: str, *, system: str, prompt: str, schema: dict, effort: str, client: Any = None) -> Answer:
    """One request. `client` is an optional anthropic.Anthropic, used by tests."""
    try:
        if MODELS[model] == "gemini":
            return _ask_gemini(model, system, prompt, schema, effort)
        return _ask_claude(model, system, prompt, schema, effort, client)
    except ExplainError:
        raise
    except Exception as e:
        # For example a reply cut off halfway, which the Claude SDK passes on as a raw transport error.
        log.debug("Unexpected error from %s", model, exc_info=True)
        raise ExplainError(f"The reply from {model} could not be read ({type(e).__name__}).") from e


# --- Gemini -----------------------------------------------------------------------------------------------------------


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """urllib would re-send our headers, API key included, to wherever a redirect points."""

    def redirect_request(self, *args, **kwargs):
        return None


_gemini_opener = urllib.request.build_opener(_NoRedirects)


def _ask_gemini(model: str, system: str, prompt: str, schema: dict, effort: str) -> Answer:
    if effort not in GEMINI_EFFORTS:
        raise ValueError(f"Gemini supports these effort levels: {', '.join(GEMINI_EFFORTS)}")
    problem = missing_credentials(model)
    if problem:
        raise ExplainError(problem)
    key = os.environ[GEMINI_KEY_VAR].strip()
    body = {
        "model": model,
        "system_instruction": system,
        "input": prompt,
        "generation_config": {"thinking_level": effort},
        "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
        "store": False,  # nothing here needs the conversation to be kept on Google's servers
    }
    request = urllib.request.Request(
        GEMINI_URL, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json", "x-goog-api-key": key},
    )
    try:
        with _gemini_opener.open(request, timeout=GEMINI_TIMEOUT_S) as response:
            reply = json.loads(_read(response, key))
    except urllib.error.HTTPError as e:
        raise _gemini_http_error(e, model, key) from e
    except ValueError as e:
        raise ExplainError("Gemini returned a response that is not JSON.", retryable=True) from e
    except (OSError, http.client.HTTPException) as e:
        raise ExplainError(f"Could not reach the Gemini API: {e}", retryable=True) from e
    return _gemini_answer(reply)


def _read(response: Any, key: str) -> str:
    """The reply as text. Error messages can quote the API key, and they end up in logs and emails, so blank it out."""
    return response.read().decode("utf-8", "replace").replace(key, "[API key]")


def _unwrap(payload: Any) -> dict:
    # The live API wraps some error bodies in a one-element list, which the docs do not mention.
    if isinstance(payload, list) and len(payload) == 1:
        payload = payload[0]
    return payload if isinstance(payload, dict) else {}


def _gemini_http_error(error: urllib.error.HTTPError, model: str, key: str) -> ExplainError:
    try:
        raw = _read(error, key)
        detail = _unwrap(json.loads(raw)).get("error") or {}
    except (OSError, ValueError, http.client.HTTPException):
        raw, detail = "", {}
    if not isinstance(detail, dict):
        detail = {}
    message = str(detail.get("message") or f"HTTP {error.code}")[:300]
    if error.code == 401 or "API_KEY_INVALID" in raw:
        return ExplainError(f"The Gemini API rejected the key. Check {GEMINI_KEY_VAR}.")
    if error.code == 403:
        return ExplainError(f"This Gemini key is not allowed to use {model}: {message}")
    if error.code == 404:
        return ExplainError(f"Gemini model {model} was not found: {message}")
    if error.code == 429:
        # Documented as code "quota_exceeded"; the older error format names the quota ("...PerDay...") instead.
        if detail.get("code") == "quota_exceeded" or "PerDay" in raw:
            return ExplainError("Today's free Gemini quota is used up. It resets at midnight Pacific time.")
        return ExplainError("Gemini is rate-limiting requests; wait a minute and retry.", retryable=True)
    if error.code == 408 or error.code >= 500:
        return ExplainError(f"Gemini is having problems (HTTP {error.code}): {message}", retryable=True)
    return ExplainError(f"The Gemini API rejected the request (HTTP {error.code}): {message}")


def _gemini_answer(payload: Any) -> Answer:
    reply = _unwrap(payload)
    status = reply.get("status")
    if status == "incomplete":
        raise UnusableAnswer("Gemini's answer was cut off. Review fewer moments with --max-moments.")
    steps = [s for s in _items(reply.get("steps")) if isinstance(s, dict)]
    problems = [e for e in [reply.get("error"), *_items(reply.get("errors")), *(s.get("error") for s in steps)] if e]
    codes = {str(e.get("code", "")).lower() for e in problems if isinstance(e, dict)}
    if codes & GEMINI_BLOCKED_CODES:
        raise UnusableAnswer(f"Gemini declined this request ({', '.join(sorted(codes & GEMINI_BLOCKED_CODES))}).")
    text = "".join(
        part["text"]
        for step in steps if step.get("type") == "model_output"
        for part in _items(step.get("content"))
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
    )
    if status != "completed" or problems or not text.strip():
        detail = f"; {json.dumps(problems)[:300]}" if problems else ""
        if status == "completed":
            raise UnusableAnswer(f"Gemini's answer cannot be used{detail or '; it is empty'}.")
        raise ExplainError(f"Gemini did not return an answer (status {status!r}{detail}).", retryable=True)
    usage = reply.get("usage")

    def count(name: str) -> int:  # only for the log, so odd usage data must never cost us the answer
        value = usage.get(name) if isinstance(usage, dict) else None
        return value if isinstance(value, int) else 0

    # Thinking tokens are reported separately but count as output.
    return Answer(text, count("total_input_tokens"), count("total_output_tokens") + count("total_thought_tokens"))


def _items(value: Any) -> list:
    return value if isinstance(value, list) else []


# --- Claude -----------------------------------------------------------------------------------------------------------


def _claude_text(content: list) -> str:
    # With fallbacks, a declined attempt can leave partial text before a "fallback" block; keep only what follows it.
    chunks: list[str] = []
    for block in content:
        if block.type == "fallback":
            chunks = []
        elif block.type == "text":
            chunks.append(block.text)
    return "".join(chunks)


def _ask_claude(model: str, system: str, prompt: str, schema: dict, effort: str, client: Any) -> Answer:
    import anthropic  # loaded only when used: it is large, and the default Gemini path does not need it

    try:
        client = client or anthropic.Anthropic()
        with client.beta.messages.stream(
            model=model,
            max_tokens=CLAUDE_MAX_TOKENS,
            betas=[CLAUDE_FALLBACK_BETA],
            fallbacks="default",
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            response = stream.get_final_message()
            log.debug("Claude request id: %s", stream.request_id)
    except anthropic.AuthenticationError as e:
        raise ExplainError("The Claude API rejected the key. Set ANTHROPIC_API_KEY to a valid key.") from e
    except anthropic.PermissionDeniedError as e:
        raise ExplainError(f"This API key is not allowed to use {model}.") from e
    except anthropic.NotFoundError as e:
        raise ExplainError(f"Model {model} was not found for this account.") from e
    except anthropic.RateLimitError as e:
        raise ExplainError("Rate-limited by the Claude API; wait a minute and retry.", retryable=True) from e
    except anthropic.BadRequestError as e:
        raise ExplainError(f"The Claude API rejected the request: {e.message}") from e
    except anthropic.APIStatusError as e:
        raise ExplainError(f"Claude API error {e.status_code}; retry later.", retryable=True) from e
    except anthropic.APIConnectionError as e:
        raise ExplainError("Could not reach the Claude API; check your internet connection.", retryable=True) from e
    except anthropic.AnthropicError as e:
        raise ExplainError(f"Could not call the Claude API: {e}") from e
    except TypeError as e:
        # The SDK raises TypeError when it cannot resolve any credentials.
        raise ExplainError(f"Could not set up the Claude API client: {e}") from e

    if response.stop_reason == "refusal":
        raise UnusableAnswer("Claude declined this request. Try again, or review fewer moments.")
    if response.stop_reason == "max_tokens":
        raise UnusableAnswer("Claude's answer was cut off. Review fewer moments with --max-moments.")
    if response.stop_reason != "end_turn":  # None means the connection ended early, so the text may be half an answer
        raise ExplainError(f"Claude's answer did not finish (stop reason {response.stop_reason}).")
    usage = response.usage
    return Answer(_claude_text(response.content), usage.input_tokens or 0, usage.output_tokens or 0)
