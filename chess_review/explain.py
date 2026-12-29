"""Ask Claude to turn verified engine facts into plain-English explanations."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import anthropic

from .facts import CriticalMoment

log = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"
# List prices in USD per million tokens, used only for the rough cost estimate that gets logged.
PRICE_IN, PRICE_OUT = 4.0, 20.0
MAX_TOKENS = 32_000
# If the model declines a request, the API retries it on a fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Piece moves, captures and castling. Plain pawn pushes ("e4") are left out because they read the same as square names.
SAN_RE = re.compile(
    r"(?<![A-Za-z0-9])(O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[QRBN])?)(?![A-Za-z0-9])"
)

SYSTEM_PROMPT = """\
You are a chess coach reviewing one of your student's online games. The student is a club player who wants to \
understand why their moves were wrong, not just which move the engine preferred.

For each critical moment you get verified data: the position, the list of pieces, the move the student played, \
the engine's best move and lines, how the student's winning chances changed, and facts computed by a chess library.

How to explain:
- Lead with the concrete reason the played move is worse: what it allowed, what it stopped protecting, what it \
walked into, or what it missed. Tie it to the opponent's best reply when that reply is the point.
- If the played move looks harmless (a quiet move), say exactly what it changed: which piece lost a defender, \
which square or line opened, what the opponent can now do that they could not do before.
- Then explain the idea behind the better move in plain words: the plan or the threat, not just the move.
- Finish with one short lesson the student can reuse in other games, such as a habit or a question to ask \
themselves before moving.
- Mention the clock only if the facts show little time left or a very fast move.
- Speak to the student as "you". No engine jargon such as centipawns or "+1.3"; winning chances in percent are fine.
- Aim for 60 to 120 words per moment.

Accuracy rules, which matter more than style:
- The engine lines and the listed facts are the ground truth. Do not calculate your own variations.
- Only mention moves that appear in the lines given for that moment. Write moves in standard algebraic notation \
(Nxe5, O-O, exd5).
- Describe pieces by name and square ("your knight on f3"), and check the piece list before saying where a piece is.
- If the data does not show why a move is bad, describe what the engine line shows instead of inventing a reason.

After the moments, write a summary of two to four sentences about the patterns across this game."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "moments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ply": {"type": "integer"},
                    "headline": {"type": "string"},
                    "why_played_move_is_worse": {"type": "string"},
                    "idea_behind_better_move": {"type": "string"},
                    "lesson": {"type": "string"},
                },
                "required": ["ply", "headline", "why_played_move_is_worse", "idea_behind_better_move", "lesson"],
                "additionalProperties": False,
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["moments", "summary"],
    "additionalProperties": False,
}


class ExplainError(RuntimeError):
    """The Claude API call failed or returned something unusable."""


CREDENTIAL_ENV_VARS = (
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
    "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE",
)


def credentials_available() -> bool:
    """Cheap check so a missing key fails before the slow engine run. Mirrors where the SDK looks."""
    if any(os.environ.get(name) for name in CREDENTIAL_ENV_VARS):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()  # profiles saved by `ant auth login`


@dataclass(frozen=True)
class GameContext:
    player: str
    color: str
    rating: int | None
    opponent: str
    opponent_rating: int | None
    time_control: str
    result: str


@dataclass
class Explanation:
    ply: int
    headline: str
    why: str
    idea: str
    lesson: str
    unverified_moves: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join((self.headline, self.why, self.idea, self.lesson))


@dataclass
class Review:
    model: str
    plies: list[int]
    summary: str
    explanations: dict[int, Explanation]
    input_tokens: int = 0
    output_tokens: int = 0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["explanations"] = [asdict(e) for e in self.explanations.values()]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Review:
        explanations = {e["ply"]: Explanation(**e) for e in data.get("explanations", [])}
        return cls(
            model=data["model"],
            plies=list(data["plies"]),
            summary=data.get("summary", ""),
            explanations=explanations,
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
        )

    @property
    def estimated_cost_usd(self) -> float:
        return (self.input_tokens * PRICE_IN + self.output_tokens * PRICE_OUT) / 1_000_000


def unknown_moves(text: str, allowed: set[str]) -> list[str]:
    """Moves named in `text` that do not appear in the engine lines (or as a piece on the board)."""
    return sorted({token for token in SAN_RE.findall(text) if token not in allowed})


def build_prompt(moments: list[CriticalMoment], ctx: GameContext) -> str:
    rating = f", rated {ctx.rating}" if ctx.rating else ""
    opponent_rating = f", rated {ctx.opponent_rating}" if ctx.opponent_rating else ""
    parts = [
        f"Game: {ctx.player} (the student, playing {ctx.color}{rating}) against {ctx.opponent}{opponent_rating}. "
        f"Time control: {ctx.time_control}. Result for the student: {ctx.result}.",
        f"There are {len(moments)} critical moments. Return exactly one entry per moment, using its ply number.",
    ]
    for i, m in enumerate(moments, 1):
        lines = [
            f"## Moment {i} (ply {m.ply}): the student played {m.move_label}{m.played_san}, a {m.label}",
            f"Position before the move (FEN): {m.fen_before}",
            f"Student's pieces ({ctx.color}): {m.my_pieces}",
            f"Opponent's pieces: {m.their_pieces}",
            f"Student's winning chance: {m.win_before:.0f}% before the move, {m.win_after:.0f}% after it.",
            f"Engine's best move: {m.best_san}. Engine line: {m.best_line}",
        ]
        if m.alternatives:
            lines.append("Other engine candidates: " + "; ".join(m.alternatives))
        lines.append(f"Engine line after the student's move: {m.refutation_line or '(game over)'}")
        lines.append("Facts computed by a chess library:")
        lines.extend(f"- {fact}" for fact in m.facts or ["(none beyond the engine lines)"])
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _final_text(content: list) -> str:
    # With fallbacks, a declined attempt can leave partial text before a "fallback" block; keep only what follows it.
    chunks: list[str] = []
    for block in content:
        if block.type == "fallback":
            chunks = []
        elif block.type == "text":
            chunks.append(block.text)
    return "".join(chunks)


def _call(client: anthropic.Anthropic | None, prompt: str, effort: str) -> tuple[dict, int, int]:
    try:
        client = client or anthropic.Anthropic()
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            system=SYSTEM_PROMPT,
            thinking={"type": "adaptive"},
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            response = stream.get_final_message()
    except anthropic.AuthenticationError as e:
        raise ExplainError("The Claude API rejected the key. Set ANTHROPIC_API_KEY to a valid key.") from e
    except anthropic.PermissionDeniedError as e:
        raise ExplainError(f"This API key is not allowed to use {MODEL}.") from e
    except anthropic.NotFoundError as e:
        raise ExplainError(f"Model {MODEL} was not found for this account.") from e
    except anthropic.RateLimitError as e:
        raise ExplainError("Rate-limited by the Claude API; wait a minute and retry.") from e
    except anthropic.BadRequestError as e:
        raise ExplainError(f"The Claude API rejected the request: {e.message}") from e
    except anthropic.APIStatusError as e:
        raise ExplainError(f"Claude API error {e.status_code}; retry later.") from e
    except anthropic.APIConnectionError as e:
        raise ExplainError("Could not reach the Claude API; check your internet connection.") from e
    except anthropic.AnthropicError as e:
        raise ExplainError(f"Could not call the Claude API: {e}") from e
    except TypeError as e:
        # The SDK raises TypeError when it cannot resolve any credentials.
        raise ExplainError(f"Could not set up the Claude API client: {e}") from e

    log.debug("Claude request id: %s", response._request_id)
    if response.stop_reason == "refusal":
        raise ExplainError("Claude declined this request. Try again, or review fewer moments.")
    if response.stop_reason == "max_tokens":
        raise ExplainError("Claude's answer was cut off. Review fewer moments with --max-moments.")
    try:
        data = json.loads(_final_text(response.content))
    except json.JSONDecodeError as e:
        raise ExplainError("Claude returned malformed JSON.") from e
    return data, response.usage.input_tokens, response.usage.output_tokens


def _to_review(data: dict, moments: list[CriticalMoment], tokens_in: int, tokens_out: int) -> Review:
    by_ply = {m.ply: m for m in moments}
    explanations: dict[int, Explanation] = {}
    for item in data.get("moments", []):
        moment = by_ply.get(item.get("ply"))
        if moment is None:
            continue
        explanation = Explanation(
            ply=moment.ply,
            headline=item["headline"].strip(),
            why=item["why_played_move_is_worse"].strip(),
            idea=item["idea_behind_better_move"].strip(),
            lesson=item["lesson"].strip(),
        )
        explanation.unverified_moves = unknown_moves(explanation.text, moment.allowed_moves)
        explanations[moment.ply] = explanation
    return Review(MODEL, [m.ply for m in moments], data.get("summary", "").strip(), explanations, tokens_in, tokens_out)


def _problems(review: Review) -> list[str]:
    return sorted({move for e in review.explanations.values() for move in e.unverified_moves})


def explain_moments(
    moments: list[CriticalMoment],
    ctx: GameContext,
    *,
    effort: str = "high",
    client: anthropic.Anthropic | None = None,
) -> Review:
    """One Claude call for the whole game. Retries once if an explanation names moves outside the engine lines."""
    if not moments:
        return Review(MODEL, [], "No significant mistakes in this game.", {})
    prompt = build_prompt(moments, ctx)
    data, tokens_in, tokens_out = _call(client, prompt, effort)
    review = _to_review(data, moments, tokens_in, tokens_out)

    bad = _problems(review)
    if bad:
        log.warning("Explanation mentioned moves outside the engine lines (%s); asking once more", ", ".join(bad))
        note = (
            f"\n\nA previous draft mentioned moves that are not in the lines provided ({', '.join(bad)}). "
            "Only use moves from each moment's own lines."
        )
        data, more_in, more_out = _call(client, prompt + note, effort)
        retry = _to_review(data, moments, tokens_in + more_in, tokens_out + more_out)
        if len(_problems(retry)) <= len(bad):
            review = retry
        else:
            review.input_tokens, review.output_tokens = retry.input_tokens, retry.output_tokens

    log.info(
        "Claude used %d input and %d output tokens (about $%.2f at list price)",
        review.input_tokens, review.output_tokens, review.estimated_cost_usd,
    )
    return review
