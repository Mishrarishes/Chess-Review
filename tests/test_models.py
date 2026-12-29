"""Real HTTP round trips against a stand-in server on this machine, so the code that reads replies is tested too."""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest import mock

import anthropic

from chess_review import models
from chess_review.models import ExplainError

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}


class StandIn:
    """Serves one canned reply and records the request."""

    def __init__(self, status: int, body: bytes, content_type: str = "application/json", headers: dict | None = None):
        stand_in = self
        self.requests: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                stand_in.requests.append({
                    "path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(sent or "null"),
                })
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST  # urllib follows a redirected POST with a GET

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def gemini_reply(**changes) -> dict:
    return {
        "id": "x", "status": "completed",
        "steps": [
            {"type": "thought", "signature": "s"},
            {"type": "model_output", "content": [{"type": "text", "text": '{"ok":'}, {"type": "text", "text": " true}"}]},
        ],
        "usage": {"total_input_tokens": 40, "total_output_tokens": 30, "total_thought_tokens": 20},
    } | changes


class GeminiTest(unittest.TestCase):
    def ask(self, status: int, reply, effort: str = "high", **server):
        body = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
        with StandIn(status, body, **server) as stand_in, mock.patch.object(models, "GEMINI_URL", stand_in.url + "/v1/interactions"), \
                mock.patch.dict(os.environ, {"GEMINI_API_KEY": "placeholder"}):
            self.stand_in = stand_in
            return models.ask("gemini-helium", system="sys", prompt="hi", schema=SCHEMA, effort=effort)

    def error(self, status: int, reply, **server) -> ExplainError:
        with self.assertRaises(ExplainError) as caught:
            self.ask(status, reply, **server)
        self.assertNotIn("placeholder", str(caught.exception))
        return caught.exception

    def test_success(self):
        answer = self.ask(200, gemini_reply())
        self.assertEqual(answer, models.Answer('{"ok": true}', 40, 50))

    def test_request_has_the_shape_the_official_sdk_sends(self):
        # Captured from google-genai 3.12.0 for the same call.
        self.ask(200, gemini_reply())
        request = self.stand_in.requests[0]
        self.assertEqual(request["path"], "/v1/interactions")
        self.assertEqual(request["headers"]["x-goog-api-key"], "placeholder")
        self.assertEqual(request["body"], {
            "model": "gemini-helium", "input": "hi", "system_instruction": "sys", "store": False,
            "generation_config": {"thinking_level": "high"},
            "response_format": {"type": "text", "mime_type": "application/json", "schema": SCHEMA},
        })

    def test_wrong_key_as_the_live_api_reports_it(self):
        # The live endpoint answers 400 with the error inside a list, not the 401 object the docs show.
        live = [{"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT",
                           "details": [{"reason": "API_KEY_INVALID"}]}}]
        documented = {"error": {"code": "authentication", "message": "bad key"}}
        for status, reply in ((400, live), (401, documented)):
            with self.subTest(status=status):
                error = self.error(status, reply)
                self.assertIn("rejected the key", str(error))
                self.assertFalse(error.retryable)

    def test_daily_quota_is_final_but_minute_limits_are_not(self):
        daily = {"error": {"code": "quota_exceeded", "message": "daily"}}
        daily_old = [{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota",
                                "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}]
        minute = {"error": {"code": "rate_limit_exceeded", "message": "slow down"}}
        self.assertFalse(self.error(429, daily).retryable)
        self.assertNotIsInstance(self.error(429, daily), models.UnusableAnswer)
        self.assertFalse(self.error(429, daily_old).retryable)
        self.assertTrue(self.error(429, minute).retryable)

    def test_server_trouble_is_retryable_and_bad_requests_are_not(self):
        for status, retryable in ((500, True), (503, True), (504, True), (408, True), (400, False), (403, False), (404, False)):
            with self.subTest(status=status):
                self.assertEqual(self.error(status, b"<html>oops</html>").retryable, retryable)

    def test_unusable_replies(self):
        no_text = gemini_reply(steps=[{"type": "thought"}])
        blocked = gemini_reply(steps=[{"type": "model_output", "content": [], "error": {"code": "safety"}}])
        for name, reply, retryable in (
            ("cut off", gemini_reply(status="incomplete"), False),
            ("failed", gemini_reply(status="failed"), True),
            ("no text", no_text, False),
            ("blocked", blocked, False),
            ("empty object", {}, True),
            ("not json", b"hello", True),
        ):
            with self.subTest(name):
                error = self.error(200, reply)
                self.assertEqual(error.retryable, retryable)
                # Trouble with this one answer, as opposed to the key, the quota or the network.
                self.assertEqual(isinstance(error, models.UnusableAnswer), not retryable)

    def test_redirects_are_not_followed(self):
        # Following one would hand the API key to another server.
        with StandIn(200, json.dumps(gemini_reply()).encode()) as elsewhere:
            self.error(302, b"", headers={"Location": elsewhere.url + "/steal"})
            self.assertEqual(elsewhere.requests, [])

    def test_the_key_never_shows_up_in_an_error(self):
        # self.error() checks this for every message; here the server quotes the key back.
        echo = {"error": {"code": "permission_denied", "message": "Consumer 'api_key:placeholder' has been suspended."}}
        for status in (400, 403, 404, 500):
            self.assertIn("[API key]", str(self.error(status, echo)))
        self.assertIn("[API key]", str(self.error(200, gemini_reply(status="failed", errors=[echo["error"]]))))

    def test_odd_extras_do_not_cost_us_the_answer(self):
        for changes in ({"usage": []}, {"usage": {"total_input_tokens": "x"}}, {"usage": None}, {"errors": "none"}):
            with self.subTest(changes):
                self.assertEqual(self.ask(200, gemini_reply(**changes)).text, '{"ok": true}')

    def test_any_shape_of_reply_ends_in_an_answer_or_an_explain_error(self):
        odd = [None, 1, "x", [], {}, [None], [1], {"a": 1}, [{"type": "model_output"}],
               [{"type": "model_output", "content": 5}], [{"type": "model_output", "content": [{"type": "text", "text": 5}]}]]
        for field in ("status", "steps", "usage", "errors", "error"):
            for value in odd:
                with self.subTest(field=field, value=value):
                    try:
                        self.assertEqual(models._gemini_answer(gemini_reply(**{field: value})).text, '{"ok": true}')
                    except ExplainError:
                        pass

    def test_unreachable_server_is_retryable(self):
        with mock.patch.object(models, "GEMINI_URL", "http://127.0.0.1:9/"), mock.patch.dict(os.environ, {"GEMINI_API_KEY": "placeholder"}):
            with self.assertRaises(ExplainError) as caught:
                models.ask("gemini-helium", system="s", prompt="p", schema=SCHEMA, effort="high")
        self.assertTrue(caught.exception.retryable)


def claude_stream(text: str, stop_reason: str = "end_turn") -> bytes:
    events = [
        ("message_start", {"message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 12, "output_tokens": 1}}}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": 34}}),
        ("message_stop", {}),
    ]
    return b"".join(f"event: {n}\ndata: {json.dumps({'type': n, **d})}\n\n".encode() for n, d in events)


class ClaudeTest(unittest.TestCase):
    def ask(self, stream: bytes) -> models.Answer:
        with StandIn(200, stream, "text/event-stream", {"request-id": "req_1"}) as stand_in:
            client = anthropic.Anthropic(api_key="placeholder", base_url=stand_in.url, max_retries=0)
            try:
                return models.ask("claude-opus-5-5", system="s", prompt="p", schema=SCHEMA, effort="high", client=client)
            finally:
                self.request = stand_in.requests[0]

    def test_streamed_reply_is_read_to_the_end(self):
        # This used to crash after the paid reply had arrived: streamed messages have no `_request_id`.
        with self.assertLogs("chess_review.models", "DEBUG") as logs:
            answer = self.ask(claude_stream('{"ok": true}'))
        self.assertEqual(answer, models.Answer('{"ok": true}', 12, 34))
        self.assertIn("req_1", logs.output[0])
        self.assertEqual(self.request["headers"]["anthropic-beta"], models.CLAUDE_FALLBACK_BETA)
        self.assertEqual(self.request["body"]["fallbacks"], "default")

    def test_a_connection_lost_mid_reply_is_an_explain_error(self):
        whole = claude_stream('{"ok": true}')
        for name, stream in (("cut", whole[:len(whole) // 2]), ("empty", b""), ("html", b"<html></html>")):
            with self.subTest(name), self.assertRaises(ExplainError) as caught:
                self.ask(stream)
            self.assertFalse(caught.exception.retryable)

    def test_cut_off_and_declined_replies(self):
        for reason in ("max_tokens", "refusal"):
            with self.subTest(reason), self.assertRaises(models.UnusableAnswer):
                self.ask(claude_stream("{", reason))

    def test_text_after_a_fallback_block_wins(self):
        content = [
            SimpleNamespace(type="text", text='{"partial'),
            SimpleNamespace(type="fallback"),
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text='{"ok": true}'),
        ]
        self.assertEqual(models._claude_text(content), '{"ok": true}')


class CredentialsTest(unittest.TestCase):
    def test_each_model_needs_its_own_key(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"HOME": home}, clear=True):
            self.assertIn("GEMINI_API_KEY", models.missing_credentials("gemini-helium"))
            self.assertIn("ANTHROPIC_API_KEY", models.missing_credentials("claude-opus-5-5"))
            os.environ["ANTHROPIC_API_KEY"] = "placeholder"
            self.assertIsNone(models.missing_credentials("claude-opus-5-5"))
            self.assertIsNotNone(models.missing_credentials("gemini-helium"))
            os.environ["GEMINI_API_KEY"] = "placeholder"
            self.assertIsNone(models.missing_credentials("gemini-helium"))
            for bad in ("two\nlines", "caf\u00e9", "with space"):
                os.environ["GEMINI_API_KEY"] = bad
                self.assertIn("Copy it again", models.missing_credentials("gemini-helium"))


if __name__ == "__main__":
    unittest.main()
