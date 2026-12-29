import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import chess

from chess_review import explain, facts
from chess_review.report import render_html
from tests.helpers import record

CTX = explain.GameContext("me", "white", 1500, "them", 1490, "10 min rapid", "you lost (resigned)")


def moment():
    rec = record("4k3/8/2n5/4P3/8/5N2/8/4K3 w - - 0 1", "f3g5", "e1e2", "c6e5")
    return facts.build_moment(rec, chess.WHITE, "blunder")


def answer(why: str) -> dict:
    return {
        "moments": [{"ply": 0, "headline": "Loose pawn", "why_played_move_is_worse": why,
                     "idea_behind_better_move": "Keep the knight on f3.", "lesson": "Check what a piece guards."}],
        "summary": "One lapse.",
    }


class UnknownMovesTest(unittest.TestCase):
    def test_flags_invented_moves_but_allows_pieces_and_squares(self):
        allowed = moment().allowed_moves
        text = "Your Nf3 guarded e5. After Ng5, Nxe5 wins it. Qh5 would have been nice."
        self.assertEqual(explain.unknown_moves(text, allowed), ["Qh5"])

    def test_pawn_pushes_are_not_checked(self):
        self.assertEqual(explain.unknown_moves("push e4 and then d5", set()), [])


class ExplainMomentsTest(unittest.TestCase):
    def test_retries_once_when_a_move_is_invented(self):
        calls = [(answer("Then Qh5 wins."), 100, 50), (answer("Then Nxe5 wins the pawn."), 100, 50)]
        with mock.patch.object(explain, "_call", side_effect=calls) as call:
            review = explain.explain_moments([moment()], CTX)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(review.explanations[0].unverified_moves, [])
        self.assertEqual((review.input_tokens, review.output_tokens), (200, 100))

    def test_keeps_warning_when_retry_does_not_help(self):
        calls = [(answer("Then Qh5 wins."), 1, 1), (answer("Then Qh5 and Rd8 win."), 1, 1)]
        with mock.patch.object(explain, "_call", side_effect=calls):
            review = explain.explain_moments([moment()], CTX)
        self.assertEqual(review.explanations[0].unverified_moves, ["Qh5"])

    def test_review_round_trips_through_json(self):
        with mock.patch.object(explain, "_call", return_value=(answer("Nxe5 wins."), 10, 5)):
            review = explain.explain_moments([moment()], CTX)
        again = explain.Review.from_dict(review.to_dict())
        self.assertEqual(again.explanations[0].why, "Nxe5 wins.")
        self.assertEqual(again.plies, [0])

    def test_text_after_a_fallback_block_wins(self):
        content = [
            SimpleNamespace(type="text", text='{"partial'),
            SimpleNamespace(type="fallback"),
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text='{"ok": true}'),
        ]
        self.assertEqual(explain._final_text(content), '{"ok": true}')

    def test_prompt_contains_moments_and_facts(self):
        prompt = explain.build_prompt([moment()], CTX)
        self.assertIn("ply 0", prompt)
        self.assertIn("was protecting your pawn on e5", prompt)


class CredentialsTest(unittest.TestCase):
    def test_detects_env_key_and_missing_credentials(self):
        with tempfile.TemporaryDirectory() as home:
            clean = {k: v for k, v in os.environ.items() if k not in explain.CREDENTIAL_ENV_VARS}
            with mock.patch.dict(os.environ, {**clean, "HOME": home}, clear=True):
                self.assertFalse(explain.credentials_available())
                os.environ["ANTHROPIC_API_KEY"] = "placeholder-for-test"
                self.assertTrue(explain.credentials_available())


class ReportTest(unittest.TestCase):
    def test_model_text_is_escaped(self):
        m = moment()
        review = explain.Review(explain.MODEL, [0], "<b>bold</b>", {
            0: explain.Explanation(0, "<script>alert(1)</script>", "why", "idea", "lesson"),
        })
        page = render_html(ctx=CTX, game_url="https://www.chess.com/game/live/1", end_time=0, pov=chess.WHITE,
                           moments=[m], counts={"inaccuracy": 0, "mistake": 0, "blunder": 1},
                           curve=[50, 20], review=review)
        self.assertNotIn("<script>alert", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("<b>1</b> blunder<", page)


if __name__ == "__main__":
    unittest.main()
