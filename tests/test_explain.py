import unittest
from dataclasses import replace
from unittest import mock

import chess

from chess_review import explain, facts
from chess_review.models import Answer, ExplainError, UnusableAnswer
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

    def test_prompt_contains_moments_and_facts(self):
        prompt = explain.build_prompt([moment()], CTX)
        self.assertIn("ply 0", prompt)
        self.assertIn("was protecting your pawn on e5", prompt)

    def test_prompt_leaves_out_usernames(self):
        ctx = explain.GameContext("my_handle", "white", 1500, "their_handle", 1490, "10 min rapid", "you lost (resigned)")
        prompt = explain.build_prompt([moment()], ctx)
        self.assertNotIn("my_handle", prompt)
        self.assertNotIn("their_handle", prompt)

    def test_first_answer_is_kept_when_the_retry_fails(self):
        calls = [(answer("Then Qh5 wins."), 7, 3), ExplainError("rate limited", retryable=True)]
        with mock.patch.object(explain, "_call", side_effect=calls), self.assertLogs("chess_review", "WARNING"):
            review = explain.explain_moments([moment()], CTX)
        self.assertEqual(review.explanations[0].unverified_moves, ["Qh5"])
        self.assertEqual((review.input_tokens, review.output_tokens), (7, 3))

    def test_a_shorter_second_answer_does_not_replace_a_fuller_first_one(self):
        two = [moment(), replace(moment(), ply=2)]
        full = answer("Then Qh5 wins.")
        full["moments"].append(full["moments"][0] | {"ply": 2})
        with mock.patch.object(explain, "_call", side_effect=[(full, 1, 1), (answer("Nxe5 wins."), 1, 1)]):
            self.assertEqual(len(explain.explain_moments(two, CTX).explanations), 2)

    def test_half_a_surrogate_pair_cannot_break_the_page(self):
        with mock.patch.object(explain, "_call", return_value=(answer("Oops \ud83d here"), 1, 1)):
            explain.explain_moments([moment()], CTX).explanations[0].why.encode("utf-8")

    def test_malformed_json_is_an_error(self):
        for text in ("{", "", "[" * 100_000):
            with self.subTest(text[:5]), mock.patch.object(explain.models, "ask", return_value=Answer(text, 1, 1)):
                with self.assertRaises(UnusableAnswer):
                    explain.explain_moments([moment()], CTX)

    def test_answers_without_a_usable_explanation_are_errors(self):
        incomplete = answer("x")
        del incomplete["moments"][0]["lesson"]
        wrong_ply = answer("x")
        wrong_ply["moments"][0]["ply"] = 99
        for data in ({}, [], {"moments": None}, {"moments": [None, 5]}, incomplete, wrong_ply):
            with self.subTest(data=data), mock.patch.object(explain, "_call", return_value=(data, 1, 1)):
                with self.assertRaises(UnusableAnswer) as caught:
                    explain.explain_moments([moment()], CTX)
                self.assertFalse(caught.exception.retryable)  # it answered; asking again would cost again


if __name__ == "__main__":
    unittest.main()
