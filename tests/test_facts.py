import unittest

import chess

from chess_review import facts
from tests.helpers import record


class UnderprotectedTest(unittest.TestCase):
    def test_piece_attacked_by_cheaper_piece_is_underprotected(self):
        board = chess.Board("4k3/8/3p4/4N3/3P4/8/8/4K3 w - - 0 1")
        self.assertTrue(facts.is_underprotected(board, chess.E5))

    def test_equal_trade_on_defended_piece_is_not(self):
        board = chess.Board("4k3/8/2n5/4N3/3P4/8/8/4K3 w - - 0 1")
        self.assertFalse(facts.is_underprotected(board, chess.E5))

    def test_king_cannot_win_a_defended_piece(self):
        board = chess.Board("8/8/8/3k4/4P3/5P2/8/4K3 w - - 0 1")
        self.assertFalse(facts.is_underprotected(board, chess.E4))


class ClassifyTest(unittest.TestCase):
    def test_thresholds(self):
        self.assertIsNone(facts.classify(0.02))
        self.assertEqual(facts.classify(0.06), "inaccuracy")
        self.assertEqual(facts.classify(0.12), "mistake")
        self.assertEqual(facts.classify(0.30), "blunder")


class MomentFactsTest(unittest.TestCase):
    def test_quiet_move_that_drops_a_defender(self):
        # The knight on f3 guards e5; moving it to g5 leaves e5 to the knight on c6.
        rec = record("4k3/8/2n5/4P3/8/5N2/8/4K3 w - - 0 1", "f3g5", "e1e2", "c6e5")
        moment = facts.build_moment(rec, chess.WHITE, "blunder")
        self.assertEqual(moment.played_san, "Ng5")
        self.assertTrue(any("was protecting your pawn on e5" in f for f in moment.facts), moment.facts)
        self.assertIn("Nxe5", moment.allowed_moves)

    def test_reply_that_forks_king_and_rook(self):
        rec = record("4k3/8/8/8/3n4/8/7P/R3K3 w - - 0 1", "h2h3", "a1a8", "d4c2")
        moment = facts.build_moment(rec, chess.WHITE, "blunder")
        reply = next(f for f in moment.facts if f.startswith("Your opponent's best reply"))
        self.assertIn("Nc2+", reply)
        self.assertIn("gives check", reply)
        self.assertIn("double attack", reply)

    def test_moving_a_blocker_opens_a_line(self):
        # The bishop on e6 blocks the h3-c8 diagonal; after it leaves, Bh3+ checks through e6.
        rec = record("2k5/8/4b3/8/8/8/8/4KB2 b - - 0 1", "e6d5", "c8b8", "f1h3")
        moment = facts.build_moment(rec, chess.BLACK, "mistake")
        self.assertTrue(any("was blocking that line" in f and "through e6" in f for f in moment.facts), moment.facts)

    def test_king_shelter_only_matters_with_attackers_on_the_board(self):
        pawn_ending = "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1"
        rec = record(pawn_ending, "g2g3", "g1f1", "g8f8")
        self.assertFalse(any("sheltering" in f for f in facts.build_moment(rec, chess.WHITE, "mistake").facts))

        with_queen = "3q2k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1"
        rec = record(with_queen, "g2g3", "g1f1", "d8d1")
        self.assertTrue(any("sheltering" in f for f in facts.build_moment(rec, chess.WHITE, "mistake").facts))

    def test_select_moments_skips_engine_best_moves_and_small_drops(self):
        best = record("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "e2e4", "e2e4", "e8e7", before=0.9, after=0.1)
        small = record("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "e2e3", "e2e4", "e8e7", before=0.6, after=0.58)
        self.assertEqual(facts.select_moments([best, small], chess.WHITE, 5), [])


if __name__ == "__main__":
    unittest.main()
