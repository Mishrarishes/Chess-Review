import unittest
from dataclasses import replace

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
        # Nor one whose only guard is pinned: the bishop on f3 cannot leave the f-file, but it still keeps the king away.
        board = chess.Board("5r2/8/8/3k4/4N3/5B2/8/5K2 b - - 0 1")
        self.assertNotIn(chess.Move.from_uci("d5e4"), board.legal_moves)
        self.assertFalse(facts.is_underprotected(board, chess.E4))

    def test_a_capture_that_frees_the_guard_wins_nothing(self):
        # The pawn on g2 is pinned by the queen on g4, but once the queen takes on h3 it can take back.
        real = chess.Board("2rr2k1/4ppb1/pn4pp/1p2P3/3P2q1/1P3N1P/P2Q2P1/R1B1R1K1 b - - 0 1")
        self.assertFalse(facts.is_underprotected(real, chess.H3))
        # The rook on a1 only sees the knight on a5 once the rook on a3 has left the file to take it.
        behind = chess.Board("4k3/8/8/N7/8/r7/8/R3K3 b - - 0 1")
        self.assertFalse(facts.is_underprotected(behind, chess.A5))
        # A king is no guard if the taker is protected itself.
        self.assertTrue(facts.is_underprotected(chess.Board("4k3/8/8/8/7b/8/5N1r/6K1 b - - 0 1"), chess.F2))
        self.assertTrue(facts.is_underprotected(chess.Board("4kr2/8/8/8/5r2/8/5N2/6K1 b - - 0 1"), chess.F2))
        self.assertFalse(facts.is_underprotected(chess.Board("4k3/8/8/8/5r2/8/5N2/6K1 b - - 0 1"), chess.F2))

    def test_a_check_does_not_make_guarded_pieces_look_loose(self):
        # From a real game: White is in check from the queen on c4. The pawn on e3 has two guards, now as before.
        board = chess.Board("6k1/5p1p/p5p1/5n2/1pq5/2P1PN1P/P2Q1PP1/5K2 w - - 0 1")
        self.assertTrue(board.is_check())
        self.assertFalse(facts.is_underprotected(board, chess.E3))
        moment = facts.build_moment(record(board.fen(), "f1e1", "d2e2", "b4c3"), chess.WHITE, "mistake")
        self.assertFalse(any("under-protected" in fact for fact in moment.facts), moment.facts)

    def test_it_does_not_matter_whose_turn_it_is(self):
        # From a real game: the white king attacks the pawn on f5, which nothing guards.
        for turn in "wb":
            board = chess.Board(f"3R4/7P/8/5p2/p1k1pK2/8/1P3P2/8 {turn} - - 0 41")
            self.assertTrue(facts.is_underprotected(board, chess.F5))

    def test_pinned_pieces_neither_take_nor_guard(self):
        # The rook on e5 attacks the knight on a5; in the first position it is pinned to its king by the rook on e1.
        self.assertFalse(facts.is_underprotected(chess.Board("4k3/8/8/N3r3/8/8/8/4R1K1 w - - 0 1"), chess.A5))
        self.assertTrue(facts.is_underprotected(chess.Board("3k4/8/8/N3r3/8/8/8/4R1K1 w - - 0 1"), chess.A5))
        # The pawn on f4 guards the knight on e5, unless it is pinned by the rook on f8.
        self.assertTrue(facts.is_underprotected(chess.Board("5rk1/8/4r3/4N3/5P2/8/8/5K2 b - - 0 1"), chess.E5))
        self.assertFalse(facts.is_underprotected(chess.Board("5rk1/8/4r3/4N3/5P2/8/8/4K3 b - - 0 1"), chess.E5))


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
        self.assertEqual(moment.themes, ["dropped_defender", "loose_piece"])  # nothing else guards e5

    def test_reply_that_forks_king_and_rook(self):
        rec = record("4k3/8/8/8/3n4/8/7P/R3K3 w - - 0 1", "h2h3", "a1a8", "d4c2")
        moment = facts.build_moment(rec, chess.WHITE, "blunder")
        reply = next(f for f in moment.facts if f.startswith("Your opponent's best reply"))
        self.assertIn("Nc2+", reply)
        self.assertIn("gives check", reply)
        self.assertIn("double attack", reply)
        self.assertEqual(moment.themes, ["allowed_double_attack"])

    def test_moving_a_blocker_opens_a_line(self):
        # The bishop on e6 blocks the h3-c8 diagonal; after it leaves, Bh3+ checks through e6.
        rec = record("2k5/8/4b3/8/8/8/8/4KB2 b - - 0 1", "e6d5", "c8b8", "f1h3")
        moment = facts.build_moment(rec, chess.BLACK, "mistake")
        self.assertTrue(any("was blocking that line" in f and "through e6" in f for f in moment.facts), moment.facts)
        self.assertIn("opened_line", moment.themes)

    def test_king_shelter_only_matters_with_attackers_on_the_board(self):
        pawn_ending = "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1"
        rec = record(pawn_ending, "g2g3", "g1f1", "g8f8")
        self.assertFalse(any("sheltering" in f for f in facts.build_moment(rec, chess.WHITE, "mistake").facts))

        with_queen = "3q2k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1"
        rec = record(with_queen, "g2g3", "g1f1", "d8d1")
        self.assertTrue(any("sheltering" in f for f in facts.build_moment(rec, chess.WHITE, "mistake").facts))

    def themes(self, fen: str, played: str, best: str, reply: str) -> list[str]:
        rec = record(fen, played, best, reply)
        return facts.build_moment(rec, rec.color, "mistake").themes

    def test_taking_with_the_wrong_piece_is_not_a_missed_capture(self):
        # The knight on d5 can be taken by the pawn or the queen.
        fen = "4k3/8/8/3n4/4P3/8/8/3QK3 w - - 0 1"
        self.assertNotIn("missed_capture", self.themes(fen, "d1d5", "e4d5", "e8e7"))
        self.assertIn("missed_capture", self.themes(fen, "d1d2", "e4d5", "d5f6"))

    def test_a_piece_is_only_loose_if_it_can_be_taken(self):
        # The rook on e5 attacks the undefended knight on a5, but it is pinned to its king.
        self.assertNotIn("loose_piece", self.themes("4k3/8/8/N3r3/8/8/4R3/4K2B w - - 0 1", "h1g2", "a5b3", "e8d8"))
        self.assertIn("loose_piece", self.themes("3k4/8/8/N3r3/8/8/4R3/4K2B w - - 0 1", "h1g2", "a5b3", "e5a5"))
        # Rb8+ leaves the knight on a5 attacked, but Black has to deal with the check first.
        self.assertNotIn("loose_piece", self.themes("6k1/5ppp/8/N3r3/8/8/8/KR6 w - - 0 1", "b1b8", "a5b3", "e5e8"))

    def test_a_fair_trade_leaves_nothing_loose(self):
        # Each time the pawn on e7 can take back on f6.
        fen = "4k3/4p3/5{}2/8/8/5R2/8/4K3 w - - 0 1"
        for taken, loose in (("q", False), ("r", False), ("n", True), ("p", True)):
            with self.subTest(taken):
                themes = self.themes(fen.format(taken), "f3f6", "e1e2", "e7f6")
                self.assertEqual("loose_piece" in themes, loose)
        rec = record(fen.format("r"), "f3f6", "e1e2", "e7f6")
        self.assertFalse(any("can be won" in f for f in facts.build_moment(rec, chess.WHITE, "mistake").facts))
        # Another piece left hanging is still worth a warning.
        self.assertIn("loose_piece", self.themes("4k3/4p3/5r2/p7/1N6/5R2/8/4K3 w - - 0 1", "f3f6", "e1e2", "a5b4"))

    def test_centre_pawns_do_not_shelter_a_king_at_home(self):
        self.assertNotIn("weakened_king", self.themes(chess.STARTING_FEN, "f2f4", "e2e4", "e7e5"))
        castled = "rnbq1rk1/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 0 5"
        self.assertIn("weakened_king", self.themes(castled, "g2g4", "d2d3", "f6g4"))

    def test_a_double_attack_was_not_missed_if_the_move_made_one_too(self):
        # Nc7+ and Nf6+ both attack the king and a rook.
        fen = "r3k1r1/8/8/3N4/8/8/8/4K3 w - - 0 1"
        self.assertNotIn("missed_double_attack", self.themes(fen, "d5f6", "d5c7", "e8f7"))
        self.assertIn("missed_double_attack", self.themes(fen, "d5b4", "d5c7", "e8f7"))

    def test_a_piece_stepping_back_along_a_line_opened_nothing(self):
        # The rook on e5 was not shielding anything: Black's rook only reaches the white rook itself.
        self.assertNotIn("opened_line", self.themes("k3r3/8/8/4R3/8/8/8/K7 w - - 0 1", "e5e2", "e5e8", "e8e7"))

    def test_taking_back_opened_no_line(self):
        # Rxe6 Rxe6, and the white rook then looks along the rank at the knight on c6, through d6 where the rook was.
        # That says something only if the knight can now be won: not if it is guarded, nor if Black takes back on e6.
        for black_pawn, opened in (("8", True), ("1p6", False), ("5p2", False)):
            with self.subTest(black_pawn):
                themes = self.themes(f"6k1/{black_pawn}/2nrP3/8/8/8/8/4R1K1 b - - 0 1", "d6e6", "g8f8", "e1e6")
                self.assertEqual("opened_line" in themes, opened)
        # From a real game: 26...Bxa3 27.Bxa3 hits the rook on f8, guarded but worth more, along the bishop's old diagonal.
        real = "5rk1/3b1qpp/3b4/3N1p1P/2pPP3/PrP3P1/K1Q5/2B1R2R b - - 0 26"
        self.assertIn("opened_line", self.themes(real, "d6a3", "f5e4", "c1a3"))
        # fxe3 Qxe3+ is different: the pawn on f2 kept the king out of that diagonal.
        fen = "r4rk1/pp4pp/2n1p3/5p2/1PPP1q2/4p2P/PQ1N1PP1/R4RK1 w - - 0 20"
        self.assertIn("opened_line", self.themes(fen, "f2e3", "b2b3", "f4e3"))
        # The same knight is hit through d6 by a rook that goes to h6: that line really was opened.
        self.assertIn("opened_line", self.themes("6k1/8/2nr4/8/8/8/8/6KR b - - 0 1", "d6d2", "g8g7", "h1h6"))
        # Without a trade that is worth saying even if the knight is guarded.
        self.assertIn("opened_line", self.themes("6k1/1p6/2nr4/8/8/8/8/6KR b - - 0 1", "d6d2", "g8g7", "h1h6"))
        # Black can swap rooks on e6, although the bishop on b3 guards that square, so the knight is not in danger.
        self.assertNotIn("opened_line", self.themes("4r2k/8/2nrP3/8/8/1B6/8/4R1K1 b - - 0 1", "d6e6", "h8g8", "e1e6"))

    def test_mates_are_only_counted_when_the_move_changed_something(self):
        quiet = record("4k3/8/2n5/4P3/8/5N2/8/4K3 w - - 0 1", "f3g5", "e1e2", "c6e5")
        for before, after, themes in ((None, -2, {"allowed_mate"}), (3, None, {"missed_mate"}), (-5, -2, set()),
                                      (2, -1, {"allowed_mate", "missed_mate"}), (None, None, set())):
            with self.subTest(before=before, after=after):
                rec = replace(quiet, before=replace(quiet.before, mate=before), after=replace(quiet.after, mate=after))
                found = facts.build_moment(rec, chess.WHITE, "blunder").themes
                self.assertEqual(set(found) - {"dropped_defender", "loose_piece"}, themes)

    def test_select_moments_skips_engine_best_moves_and_small_drops(self):
        best = record("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "e2e4", "e2e4", "e8e7", before=0.9, after=0.1)
        small = record("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "e2e3", "e2e4", "e8e7", before=0.6, after=0.58)
        self.assertEqual(facts.select_moments([best, small], chess.WHITE, 5), [])

    def test_every_own_move_is_counted_once(self):
        fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
        bad, best = record(fen, "e2e3", "e2e4", "e8e7"), record(fen, "e2e4", "e2e4", "e8e7")
        theirs = record("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1", "e8e7", "e8d7", "e2e4")
        moves = facts.played_moves([bad, best, theirs], chess.WHITE)
        self.assertEqual([m.label for m in moves], ["blunder", None])
        self.assertEqual(facts.count_labels(moves), {"inaccuracy": 0, "mistake": 0, "blunder": 1})


class PhaseTest(unittest.TestCase):
    def test_stages(self):
        for fen, stage in (
            (chess.STARTING_FEN, "opening"),
            (chess.STARTING_FEN.replace("0 1", "0 11"), "middlegame"),
            ("r2qk3/8/8/8/8/8/8/R2QK1NN w - - 0 5", "endgame"),
            ("r2qk1n1/8/8/8/8/8/8/R2QK1NN w - - 0 30", "middlegame"),
        ):
            with self.subTest(fen):
                self.assertEqual(facts.phase(chess.Board(fen)), stage)


if __name__ == "__main__":
    unittest.main()
