import io
import unittest
from unittest import mock

import chess
import chess.engine
import chess.pgn

from chess_review import engine
from tests.helpers import evaluation

PGN = "1. e4 {[%clk 0:02:59]} 1... e5 {[%clk 0:02:58]} 2. Nf3 {[%clk 0:02:50]} *"


class ClockTest(unittest.TestCase):
    def clocks(self, base_time) -> list[tuple]:
        game = chess.pgn.read_game(io.StringIO(PGN))
        with mock.patch.object(engine, "find_stockfish"), mock.patch.object(chess.engine.SimpleEngine, "popen_uci"), \
                mock.patch.object(engine, "_eval_position", return_value=evaluation(0.5, "e2e4")):
            return [(r.clock_after, r.time_spent) for r in engine.analyse_game(game, chess.WHITE, base_time=base_time)]

    def test_time_left_and_time_spent(self):
        self.assertEqual(self.clocks(180.0), [(179.0, 1.0), (178.0, 2.0), (170.0, 9.0)])

    def test_daily_games_have_no_time_left(self):
        # chess.com writes the time spent on each move there, which would read as seconds left on the clock.
        self.assertEqual(self.clocks(None), [(None, None)] * 3)


if __name__ == "__main__":
    unittest.main()
