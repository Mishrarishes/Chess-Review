import chess

from chess_review.engine import Line, PlyRecord, PositionEval


def evaluation(expectation: float, *lines: str) -> PositionEval:
    """A fake engine result: each line is a space-separated UCI move list, best first."""
    parsed = tuple(Line(tuple(chess.Move.from_uci(u) for u in line.split()), 0, None, expectation) for line in lines)
    return PositionEval(parsed, 0, None, expectation)


def record(fen: str, played: str, best_line: str, reply_line: str, before=0.6, after=0.3) -> PlyRecord:
    board = chess.Board(fen)
    return PlyRecord(
        ply=0,
        color=board.turn,
        board_before=board,
        move=chess.Move.from_uci(played),
        clock_after=None,
        time_spent=None,
        before=evaluation(before, best_line),
        after=evaluation(after, reply_line),
    )
