import chess

from chess_review import explain, facts, pipeline
from chess_review.engine import Line, PlyRecord, PositionEval
from chess_review.fetch import GameRecord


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


def game_record(uuid="uuid-1", end_time=1_000_000, **changes) -> GameRecord:
    """A short finished game: 1. f3 e5 2. g4 Qh4#, with the reviewed player as White."""
    return GameRecord(**{
        "url": f"https://www.chess.com/game/live/{uuid}", "uuid": uuid, "pgn": "1. f3 e5 2. g4 Qh4# 0-1",
        "end_time": end_time, "time_class": "blitz", "time_control": "180", "white": "MePlayer", "black": "them",
        "white_rating": 1500, "black_rating": 1490, "white_result": "checkmated", "black_result": "win",
        "username": "meplayer",
    } | changes)


def analysed_plies(game, pov, **settings) -> list[PlyRecord]:
    """Stands in for engine.analyse_game: White's second move is a blunder."""
    return [record("4k3/8/2n5/4P3/8/5N2/8/4K3 w - - 0 1", "f3g5", "e1e2", "c6e5")]


def game_review(uuid="uuid-1", *, moments: int = 1, explained: bool = True, words: str = "Nxe5 wins a pawn.", notice=None,
                themes=("loose_piece",), **changes) -> pipeline.GameReview:
    """A finished review of `game_record`, with the same blunder as often as asked."""
    base = facts.build_moment(record(chess.STARTING_FEN, "g1f3", "e2e4", "g8f6"), chess.WHITE, "blunder")
    found = [facts.CriticalMoment.from_dict(base.to_dict() | {"ply": i * 2, "themes": list(themes)}) for i in range(moments)]
    review = explain.Review("gemini-helium", [m.ply for m in found], "A <b>summary</b>.", {
        m.ply: explain.Explanation(m.ply, "Head & line", words, words, "A lesson.") for m in found
    }) if explained else None
    count = max(2, moments)
    moves = [facts.PlayedMove(i * 2, 60.0, 30.0 if i < moments else 60.0, "blunder" if i < moments else None, "opening", 100.0)
             for i in range(count)]
    analysis = pipeline.Analysis(found, moves, ["f3", "e5"] * count, [50.0] * (2 * count + 1))
    return pipeline.GameReview(game_record(uuid, **changes), analysis, review, notice)
