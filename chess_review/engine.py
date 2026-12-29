"""Run Stockfish over every position of a game, scoring each from the reviewed player's side."""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass

import chess
import chess.engine
import chess.pgn

log = logging.getLogger(__name__)

# Converts an engine score to an expected result between 0 and 1. python-chess ships the curve Lichess uses
# for its win percentages: +1.5 pawns is about 0.64, and a mate is about 1.
WDL_MODEL = "lichess"
MATE_CP = 10_000


class EngineError(RuntimeError):
    """Stockfish is missing, failed to start, or stopped mid-analysis."""


@dataclass(frozen=True)
class Line:
    moves: tuple[chess.Move, ...]
    cp: int
    mate: int | None
    expectation: float


@dataclass(frozen=True)
class PositionEval:
    """Engine view of one position. Lines are best first; scores are from the reviewed player's side."""

    lines: tuple[Line, ...]
    cp: int
    mate: int | None
    expectation: float


@dataclass(frozen=True)
class PlyRecord:
    ply: int
    color: chess.Color
    board_before: chess.Board
    move: chess.Move
    clock_after: float | None
    time_spent: float | None
    before: PositionEval
    after: PositionEval


def find_stockfish() -> str:
    path = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")
    if not path or not os.path.isfile(path) or not os.access(path, os.X_OK):
        raise EngineError("Stockfish not found. Install it (brew install stockfish) or set STOCKFISH_PATH.")
    return path


def _terminal_eval(board: chess.Board, pov: chess.Color) -> PositionEval | None:
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return None
    if outcome.winner is None:
        return PositionEval((), 0, None, 0.5)
    won = outcome.winner == pov
    return PositionEval((), MATE_CP if won else -MATE_CP, None, 1.0 if won else 0.0)


def _eval_position(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    pov: chess.Color,
    limit: chess.engine.Limit,
    multipv: int,
) -> PositionEval:
    terminal = _terminal_eval(board, pov)
    if terminal is not None:
        return terminal
    lines = []
    for info in engine.analyse(board, limit, multipv=multipv):
        pv, score = info.get("pv"), info.get("score")
        if not pv or score is None:
            continue
        own = score.pov(pov)
        lines.append(Line(tuple(pv), own.score(mate_score=MATE_CP), own.mate(), own.wdl(model=WDL_MODEL).expectation()))
    if not lines:
        raise EngineError(f"Stockfish returned no analysis for {board.fen()}")
    best = lines[0]
    return PositionEval(tuple(lines), best.cp, best.mate, best.expectation)


def analyse_game(
    game: chess.pgn.Game,
    pov: chess.Color,
    *,
    seconds: float = 0.5,
    multipv: int = 3,
    threads: int | None = None,
    hash_mb: int = 256,
    base_time: float | None = None,
    increment: float = 0.0,
) -> list[PlyRecord]:
    """Analyse every position of the main line. The player's own turns get `multipv` candidate lines.

    Without a `base_time` the clock values in the game are left out: in daily games chess.com writes the time spent on
    each move there instead of the time left.
    """
    if seconds <= 0 or multipv < 1:
        raise ValueError("seconds must be > 0 and multipv >= 1")
    nodes = list(game.mainline())
    if not nodes:
        raise EngineError("The game has no moves to analyse")

    boards = [game.board()]
    for node in nodes:
        board = boards[-1].copy()
        board.push(node.move)
        boards.append(board)

    path = find_stockfish()
    threads = threads or max(1, min(4, (os.cpu_count() or 2) // 2))
    limit = chess.engine.Limit(time=seconds)
    log.info("Analysing %d positions with Stockfish (%.1fs each, %d threads)", len(boards), seconds, threads)
    try:
        engine = chess.engine.SimpleEngine.popen_uci(path)
    except (OSError, chess.engine.EngineError) as e:
        raise EngineError(f"Could not start Stockfish at {path}: {e}") from e
    try:
        engine.configure({"Threads": threads, "Hash": hash_mb})
        evals = []
        for i, board in enumerate(boards):
            evals.append(_eval_position(engine, board, pov, limit, multipv if board.turn == pov else 1))
            if i and i % 20 == 0:
                log.info("  %d/%d positions done", i, len(boards))
    except chess.engine.EngineError as e:
        raise EngineError(f"Stockfish failed during analysis: {e}") from e
    finally:
        try:
            engine.quit()
        except chess.engine.EngineError:
            pass

    records = []
    last_clock: dict[chess.Color, float | None] = {chess.WHITE: base_time, chess.BLACK: base_time}
    for i, node in enumerate(nodes):
        color = boards[i].turn
        clock = node.clock() if base_time is not None else None
        spent = None
        if clock is not None and last_clock[color] is not None:
            spent = max(0.0, last_clock[color] - clock + increment)
        if clock is not None:
            last_clock[color] = clock
        records.append(PlyRecord(i, color, boards[i], node.move, clock, spent, evals[i], evals[i + 1]))
    return records
