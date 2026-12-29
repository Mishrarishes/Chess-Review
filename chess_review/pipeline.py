"""Review one game: engine analysis, then explanation, with both expensive steps saved to disk.

Stockfish thinks for a fixed time, so two runs over the same game can pick slightly different moves. An explanation
only fits the moves it was written for, so the analysis is saved too: a rerun then sees exactly the same moves and
the saved explanation still matches, which means no second model call.

Each player has a folder of their own. In it, `<game>.game.json` holds everything the web page of a game shows, and the
other files are only there to avoid repeating work.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import chess

from . import explain, facts
from .engine import analyse_game
from .fetch import GameRecord, read_game

log = logging.getLogger(__name__)

DRAW_RESULTS = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}
# Bump when the saved analysis changes shape, so files written by an older version are redone instead of misread.
ANALYSIS_FORMAT = 3
GAME_SUFFIX = ".game.json"


@dataclass(frozen=True)
class Settings:
    out: Path
    model: str | None  # None means engine facts only, no model call
    effort: str = "high"
    seconds: float = 0.5
    threads: int | None = None
    hash_mb: int = 256
    max_moments: int = 6
    refresh: bool = False

    @property
    def analysis_name(self) -> str:
        """Names the settings that change which moves get reviewed. Threads and hash only change the speed.

        Part of the file names, so trying other settings never overwrites, and so never repeats, earlier work.
        """
        return safe_name(f"{self.seconds:g}s-{self.max_moments}moves-v{ANALYSIS_FORMAT}")


@dataclass
class Analysis:
    moments: list[facts.CriticalMoment]
    moves: list[facts.PlayedMove]  # the player's own moves
    sans: list[str]  # every move of the game
    curve: list[float]  # the player's winning chance at the start and after every move
    start: int = 0  # half-moves before the first one, for the rare game that starts from another position

    @property
    def counts(self) -> dict[str, int]:
        return facts.count_labels(self.moves)

    def to_dict(self) -> dict:
        return {
            "moments": [m.to_dict() for m in self.moments], "moves": [asdict(m) for m in self.moves],
            "sans": self.sans, "curve": self.curve, "start": self.start,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Analysis:
        return cls([facts.CriticalMoment.from_dict(m) for m in data["moments"]],
                   [facts.PlayedMove(**m) for m in data["moves"]], list(data["sans"]), list(data["curve"]), data["start"])


@dataclass
class GameReview:
    record: GameRecord
    analysis: Analysis
    review: explain.Review | None
    notice: str | None = None  # shown at the top of the page, so it is public

    @property
    def ctx(self) -> explain.GameContext:
        return game_context(self.record)

    @property
    def pov(self) -> chess.Color:
        return chess.WHITE if self.record.user_is_white else chess.BLACK

    def to_dict(self) -> dict:
        return {
            "format": ANALYSIS_FORMAT, "record": asdict(self.record), "analysis": self.analysis.to_dict(),
            "review": self.review.to_dict() if self.review else None, "notice": self.notice,
        }

    @classmethod
    def from_dict(cls, data: dict) -> GameReview:
        if data["format"] != ANALYSIS_FORMAT:
            raise ValueError("written by another version of this program; review the game again to update it")
        return cls(GameRecord(**data["record"]), Analysis.from_dict(data["analysis"]),
                   explain.Review.from_dict(data["review"]) if data["review"] else None, data["notice"])


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:40]


def write_atomic(path: Path, text: str) -> None:
    """Replace the file in one step, so a crash or power cut halfway never leaves a broken one behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _time_control(record: GameRecord) -> tuple[str, float | None, float]:
    """Human label, base seconds and increment, from chess.com's '600' or '600+5' format."""
    match = re.fullmatch(r"(\d+)(?:\+(\d+))?", record.time_control)
    if not match:
        return record.time_class, None, 0.0
    base, inc = int(match.group(1)), int(match.group(2) or 0)
    label = f"{base // 60} min" + (f" + {inc}s" if inc else "") + f" {record.time_class}"
    return label, float(base), float(inc)


def outcome(record: GameRecord) -> tuple[str, str]:
    """'won', 'lost', 'draw' or 'unknown', and chess.com's word for how the game ended."""
    mine = record.white_result if record.user_is_white else record.black_result
    theirs = record.black_result if record.user_is_white else record.white_result
    if mine == "win":
        return "won", theirs
    if theirs == "win":
        return "lost", mine
    return ("draw" if mine in DRAW_RESULTS else "unknown"), mine


def _result(record: GameRecord) -> str:
    kind, how = outcome(record)
    return {"won": "you won", "lost": "you lost", "draw": "draw", "unknown": "unknown result"}[kind] + f" ({how})"


def game_context(record: GameRecord) -> explain.GameContext:
    white = record.user_is_white
    return explain.GameContext(
        player=record.white if white else record.black,
        color="white" if white else "black",
        rating=record.white_rating if white else record.black_rating,
        opponent=record.black if white else record.white,
        opponent_rating=record.black_rating if white else record.white_rating,
        time_control=_time_control(record)[0],
        result=_result(record),
    )


def _checksum(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _write(path: Path, data: dict) -> None:
    write_atomic(path, json.dumps({"sha256": _checksum(data), "data": data}, indent=2))


def _save(path: Path, data: dict) -> None:
    try:
        _write(path, data)
    except OSError as e:
        # The result in hand is still good, so carry on with it.
        log.warning("Could not save %s (%s); reviewing this game again will repeat that step", path, e)


def _load(path: Path, build: Callable[[Any], Any] = lambda data: data) -> Any:
    """`build` applied to what `_save` wrote. None if there is no such file, or (with a warning) if it is unusable."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["sha256"] == _checksum(saved["data"]):
            return build(saved["data"])
        why = "its contents changed since it was saved"
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
        why = f"{type(e).__name__}: {e}"
    log.warning("Cannot use %s (%s), so it is ignored", path, why)
    return None


def player_folder(out: Path, username: str) -> Path:
    """Where one player's files live. Both players of a game can be reviewed, and their mistakes must not mix."""
    return out / safe_name(username.lower())


def game_path(folder: Path, record: GameRecord) -> Path:
    return folder / f"{safe_name(record.uuid)}{GAME_SUFFIX}"


def load_game(path: Path) -> GameReview | None:
    """A saved review, or None (with a warning in the log) if the file cannot be used."""
    return _load(path, GameReview.from_dict)


def _analyse(record: GameRecord, settings: Settings) -> Analysis:
    path = player_folder(settings.out, record.username) / (
        f"{safe_name(record.uuid)}.{settings.analysis_name}.analysis.json"
    )
    saved = None if settings.refresh else _load(path, Analysis.from_dict)
    if saved is not None:
        log.info("Using the saved engine analysis from %s", path)
        return saved

    game = read_game(record.pgn)
    pov = chess.WHITE if record.user_is_white else chess.BLACK
    _, base, increment = _time_control(record)
    records = analyse_game(game, pov, seconds=settings.seconds, threads=settings.threads, hash_mb=settings.hash_mb,
                           base_time=base, increment=increment)
    analysis = Analysis(
        moments=facts.select_moments(records, pov, settings.max_moments),
        moves=facts.played_moves(records, pov),
        sans=[r.board_before.san(r.move) for r in records],
        curve=[records[0].before.expectation * 100] + [r.after.expectation * 100 for r in records],
        start=records[0].board_before.ply(),
    )
    _save(path, analysis.to_dict())
    return analysis


def _explain(record: GameRecord, ctx: explain.GameContext, analysis: Analysis, settings: Settings) -> explain.Review:
    path = player_folder(settings.out, record.username) / (
        f"{safe_name(record.uuid)}.{settings.analysis_name}.{safe_name(settings.model)}.review.json"
    )
    # The text talks about both the played and the better move, so it only fits if both are still the same.
    moves = [[m.ply, m.played.uci(), m.best.uci()] for m in analysis.moments]
    saved = None if settings.refresh else _load(path, lambda data: (data["moves"], explain.Review.from_dict(data["review"])))
    if saved is not None:
        if saved[0] == moves:
            log.info("Using the saved explanation from %s (pass --refresh to ask again)", path)
            return saved[1]
        log.info("The reviewed moves changed since the saved explanation; asking the model again")
    review = explain.explain_moments(analysis.moments, ctx, model=settings.model, effort=settings.effort)
    _save(path, {"moves": moves, "review": review.to_dict()})
    return review


def prepare(record: GameRecord, settings: Settings) -> tuple[explain.GameContext, Analysis]:
    ctx = game_context(record)
    log.info("Game: %s vs %s, %s, %s (%s)", record.white, record.black, ctx.time_control, ctx.result, record.url)
    analysis = _analyse(record, settings)
    log.info("Found %s; reviewing the %d costliest moves", count_text(analysis.counts), len(analysis.moments))
    return ctx, analysis


def count_text(counts: dict[str, int]) -> str:
    return ", ".join(f"{n} {label if n == 1 else facts.PLURALS[label]}" for label, n in counts.items())


def review_game(record: GameRecord, settings: Settings, *, notice: str | None = None) -> GameReview:
    """Run the whole review, save it for the web page, and return what that page shows.

    `notice` is shown at the top of the page, so it is public.
    """
    ctx, analysis = prepare(record, settings)
    review = _explain(record, ctx, analysis, settings) if settings.model else None
    result = GameReview(record, analysis, review, notice)
    path = game_path(player_folder(settings.out, record.username), record)
    if review is None and not settings.refresh and path.exists() and (earlier := load_game(path)) and earlier.review:
        log.info("This game already has a review with explanations, so that one stays (--refresh replaces it)")
        return earlier
    _write(path, result.to_dict())  # an error here must be seen: without this file the game has no page
    return result
