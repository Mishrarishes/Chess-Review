"""Command-line entry point: fetch -> analyse -> explain -> write an HTML report."""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import sys
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.pgn

from . import explain, facts
from .engine import EngineError, analyse_game
from .fetch import TIME_CLASSES, FetchError, GameRecord, find_game
from .report import render_html

log = logging.getLogger("chess_review")

DRAW_RESULTS = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="chess-review", description=__doc__)
    p.add_argument("username", nargs="?", default=os.environ.get("CHESSCOM_USERNAME"),
                   help="chess.com username (or set CHESSCOM_USERNAME)")
    p.add_argument("--time-class", choices=TIME_CLASSES, default="rapid", help="which kind of game to fetch (default: rapid)")
    p.add_argument("--game-url", help="review this chess.com game instead of the latest one")
    p.add_argument("--seconds", type=float, default=0.5, help="Stockfish thinking time per position (default: 0.5)")
    p.add_argument("--threads", type=int, help="Stockfish threads (default: half your CPU cores, max 4)")
    p.add_argument("--hash", type=int, default=256, help="Stockfish hash table size in MB (default: 256)")
    p.add_argument("--max-moments", type=int, default=6, help="how many of your worst moves to explain (default: 6)")
    p.add_argument("--no-llm", action="store_true", help="skip the Claude call; the report shows engine facts only (free)")
    p.add_argument("--show-prompt", action="store_true", help="print what would be sent to Claude, then stop (free)")
    p.add_argument("--effort", choices=EFFORTS, default="high", help="Claude effort level (default: high)")
    p.add_argument("--refresh", action="store_true", help="ignore a saved explanation for this game and ask Claude again")
    p.add_argument("--out", type=Path, default=Path("reviews"), help="output folder (default: ./reviews)")
    p.add_argument("--open", action="store_true", help="open the report in your browser when done")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    if not args.username:
        p.error("give a chess.com username or set CHESSCOM_USERNAME")
    if not 0.05 <= args.seconds <= 30:
        p.error("--seconds must be between 0.05 and 30")
    if not 1 <= args.max_moments <= 15:
        p.error("--max-moments must be between 1 and 15")
    if args.threads is not None and not 1 <= args.threads <= 64:
        p.error("--threads must be between 1 and 64")
    if not 16 <= args.hash <= 4096:
        p.error("--hash must be between 16 and 4096")
    return args


def _time_control(record: GameRecord) -> tuple[str, float | None, float]:
    """Human label, base seconds and increment, from chess.com's '600' or '600+5' format."""
    match = re.fullmatch(r"(\d+)(?:\+(\d+))?", record.time_control)
    if not match:
        return record.time_class, None, 0.0
    base, inc = int(match.group(1)), int(match.group(2) or 0)
    label = f"{base // 60} min" + (f" + {inc}s" if inc else "") + f" {record.time_class}"
    return label, float(base), float(inc)


def _result(record: GameRecord) -> str:
    mine = record.white_result if record.user_is_white else record.black_result
    theirs = record.black_result if record.user_is_white else record.white_result
    if mine == "win":
        return f"you won ({theirs})"
    if mine in DRAW_RESULTS:
        return f"draw ({mine})"
    return f"you lost ({mine})"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:40]


def _load_cached(path: Path, plies: list[int]) -> explain.Review | None:
    try:
        review = explain.Review.from_dict(json.loads(path.read_text()))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return review if review.plies == plies and review.model == explain.MODEL else None


def run(args: argparse.Namespace) -> Path | None:
    if not (args.no_llm or args.show_prompt) and not explain.credentials_available():
        raise explain.ExplainError(
            "No Anthropic API key found. Set ANTHROPIC_API_KEY, or use --no-llm for a free engine-only report."
        )
    record = find_game(args.username, time_class=args.time_class, game_url=args.game_url)
    pov = chess.WHITE if record.user_is_white else chess.BLACK
    game = chess.pgn.read_game(io.StringIO(record.pgn))
    if game is None:
        raise FetchError("Could not read the game's PGN")
    label, base, increment = _time_control(record)
    ctx = explain.GameContext(
        player=record.white if pov == chess.WHITE else record.black,
        color="white" if pov == chess.WHITE else "black",
        rating=record.white_rating if pov == chess.WHITE else record.black_rating,
        opponent=record.black if pov == chess.WHITE else record.white,
        opponent_rating=record.black_rating if pov == chess.WHITE else record.white_rating,
        time_control=label,
        result=_result(record),
    )
    log.info("Game: %s vs %s, %s, %s (%s)", record.white, record.black, label, ctx.result, record.url)

    records = analyse_game(game, pov, seconds=args.seconds, threads=args.threads, hash_mb=args.hash,
                           base_time=base, increment=increment)
    moments = facts.select_moments(records, pov, args.max_moments)
    counts = facts.count_labels(records, pov)
    log.info("Found %s; explaining the %d costliest moves",
             ", ".join(f"{n} {k if n == 1 else facts.PLURALS[k]}" for k, n in counts.items()), len(moments))

    if args.show_prompt:
        print(explain.SYSTEM_PROMPT, "\n\n---\n\n", explain.build_prompt(moments, ctx), sep="")
        return None

    args.out.mkdir(parents=True, exist_ok=True)
    review = None
    if not args.no_llm:
        cache = args.out / f"{_safe(record.uuid)}.review.json"
        review = None if args.refresh else _load_cached(cache, [m.ply for m in moments])
        if review:
            log.info("Using the saved explanation from %s (pass --refresh to ask Claude again)", cache)
        else:
            review = explain.explain_moments(moments, ctx, effort=args.effort)
            cache.write_text(json.dumps(review.to_dict(), indent=2))

    curve = [records[0].before.expectation * 100] + [r.after.expectation * 100 for r in records]
    page = render_html(ctx=ctx, game_url=record.url, end_time=record.end_time, pov=pov,
                       moments=moments, counts=counts, curve=curve, review=review)
    day = datetime.fromtimestamp(record.end_time, tz=timezone.utc).strftime("%Y-%m-%d") if record.end_time else "game"
    path = args.out / f"{day}_{_safe(ctx.player)}-vs-{_safe(ctx.opponent)}_{_safe(record.uuid)[:8]}.html"
    path.write_text(page, encoding="utf-8")

    for m in moments:
        print(f"  {m.label:<10} {m.move_label}{m.played_san:<7} better {m.best_san:<7} "
              f"winning chance {m.win_before:3.0f}% -> {m.win_after:3.0f}%")
    return path


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    # The HTTP client logs every request at INFO; keep the output to our own progress lines.
    for noisy in ("httpx", "httpcore", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        path = run(args)
    except (FetchError, EngineError, explain.ExplainError, ValueError) as e:
        log.error("Error: %s", e)
        return 1
    except KeyboardInterrupt:
        log.error("Stopped.")
        return 130
    if path:
        print(f"\nReport: {path.resolve()}")
        if args.open:
            webbrowser.open(path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
