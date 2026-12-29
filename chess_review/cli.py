"""Command-line entry point: fetch -> analyse -> explain -> update the website, and optionally email a link."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import webbrowser
from pathlib import Path

from . import emailer, explain, pipeline, website
from .engine import EngineError
from .fetch import TIME_CLASSES, FetchError, find_game, validate_username
from .models import DEFAULT_MODEL, GEMINI_EFFORTS, MODELS, missing_credentials

log = logging.getLogger("chess_review")

EFFORTS = (*GEMINI_EFFORTS, "max")


def add_review_options(p: argparse.ArgumentParser) -> None:
    """Options shared by the one-off command and the watcher."""
    p.add_argument("username", nargs="?", default=os.environ.get("CHESSCOM_USERNAME"),
                   help="chess.com username (or set CHESSCOM_USERNAME)")
    p.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL,
                   help=f"who writes the explanations (default: {DEFAULT_MODEL}, which has a free tier; Claude is paid)")
    p.add_argument("--no-llm", action="store_true", help="no model call; show engine facts only")
    p.add_argument("--effort", choices=EFFORTS, default="high", help="how hard the model thinks (default: high)")
    p.add_argument("--seconds", type=float, default=0.5, help="Stockfish thinking time per position (default: 0.5)")
    p.add_argument("--threads", type=int, help="Stockfish threads (default: half your CPU cores, max 4)")
    p.add_argument("--hash", type=int, default=256, help="Stockfish hash table size in MB (default: 256)")
    p.add_argument("--max-moments", type=int, default=6, help="how many of your worst moves to explain (default: 6)")
    p.add_argument("--out", type=Path, default=Path("reviews"), help="output folder (default: ./reviews)")
    p.add_argument("-v", "--verbose", action="store_true")


def check_review_options(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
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
    if MODELS[args.model] == "gemini" and args.effort not in GEMINI_EFFORTS:
        p.error(f"--effort {args.effort} is only for Claude; Gemini goes up to {GEMINI_EFFORTS[-1]}")


def settings_from(args: argparse.Namespace, *, refresh: bool = False) -> pipeline.Settings:
    return pipeline.Settings(
        out=args.out, model=None if args.no_llm else args.model, effort=args.effort, seconds=args.seconds,
        threads=args.threads, hash_mb=args.hash, max_moments=args.max_moments, refresh=refresh,
    )


def setup_logging(verbose: bool, fmt: str = "%(message)s") -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format=fmt)
    # The HTTP client logs every request at INFO; keep the output to our own progress lines.
    for noisy in ("httpx", "httpcore", "httpx2", "httpcore2", "anthropic", "chess"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="chess-review", description=__doc__)
    add_review_options(p)
    p.add_argument("--time-class", choices=TIME_CLASSES, default="rapid", help="which kind of game to fetch (default: rapid)")
    p.add_argument("--game-url", help="review this chess.com game instead of the latest one")
    p.add_argument("--show-prompt", action="store_true", help="print what would be sent to the model, then stop (free)")
    p.add_argument("--refresh", action="store_true", help="ignore everything saved for this game and start over")
    p.add_argument("--email", action="store_true", help="also send an email about it (needs GMAIL_ADDRESS, GMAIL_APP_PASSWORD)")
    p.add_argument("--open", action="store_true", help="open the review in your browser when done")
    args = p.parse_args(argv)
    check_review_options(p, args)
    return args


def run(args: argparse.Namespace) -> Path | None:
    username = validate_username(args.username)
    settings = settings_from(args, refresh=args.refresh)
    # Check every credential before the slow engine run.
    if settings.model and not args.show_prompt:
        problem = missing_credentials(settings.model)
        if problem:
            raise explain.ExplainError(f"{problem} Or use --no-llm for an engine-only review.")
    mail = emailer.MailConfig.from_env() if args.email and not args.show_prompt else None
    address = website.site_url(username) if mail else None

    record = find_game(username, time_class=args.time_class, game_url=args.game_url)
    if args.show_prompt:
        ctx, analysis = pipeline.prepare(record, settings)
        print(explain.SYSTEM_PROMPT, "\n\n---\n\n", explain.build_prompt(analysis.moments, ctx), sep="")
        return None

    result = pipeline.review_game(record, settings)
    for m in result.analysis.moments:
        print(f"  {m.label:<10} {m.move_label}{m.played_san:<7} better {m.best_san:<7} "
              f"winning chance {m.win_before:3.0f}% -> {m.win_after:3.0f}%")
    page = website.build(args.out, username, record)
    if mail:
        link = website.game_link(address, result) if address else None
        emailer.send(emailer.build_review(result, mail, link), mail)
        log.info("Emailed the review.")
    return page


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    setup_logging(args.verbose)
    try:
        path = run(args)
    except (FetchError, EngineError, emailer.MailError, explain.ExplainError, website.SiteError, ValueError, OSError) as e:
        log.error("Error: %s", e)
        return 1
    except KeyboardInterrupt:
        log.error("Stopped.")
        return 130
    if path:
        print(f"\nReview: {path.resolve()}")
        if args.open:
            webbrowser.open(path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
