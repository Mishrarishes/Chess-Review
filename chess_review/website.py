"""Build the website of one player from the saved reviews: plain files, ready for any web server.

Only `<out>/<username>/site` is meant to be public. The folder above it holds the saved data the pages are made from.
Everything in `site` is generated and can be rebuilt at any time with `python -m chess_review.website <username>`.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit

from . import pages
from .fetch import GameRecord, validate_username
from .pipeline import GAME_SUFFIX, GameReview, load_game, player_folder, safe_name, write_atomic

log = logging.getLogger(__name__)

WEB = Path(__file__).parent / "web"


class SiteError(RuntimeError):
    """The page of a game could not be made, or the site's address is not usable."""


def site_url(username: str) -> str | None:
    """Where this player's site is hosted, from SITE_URL and without a slash at the end, or None if it is not hosted."""
    value = os.environ.get("SITE_URL", "").strip().rstrip("/")
    if not value:
        return None
    try:
        parts = urlsplit(value)
        usable = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0
    except ValueError:
        usable = False
    if not usable or parts.query or parts.fragment or "@" in parts.netloc or any(c.isspace() or c in '<>"' for c in value):
        raise SiteError("SITE_URL must be a plain web address such as https://chess.example.com")
    # An address belongs to one player's games. Reviewing somebody else must not send a link into that site.
    owner = os.environ.get("CHESSCOM_USERNAME", "").strip()
    if not owner:
        raise SiteError("SITE_URL also needs CHESSCOM_USERNAME, the player whose games that site shows")
    if owner.lower() != username.strip().lower():
        log.warning("SITE_URL is the site of %s, so there is no link for %s", owner, username)
        return None
    return value


def game_link(base: str, game: GameReview) -> str:
    return f"{base}/games/{pages.page_name(game)}"


@contextmanager
def _only_one(folder: Path) -> Iterator[None]:
    # The watcher and a manual run may finish together; taking turns means the last list written has every game.
    with open(folder / "site.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _load_all(folder: Path) -> tuple[list[GameReview], int]:
    loaded = [load_game(path) for path in sorted(folder.glob(f"*{GAME_SUFFIX}"))]
    games = [game for game in loaded if game]
    games.sort(key=lambda game: game.record.end_time or 0, reverse=True)
    return games, len(loaded) - len(games)


def _render_lists(games: list[GameReview], unreadable: int, version: str, player: str) -> dict[str, str]:
    assets = pages.Assets("", version)
    return {
        "mistakes.html": pages.mistakes_page(games, assets, player=player),
        "index.html": pages.index_page(games, assets, player=player, unreadable=unreadable),
    }


def _fits_the_lists(game: GameReview) -> bool:
    try:
        _render_lists([game], 0, "", "")
    except Exception:
        log.exception("Leaving %s off the site: it cannot be shown", game.record.url)
        return False
    return True


def build(out: Path, username: str, changed: GameRecord | None = None) -> Path:
    """Write the site and return the page to open.

    With `changed`, only that game's own page is written again, and any page that is missing. A saved game that cannot be
    shown is left out and counted on the list, so that it never stands in the way of the others.
    """
    folder = player_folder(out, username)
    site = folder / "site"
    if not folder.is_dir():
        raise SiteError(f"There are no saved reviews for {username} in {out}")
    with _only_one(folder):
        games, unreadable = _load_all(folder)
        player = games[0].ctx.player if games else username
        shared = {name: (WEB / name).read_text(encoding="utf-8") for name in ("style.css", "app.js")}
        version = hashlib.sha256("".join(shared.values()).encode()).hexdigest()[:8]

        for name, text in shared.items():
            write_atomic(site / name, text)
        listed = []
        for game in games:
            page = site / "games" / pages.page_name(game)
            if not changed or game.record.uuid == changed.uuid or not page.exists():
                try:
                    text = pages.game_page(game, pages.Assets("../", version), player=player)
                except Exception:
                    log.exception("Leaving %s off the site: it cannot be shown", game.record.url)
                    continue
                write_atomic(page, text)
            listed.append(game)
        try:
            lists = _render_lists(listed, unreadable + len(games) - len(listed), version, player)
        except Exception:
            listed = [game for game in listed if _fits_the_lists(game)]
            lists = _render_lists(listed, unreadable + len(games) - len(listed), version, player)
        if changed and changed.uuid not in {game.record.uuid for game in listed}:
            raise SiteError(f"The review of {changed.url} could not be shown, so it has no page")
        # Taking away a game's saved file takes its page off the site too. An unreadable file keeps its old page.
        for page in (site / "games").glob("*.html"):
            if not (folder / f"{page.stem}{GAME_SUFFIX}").exists():
                page.unlink()
        for name, text in lists.items():
            write_atomic(site / name, text)
    log.info("Site updated: %d game%s in %s", len(listed), "" if len(listed) == 1 else "s", site)
    return site / "games" / f"{safe_name(changed.uuid)}.html" if changed else site / "index.html"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m chess_review.website", description="Rebuild the website from the saved reviews.")
    p.add_argument("username", nargs="?", default=os.environ.get("CHESSCOM_USERNAME"),
                   help="chess.com username (or set CHESSCOM_USERNAME)")
    p.add_argument("--out", type=Path, default=Path("reviews"), help="folder with the saved reviews (default: ./reviews)")
    args = p.parse_args(argv)
    if not args.username:
        p.error("give a chess.com username or set CHESSCOM_USERNAME")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        print(f"Open: {build(args.out, validate_username(args.username)).resolve()}")
    except (SiteError, ValueError, OSError) as e:
        log.error("Error: %s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
