"""Fetch games from the chess.com Published-Data API (public data, no login needed)."""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

log = logging.getLogger(__name__)

API_ROOT = "https://api.chess.com/pub/player/"
USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{3,25}$")
GAME_ID_RE = re.compile(r"/game/(?:live|daily)/(\d+)")
TIME_CLASSES = ("bullet", "blitz", "rapid", "daily")
REQUEST_TIMEOUT_S = 20


class FetchError(RuntimeError):
    """chess.com could not be reached, or did not have the game we asked for."""


@dataclass(frozen=True)
class GameRecord:
    url: str
    uuid: str
    pgn: str
    end_time: int
    time_class: str
    time_control: str
    white: str
    black: str
    white_rating: int | None
    black_rating: int | None
    white_result: str
    black_result: str
    username: str

    @property
    def user_is_white(self) -> bool:
        return self.white.lower() == self.username.lower()


def validate_username(username: str) -> str:
    username = username.strip()
    if not USERNAME_RE.match(username):
        raise ValueError(f"Not a valid chess.com username: {username!r}")
    return username.lower()


def _user_agent() -> str:
    # chess.com asks API clients for a User-Agent with contact details, so they can get in touch
    # before blocking a misbehaving client. Set CHESSCOM_CONTACT (e.g. an email) to include one.
    contact = os.environ.get("CHESSCOM_CONTACT", "").strip()
    suffix = f"; contact: {contact}" if contact else ""
    return f"chess-review/0.1 (personal game review{suffix})"


def _get_json(url: str) -> dict:
    # Archive URLs come back from the API itself; never follow one that points anywhere else.
    if not url.startswith(API_ROOT):
        raise FetchError(f"Refusing to fetch a URL outside the chess.com API: {url}")
    request = urllib.request.Request(
        url, headers={"User-Agent": _user_agent(), "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise FetchError(f"chess.com has no data at {url} (check the username)") from e
        if e.code == 429:
            raise FetchError("chess.com is rate-limiting requests (HTTP 429); wait a minute and retry") from e
        raise FetchError(f"chess.com returned HTTP {e.code} for {url}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise FetchError(f"Could not reach chess.com: {e}") from e
    except json.JSONDecodeError as e:
        raise FetchError(f"chess.com returned invalid JSON for {url}") from e


def _game_id(url: str) -> str | None:
    match = GAME_ID_RE.search(url or "")
    return match.group(1) if match else None


def _to_record(game: dict, username: str) -> GameRecord:
    white, black = game.get("white") or {}, game.get("black") or {}
    record = GameRecord(
        url=game.get("url", ""),
        uuid=game.get("uuid") or str(game.get("end_time", "")),
        pgn=game["pgn"],
        end_time=int(game.get("end_time") or 0),
        time_class=game.get("time_class", ""),
        time_control=str(game.get("time_control", "")),
        white=white.get("username", ""),
        black=black.get("username", ""),
        white_rating=white.get("rating"),
        black_rating=black.get("rating"),
        white_result=white.get("result", ""),
        black_result=black.get("result", ""),
        username=username,
    )
    if username.lower() not in (record.white.lower(), record.black.lower()):
        raise FetchError(f"{username} did not play in {record.url}")
    return record


def find_game(
    username: str,
    *,
    time_class: str = "rapid",
    game_url: str | None = None,
    months_to_search: int = 3,
) -> GameRecord:
    """Return the player's most recent finished game of `time_class`, or the game at `game_url`."""
    user = validate_username(username)
    if time_class not in TIME_CLASSES:
        raise ValueError(f"time_class must be one of {', '.join(TIME_CLASSES)}")
    wanted_id = None
    if game_url:
        wanted_id = _game_id(game_url)
        if wanted_id is None:
            raise ValueError(f"Not a chess.com game URL: {game_url}")

    archives = _get_json(f"{API_ROOT}{user}/games/archives").get("archives") or []
    if not archives:
        raise FetchError(f"{username} has no games on chess.com")

    # Archives are listed oldest first. Early in a month the newest archive can be empty, so look back a few.
    for archive_url in reversed(archives[-months_to_search:]):
        log.info("Reading %s", archive_url)
        games = _get_json(archive_url).get("games") or []
        if wanted_id:
            candidates = [g for g in games if _game_id(g.get("url", "")) == wanted_id]
        else:
            candidates = [g for g in games if g.get("time_class") == time_class]
        candidates = [g for g in candidates if g.get("rules") == "chess" and g.get("pgn")]
        if candidates:
            return _to_record(max(candidates, key=lambda g: g.get("end_time") or 0), username)

    what = f"game {game_url}" if game_url else f"{time_class} games"
    raise FetchError(f"No {what} found for {username} in the last {months_to_search} months")
