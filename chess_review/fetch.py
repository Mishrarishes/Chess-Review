"""Fetch games from the chess.com Published-Data API (public data, no login needed)."""

from __future__ import annotations

import http.client
import io
import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from itertools import zip_longest

import chess.pgn

log = logging.getLogger(__name__)

API_ROOT = "https://api.chess.com/pub/player/"
USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{3,25}$")
GAME_ID_RE = re.compile(r"/game/(?:live|daily)/(\d+)")
PGN_HEADERS_RE = re.compile(r"\A(?:\s*\[[^\n]*(?:\n|\Z))+")
# Comments (chess.com keeps the clock in them), annotations, move numbers and the result.
NOT_A_MOVE_RE = re.compile(r"\{[^}]*\}|;[^\n]*|\$\d+|\d+\.+|(?<!\S)(?:1-0|0-1|1/2-1/2|\*|[!?]+)(?!\S)")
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


def _request(url: str, etag: str | None = None) -> tuple[dict | None, str | None]:
    """GET one API document. With the `etag` of an earlier copy, returns (None, etag) if nothing has changed."""
    # Archive URLs come back from the API itself; never follow one that points anywhere else.
    if not url.startswith(API_ROOT):
        raise FetchError(f"Refusing to fetch a URL outside the chess.com API: {url}")
    headers = {"User-Agent": _user_agent(), "Accept": "application/json"}
    if etag:
        headers["If-None-Match"] = etag
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=REQUEST_TIMEOUT_S) as response:
            return json.load(response), response.headers.get("ETag")
    except urllib.error.HTTPError as e:
        if e.code == 304:
            return None, etag
        if e.code == 404:
            raise FetchError(f"chess.com has no data at {url} (check the username)") from e
        if e.code == 429:
            raise FetchError("chess.com is rate-limiting requests (HTTP 429); wait a minute and retry") from e
        raise FetchError(f"chess.com returned HTTP {e.code} for {url}") from e
    except ValueError as e:
        raise FetchError(f"chess.com returned invalid JSON for {url}") from e
    except (OSError, http.client.HTTPException) as e:
        raise FetchError(f"Could not reach chess.com: {e}") from e


def _get_json(url: str) -> dict:
    data, _ = _request(url)
    return data or {}


def fetch_month(username: str, year: int, month: int, etag: str | None = None) -> tuple[list[dict] | None, str | None]:
    """All games in one monthly archive, or (None, etag) if it has not changed since `etag`."""
    data, new_etag = _request(f"{API_ROOT}{validate_username(username)}/games/{year}/{month:02d}", etag)
    if data is None:
        return None, etag
    games = data.get("games") if isinstance(data, dict) else None
    if not isinstance(games, list):
        raise FetchError(f"chess.com returned an archive without a game list for {year}/{month:02d}")
    return games, new_etag


def _game_id(url: str) -> str | None:
    match = GAME_ID_RE.search(url or "")
    return match.group(1) if match else None


def read_game(pgn: str) -> chess.pgn.Game:
    """The parsed game. Raises FetchError unless every move in it was understood.

    python-chess stops at an illegal move, passes over words it does not know and finds moves inside others (it reads
    "Sf3" as "f3"). Each time the result looks like a complete game, so every word is compared with the move it became,
    and the last position with the one chess.com gives.
    """
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        raise FetchError("The game has no moves or details that can be read")
    try:
        board = game.board()
    except ValueError as e:
        raise FetchError(f"The game starts from a position that cannot be read: {e}") from e
    words = NOT_A_MOVE_RE.sub(" ", PGN_HEADERS_RE.sub("", pgn)).split()
    for word, move in zip_longest(words, game.mainline_moves()):
        try:
            understood = board.parse_san((word or "").rstrip("!?")) == move
        except ValueError:
            understood = False
        if not understood:
            raise FetchError(f"The game has a move that cannot be read: {word or move} (move {board.fullmove_number})")
        board.push(move)
    # Pieces and side to move. The rest of the notation (such as en passant) is written differently by different programs.
    expected = game.headers.get("CurrentPosition", "").split()[:2]
    if expected and expected != board.fen().split()[:2]:
        raise FetchError("The game's moves do not lead to its last position, so some are missing or wrong")
    return game


def has_moves(game: dict) -> bool:
    """False for a game that was abandoned before the first move: there is nothing to review in it."""
    pgn = game.get("pgn")
    return bool(pgn) and read_game(pgn).next() is not None


def to_record(game: dict, username: str) -> GameRecord:
    white, black = game.get("white") or {}, game.get("black") or {}
    record = GameRecord(
        url=game.get("url") or "",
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
    # A game asked for by its address can be any age.
    for archive_url in reversed(archives if wanted_id else archives[-months_to_search:]):
        log.info("Reading %s", archive_url)
        games = _get_json(archive_url).get("games") or []
        if wanted_id:
            candidates = [g for g in games if _game_id(g.get("url") or "") == wanted_id]
        else:
            candidates = [g for g in games if g.get("time_class") == time_class]
        candidates = [g for g in candidates if g.get("rules") == "chess" and g.get("pgn")]
        for game in sorted(candidates, key=lambda g: g.get("end_time") or 0, reverse=True):
            try:
                if has_moves(game):
                    return to_record(game, username)
            except FetchError as e:  # not skipped: an older game would look like the latest one
                raise FetchError(f"{game.get('url')}: {e}") from e

    if game_url:
        raise FetchError(f"No standard game with moves found at {game_url} among the games of {username}")
    raise FetchError(f"No {time_class} games found for {username} in the last {months_to_search} months")
