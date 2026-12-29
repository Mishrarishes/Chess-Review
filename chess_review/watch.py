"""Watch a chess.com account and publish a review soon after each game ends, with an email that links to it.

chess.com has no "game finished" callback, so this asks for the current month's games about once a minute. When nothing
has changed chess.com answers with an empty "not modified" reply, so polling costs next to nothing.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import math
import shlex
import signal
import sys
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Callable

from . import cli, emailer, website
from .engine import EngineError, find_stockfish
from .fetch import TIME_CLASSES, FetchError, GameRecord, fetch_month, has_moves, to_record, validate_username
from .models import ExplainError, missing_credentials
from .pipeline import Settings, review_game, write_atomic

log = logging.getLogger("chess_review.watch")

STATE_VERSION = 1
MAX_REVIEW_ATTEMPTS = 4
MAX_WAIT_S = 900
# "published" is what "sent" is called when emails are turned off.
DONE = ("sent", "sent without explanations", "published", "published without explanations", "failed", "expired")
# Being cut off from chess.com looks the same as "no new games", so say so by email after this long.
ALERT_AFTER_S = 3600
DAY_S = 86_400
NO_EXPLANATIONS = "The language model was not available for this game, so this page has the engine's facts only."


def backoff(attempt: int) -> float:
    """1, 2, 4, 8, then at most 15 minutes."""
    return min(60 * 2 ** (attempt - 1), MAX_WAIT_S)


def months_to_check(now: float, max_age_s: float) -> list[tuple[int, int]]:
    """Every monthly archive that can hold a game young enough to review.

    chess.com files games by US time, so around midnight on the 1st a new game can still land in the old month. The
    extra day on each side covers any time zone.
    """
    first = datetime.fromtimestamp(now - max_age_s - DAY_S, timezone.utc)
    last = datetime.fromtimestamp(now + DAY_S, timezone.utc)
    months = []
    while (first.year, first.month) <= (last.year, last.month):
        months.append((first.year, first.month))
        first = (first.replace(day=1) + timedelta(days=32)).replace(day=1)
    return months


def _is_time(value: object) -> bool:
    # The upper limit is the year 9999. Milliseconds instead of seconds would be far beyond it.
    return isinstance(value, (int, float)) and math.isfinite(value) and 0 < value < 253_402_300_800


class State:
    """Which games are done, saved after every step, so a restart neither repeats nor forgets one."""

    def __init__(self, path: Path, watching_since: float, games: dict[str, dict]):
        self.path, self.watching_since, self.games = path, watching_since, games

    @classmethod
    def load(cls, path: Path, now: float) -> State:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            state = cls(path, now, {})
            state.save()
            return state
        except (OSError, ValueError) as e:
            raise ValueError(cls._unusable(path, e)) from e
        # Starting afresh here would silently drop games or send old ones again, so stop instead.
        if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
            raise ValueError(cls._unusable(path, "unknown format"))
        since, games = data.get("watching_since"), data.get("games")
        if not _is_time(since) or not isinstance(games, dict):
            raise ValueError(cls._unusable(path, "missing fields"))
        for game_id, game in games.items():
            if not (isinstance(game, dict) and game.get("status") in ("pending", "unreadable", *DONE)
                    and isinstance(game.get("attempts"), int) and _is_time(game.get("end_time"))):
                raise ValueError(cls._unusable(path, f"bad entry for game {game_id}"))
        return cls(path, since, games)

    @staticmethod
    def _unusable(path: Path, why: object) -> str:
        return f"Cannot use {path} ({why}). Delete it to start watching from now."

    def save(self, games: dict[str, dict] | None = None) -> None:
        games = self.games if games is None else games
        data = {"version": STATE_VERSION, "watching_since": self.watching_since, "games": games}
        write_atomic(self.path, json.dumps(data, indent=1))
        self.games = games  # only once it is on disk, so a failed save does not use up an attempt

    def is_done(self, game_id: str) -> bool:
        return self.games.get(game_id, {}).get("status") in DONE

    def is_unreadable(self, game_id: str) -> bool:
        """The player was told about it. It is still looked at, because chess.com may correct it."""
        return self.games.get(game_id, {}).get("status") == "unreadable"

    def attempts(self, game_id: str) -> int:
        return self.games.get(game_id, {}).get("attempts", 0)

    def set(self, record: GameRecord, status: str, attempts: int = 0) -> None:
        entry = {"status": status, "attempts": attempts, "end_time": record.end_time, "url": record.url}
        self.save(self.games | {record.uuid: entry})

    def forget_before(self, cutoff: float) -> None:
        self.games = {key: game for key, game in self.games.items() if game["end_time"] >= cutoff}


@dataclass
class Pending:
    record: GameRecord
    next_try: float = 0.0
    status: str = ""  # set once the page is ready, so only the email is retried
    message: EmailMessage | None = None  # None after that if emails are turned off
    sent: bool = False
    mail_failures: int = 0
    troubles: int = 0  # unexpected errors around the review, such as a full disk
    alerted: bool = False


class Watcher:
    def __init__(self, username: str, settings: Settings, mail: emailer.MailConfig | None, state: State, *,
                 site_url: str | None = None,
                 time_classes: tuple[str, ...] = TIME_CLASSES, interval_s: float = 60, max_age_s: float = DAY_S,
                 clock: Callable[[], float] = time.time):
        self.username, self.settings, self.mail, self.state = username, settings, mail, state
        self.site_url = site_url
        self.time_classes, self.interval_s, self.max_age_s, self.clock = time_classes, interval_s, max_age_s, clock
        self.stop = threading.Event()
        self.queue: dict[str, Pending] = {}
        # In memory only: after a restart the first full read finds any game that was not finished.
        self.etags: dict[tuple[int, int], str | None] = {}
        self.noted: set[str] = set()
        self.unreadable: list[tuple[str, GameRecord | None]] = []  # what to tell the player about, once
        self.told_unreadable = False
        self.next_poll = 0.0
        self.failures = 0
        self.failing_since: float | None = None
        self.alerted = False

    # --- finding new games ---

    def poll(self) -> None:
        for year, month in months_to_check(self.clock(), self.max_age_s):
            games, etag = fetch_month(self.username, year, month, self.etags.get((year, month)))
            if games is None:
                continue
            for game in games:
                try:
                    self._consider(game)
                except Exception as e:  # one odd entry must not hide the games after it
                    name = game.get("url") if isinstance(game, dict) else game
                    self._note(str(name)[:200], f"cannot read it ({type(e).__name__}: {e})", unreadable=True)
            self.etags[year, month] = etag  # only now: a failure above must lead to a full read next time

    def _consider(self, game: dict) -> None:
        end_time = game.get("end_time") if isinstance(game, dict) else None
        if not _is_time(end_time):
            self._note(str(game)[:200], "it has no end time, so it cannot be tracked", unreadable=True)
            return
        if end_time <= self.state.watching_since or game.get("time_class") not in self.time_classes:
            return
        name = str(game.get("url") or game.get("uuid"))
        if game.get("rules") != "chess" or not game.get("pgn"):
            self._note(name, f"not a standard chess game with moves (rules: {game.get('rules')})")
            return
        record = to_record(game, self.username)
        if record.uuid in self.queue or self.state.is_done(record.uuid):
            return
        try:
            playable = has_moves(game)
        except FetchError as e:
            if not self.state.is_unreadable(record.uuid):
                self._note(name, str(e), unreadable=True, record=record)
            return
        if not playable:
            self._note(name, "it ended before the first move")
            return
        log.info("New game: %s", record.url)
        self.queue[record.uuid] = Pending(record)

    def _note(self, name: str, why: str, *, unreadable: bool = False, record: GameRecord | None = None) -> None:
        if name not in self.noted:
            self.noted.add(name)
            log.warning("Skipping %s: %s", name, why)
            if unreadable:
                self.unreadable.append((f"{name}: {why}", record))

    def _report_unreadable(self) -> None:
        # If chess.com changed its format, every game would be skipped, which looks just like not playing.
        # An alert can wait for the mail server, and by now chess.com may have corrected the game.
        self.unreadable = [(text, record) for text, record in self.unreadable if not (
            record and (record.uuid in self.queue or self.state.is_done(record.uuid)))]
        if self.unreadable and not self.told_unreadable:
            more = len(self.unreadable) - 10
            self.told_unreadable = self._alert("Chess review cannot read some games", (
                "These entries from chess.com were skipped:\n\n" + "\n".join(text for text, _ in self.unreadable[:10])
                + (f"\nand {more} more, which are in the log" if more > 0 else "")
                + "\n\nLater ones will only show up in the log."
            ))
        if self.told_unreadable:
            while self.unreadable:  # remembered, so a restart does not send the same email again
                _, record = self.unreadable[0]
                try:
                    if record:
                        self.state.set(record, "unreadable")
                except OSError as e:
                    log.error("Could not save that %s cannot be read: %s", record.url, e)
                    return  # tried again in the next round
                del self.unreadable[0]

    # --- reviewing and sending ---

    def process(self) -> None:
        for pending in sorted(self.queue.values(), key=lambda p: p.record.end_time):
            if self.stop.is_set():
                return
            if not self._due(pending.next_try):
                continue
            try:
                self._handle(pending)
            except Exception as e:  # for example a full disk: keep running, and say so once
                pending.troubles += 1
                pending.next_try = self.clock() + backoff(pending.troubles)
                log.exception("Trouble with %s; trying again later", pending.record.url)
                if pending.troubles >= 3 and not pending.alerted:
                    pending.alerted = self._alert("Chess review is in trouble", (
                        f"Handling {pending.record.url} keeps failing: {type(e).__name__}: {e}\n\nIt keeps trying."
                    ))

    def _handle(self, pending: Pending) -> None:
        record = pending.record
        if pending.sent:  # sent earlier, but that could not be recorded
            self._finish(pending, pending.status)
            return
        if self.clock() - record.end_time > self.max_age_s:
            log.error("Giving up on %s: it ended more than %.0f hours ago", record.url, self.max_age_s / 3600)
            self._finish(pending, "expired")
            return
        if not pending.status and not self._prepare(pending):
            return
        if pending.message is None:
            log.info("Done with %s (%s)", record.url, pending.status)
            self._finish(pending, pending.status)
            return
        try:
            emailer.send(pending.message, self.mail)
        except emailer.MailError as e:
            pending.mail_failures += 1
            wait = backoff(pending.mail_failures)
            pending.next_try = self.clock() + wait
            log.error("%s; the review is saved, trying the email again in %.0f min", e, wait / 60)
            return
        pending.sent = True
        log.info("Emailed %s (%s)", record.url, pending.status)
        self._finish(pending, pending.status)

    def _finish(self, pending: Pending, status: str) -> None:
        self.state.set(pending.record, status)
        del self.queue[pending.record.uuid]

    def _prepare(self, pending: Pending) -> bool:
        """Get the page and the email for this game ready. Returns False if the review has to be tried again later."""
        record = pending.record
        attempt = self.state.attempts(record.uuid) + 1
        # Saved before the work starts, so a game that kills the whole process cannot do so forever.
        self.state.set(record, "pending", attempt)
        if attempt > MAX_REVIEW_ATTEMPTS:
            # The last try was cut off. The engine's facts may still work; if that is cut off too, only say so.
            unfinished = f"none of the {attempt - 1} tries so far finished."
            if attempt == MAX_REVIEW_ATTEMPTS + 1:
                self._ready_facts(pending, ExplainError(unfinished))
            else:
                self._ready_failure(pending, unfinished)
            # Not back to 0: if the email has to wait and this restarts, the tries that were cut off must not begin again.
            self.state.set(record, "pending", attempt - 1)
            return True
        try:
            self._publish(pending, self.settings)
        except Exception as e:  # one bad game must not stop the service
            if not isinstance(e, ExplainError):
                log.exception("Could not review %s", record.url)
            if attempt < MAX_REVIEW_ATTEMPTS and (e.retryable if isinstance(e, ExplainError) else True):
                wait = backoff(attempt)
                pending.next_try = self.clock() + wait
                log.warning("%s Trying again in %.0f min (attempt %d of %d)", e, wait / 60, attempt, MAX_REVIEW_ATTEMPTS)
                return False
            self._ready_facts(pending, e)
        self.state.set(record, "pending", 0)
        return True

    def _publish(self, pending: Pending, settings: Settings, details: str | None = None) -> None:
        """Review the game and put it on the site. Only then is there a message, so its link always works.

        `details` says why there are no explanations. It can hold error texts, so it goes in the email, not on the site.
        """
        result = review_game(pending.record, settings, notice=NO_EXPLANATIONS if details else None)
        if result.review:
            details = None  # an earlier run did get explanations, and the page shows those
        website.build(settings.out, self.username, pending.record)
        if self.mail:
            link = website.game_link(self.site_url, result) if self.site_url else None
            pending.message = emailer.build_review(result, self.mail, link, details)
        pending.status = ("sent" if self.mail else "published") + (" without explanations" if details else "")

    def _ready_facts(self, pending: Pending, error: Exception) -> None:
        """Second best: the same review without the model's text. If even that fails, an email saying so."""
        url = pending.record.url
        if self.settings.model is None:
            self._ready_failure(pending, f"{type(error).__name__}: {error}")
            return
        log.error("No explanations for %s: %s", url, error)
        details = (
            f"No written explanations this time: {error} The page has the engine's facts instead. To try again, run: "
            f"python -m chess_review {self.username} --game-url {url} --model {self.settings.model} "
            f"--effort {self.settings.effort} --seconds {self.settings.seconds:g} --max-moments {self.settings.max_moments} "
            f"--out {shlex.quote(str(self.settings.out))}"
        )
        try:
            self._publish(pending, replace(self.settings, model=None), details)
        except Exception as e:
            log.exception("Could not review %s without the model either", url)
            self._ready_failure(pending, f"{type(e).__name__}: {e}")

    def _ready_failure(self, pending: Pending, why: str) -> None:
        text = f"Your game {pending.record.url} could not be reviewed: {why}"
        log.error("%s", text)
        pending.message = emailer.build_notice("Chess review failed", text, self.mail) if self.mail else None
        pending.status = "failed"

    def _alert(self, subject: str, text: str) -> bool:
        if not self.mail:
            log.error("%s: %s", subject, text)
            return True
        try:
            emailer.send(emailer.build_notice(subject, text, self.mail), self.mail)
        except Exception as e:  # an alert is a courtesy; failing to send one must not stop the service
            log.error("Could not send an alert (%s): %s", subject, e)
            return False
        return True

    # --- the loop ---

    @property
    def _longest_wait(self) -> float:
        return max(self.interval_s, MAX_WAIT_S)

    def _due(self, when: float) -> bool:
        # Nothing is ever planned further ahead than this, unless the computer's clock was set back.
        return when <= self.clock() or when - self.clock() > self._longest_wait

    def step(self) -> float:
        """One round: look for games if it is time to, then review and send what is due. Returns how long to wait."""
        if self._due(self.next_poll):
            try:
                self.poll()
            except Exception as e:  # keep running through outages, but never quietly
                wait = self._poll_failed(e)
            else:
                wait = self.interval_s
                if self.failing_since is not None:
                    log.info("chess.com is reachable again after %.0f min", (self.clock() - self.failing_since) / 60)
                self.failures, self.failing_since, self.alerted = 0, None, False
            self.next_poll = self.clock() + wait
        self._report_unreadable()
        self.process()
        due = min([self.next_poll, *(p.next_try for p in self.queue.values())])
        return min(max(1.0, due - self.clock()), self._longest_wait)

    def _poll_failed(self, error: Exception) -> float:
        if isinstance(error, FetchError):
            log.warning("%s", error)
        else:
            log.error("Could not check for games", exc_info=error)
        self.failures += 1
        if self.failing_since is None:
            self.failing_since = self.clock()
        failing_for = self.clock() - self.failing_since
        if not self.alerted and failing_for >= ALERT_AFTER_S:
            self.alerted = self._alert("Chess review cannot check for new games", (
                f"Checking chess.com has failed for {failing_for / 60:.0f} minutes. Last error: {error}\n\n"
                "It keeps trying, and you will get no reviews until this clears up."
            ))
        return max(self.interval_s, backoff(self.failures))

    def run(self) -> None:
        while not self.stop.is_set():
            self.stop.wait(self.step())


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m chess_review.watch", description=__doc__.split("\n")[0])
    cli.add_review_options(p)
    p.add_argument("--time-class", choices=TIME_CLASSES, action="append",
                   help="only review this kind of game; repeat for more than one (default: all)")
    p.add_argument("--interval", type=float, default=60, help="seconds between checks (default: 60, minimum 15)")
    p.add_argument("--no-email", action="store_true", help="only update the website; problems then show up only in the log")
    p.add_argument("--max-age-hours", type=float, default=24, help="ignore games older than this (default: 24)")
    args = p.parse_args(argv)
    cli.check_review_options(p, args)
    if not 15 <= args.interval <= 3600:
        p.error("--interval must be between 15 and 3600")
    if not 1 <= args.max_age_hours <= 24 * 14:
        p.error("--max-age-hours must be between 1 and 336")
    return args


def start(args: argparse.Namespace) -> None:
    username = validate_username(args.username)
    settings = cli.settings_from(args)
    # Check everything a review needs now, rather than after the next game.
    problem = missing_credentials(settings.model) if settings.model else None
    if problem:
        raise ExplainError(problem)
    find_stockfish()
    mail = address = None
    if not args.no_email:
        mail, address = emailer.MailConfig.from_env(), website.site_url(username)
        emailer.check_login(mail)
        if not address:
            log.warning("Without a site address, emails will have the full text instead of a link")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"watch-{username}.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another watcher for {username} is already running in {args.out}") from None
        state = State.load(args.out / f"watch-{username}.json", time.time())
        max_age_s = args.max_age_hours * 3600
        state.forget_before(time.time() - max_age_s - 60 * DAY_S)
        watcher = Watcher(username, settings, mail, state, site_url=address, interval_s=args.interval, max_age_s=max_age_s,
                          time_classes=tuple(args.time_class or TIME_CLASSES))
        signal.signal(signal.SIGTERM, lambda *_: watcher.stop.set())
        since = datetime.fromtimestamp(state.watching_since).strftime("%d %b %H:%M")
        log.info("Watching %s for %s games that end after %s", username,
                 "/".join(watcher.time_classes), since)
        watcher.run()
    log.info("Stopped.")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cli.setup_logging(args.verbose, "%(asctime)s %(levelname)s %(message)s")
    try:
        start(args)
    except (FetchError, EngineError, emailer.MailError, website.SiteError, ExplainError, ValueError, OSError) as e:
        log.error("Error: %s", e)
        return 1
    except KeyboardInterrupt:
        log.info("Stopped.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
