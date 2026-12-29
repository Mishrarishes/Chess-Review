import json
import os
import tempfile
import unittest
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from chess_review import emailer, watch, website
from chess_review.fetch import FetchError
from chess_review.models import ExplainError
from chess_review.pipeline import Settings
from tests.test_fetch import game

START = datetime(2026, 12, 15, 12, tzinfo=timezone.utc).timestamp()
HOUR = 3600
Result = namedtuple("Result", "uuid notice review")  # as much of a GameReview as the watcher looks at


def at(*args) -> float:
    return datetime(*args, tzinfo=timezone.utc).timestamp()


class MonthsTest(unittest.TestCase):
    def test_covers_late_games_that_chess_com_files_under_the_old_month(self):
        # Real case: a game that ended 1 Nov 2026 04:14 UTC is in the October archive.
        self.assertEqual(watch.months_to_check(at(2026, 11, 1, 4, 20), watch.DAY_S), [(2026, 10), (2026, 11)])
        self.assertEqual(watch.months_to_check(at(2026, 12, 15), watch.DAY_S), [(2026, 12)])
        self.assertEqual(watch.months_to_check(at(2026, 12, 31, 12), watch.DAY_S), [(2026, 12), (2027, 1)])
        self.assertEqual(watch.months_to_check(at(2027, 1, 1, 1), watch.DAY_S), [(2026, 12), (2027, 1)])
        self.assertEqual(watch.months_to_check(at(2027, 3, 1), 14 * watch.DAY_S), [(2027, 2), (2027, 3)])


class WatcherTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "watch.json"
        self.now = START
        self.games: list[dict] = []
        self.fetch = self.patch(watch, "fetch_month", side_effect=lambda *a: (list(self.games), "etag"))
        self.review = self.patch(watch, "review_game", side_effect=lambda record, settings, notice=None: Result(record.uuid, notice, settings.model))
        self.build = self.patch(website, "build")
        self.patch(website, "game_link", side_effect=lambda base, result: f"{base}/{result[0]}")
        # (game, link in the message, what the player is told)
        self.patch(emailer, "build_review", side_effect=lambda result, config, link, note: (result[0], link, note))
        self.notice = self.patch(emailer, "build_notice", side_effect=lambda subject, text, config: ("notice", text))
        self.send = self.patch(emailer, "send")
        self.watcher = self.restart()

    def patch(self, target, name, **kwargs):
        patcher = mock.patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def restart(self, mail="mail settings", **options) -> watch.Watcher:
        state = watch.State.load(self.path, self.now)
        return watch.Watcher("meplayer", Settings(self.path.parent, "gemini-helium"), mail, state,
                             site_url="https://chess.example.com", clock=lambda: self.now, **options)

    def play(self, number: int, time_class="blitz", **changes) -> None:
        self.games.append(game(number, time_class, self.now) | changes)

    def step(self, minutes: float = 1) -> float:
        self.now += minutes * 60
        with self.assertLogs("chess_review", "DEBUG") as logs:
            watch.log.debug("step")
            wait = self.watcher.step()
        self.logs = "\n".join(logs.output)
        return wait

    def sent(self) -> list[str]:
        return [call.args[0][0] for call in self.send.call_args_list if call.args[0][0] != "notice"]

    def test_old_games_are_left_alone_and_a_new_one_is_sent_once(self):
        self.play(1)
        self.step()
        self.assertEqual(self.sent(), [])
        self.play(2)
        self.step()
        self.step()
        self.watcher = self.restart()
        self.step()
        self.assertEqual(self.sent(), ["uuid-2"])

    def test_several_games_between_two_checks_are_all_sent_in_order(self):
        for number in (2, 3, 4):
            self.now += 60
            self.play(number)
        self.games.reverse()
        self.step()
        self.assertEqual(self.sent(), ["uuid-2", "uuid-3", "uuid-4"])

    def test_games_played_while_it_was_off_are_sent_unless_too_old(self):
        self.now += HOUR
        self.play(1)
        self.now += 20 * HOUR
        self.play(2)
        self.now += 5 * HOUR
        self.watcher = self.restart()
        self.step()
        self.assertEqual(self.sent(), ["uuid-2"])
        self.assertIn("Giving up", self.logs)

    def test_filters(self):
        self.watcher = self.restart(time_classes=("rapid",))
        self.now += 60
        self.play(1, "blitz")
        self.play(2, "rapid")
        self.play(3, "rapid", rules="chess960")
        self.step()
        self.assertEqual(self.sent(), ["uuid-2"])
        self.assertIn("chess960", self.logs)

    def test_odd_entries_are_logged_and_do_not_hide_the_games_after_them(self):
        self.now += 60
        self.games.append(None)
        for number, changes in enumerate((
            {"end_time": None}, {"end_time": float("nan")}, {"end_time": START * 1000}, {"end_time": "soon"}, {"white": "x"}, {"uuid": ["x"]},
            {"white": {"username": None}}, {"white": {"username": "other"}},
        )):
            self.play(number, **changes)
        self.play(50)
        self.step()
        self.assertEqual(self.sent(), ["uuid-50"])
        self.assertEqual(self.logs.count("Skipping"), 9)
        self.step()
        self.assertEqual(self.notice.call_count, 1)  # one email about all of them
        self.assertIn("no end time", self.notice.call_args.args[1])
        self.assertIsNone(self.watcher.failing_since)

    def test_unchanged_archive_is_not_read_again_but_pending_games_stay(self):
        self.now += 60
        self.play(1)
        self.send.side_effect = emailer.MailError("down")
        self.step()
        self.fetch.side_effect = lambda user, year, month, etag: (None, etag)
        self.send.side_effect = None
        self.step(2)
        self.assertEqual(self.fetch.call_args.args[3], "etag")
        self.assertEqual(self.sent(), ["uuid-1", "uuid-1"])
        self.assertEqual(self.review.call_count, 1)  # only the email was tried again

    def test_email_failure_survives_a_restart(self):
        self.now += 60
        self.play(1)
        self.send.side_effect = emailer.MailError("down")
        self.step()
        self.send.side_effect = None
        self.watcher = self.restart()
        self.step()
        self.assertTrue(self.watcher.state.is_done("uuid-1"))

    def test_busy_model_is_retried_then_the_facts_are_sent_with_a_note(self):
        def review(record, settings, notice=None):
            if settings.model:
                raise ExplainError("Gemini is busy.", retryable=True)
            return Result(record.uuid, notice, settings.model)

        self.review.side_effect = review
        self.now += 60
        self.play(1)
        for minutes in (1, 1, 2):
            self.step(minutes)
            self.assertEqual(self.sent(), [])
        self.step(4)
        self.assertEqual(self.sent(), ["uuid-1"])
        self.assertIn("Gemini is busy.", self.send.call_args.args[0][2])
        self.assertNotIn("Gemini", self.review.call_args.kwargs["notice"])  # the page is public, so no error texts there

    def test_the_page_is_built_before_its_link_is_sent(self):
        self.now += 60
        self.play(1)
        self.build.side_effect = lambda *a: self.send.assert_not_called()
        self.step()
        self.assertEqual(self.send.call_args.args[0], ("uuid-1", "https://chess.example.com/uuid-1", None))

    def test_no_link_is_sent_while_the_page_cannot_be_built(self):
        self.now += 60
        self.play(1)
        self.build.side_effect = OSError("disk full")
        for _ in range(3):
            self.step(15)
            self.send.assert_not_called()
        self.step(15)
        self.assertEqual(self.sent(), [])
        self.assertIn("disk full", self.notice.call_args.args[1])

    def test_without_email_games_are_published_and_problems_are_logged(self):
        self.watcher = self.restart(mail=None)
        self.now += 60
        self.play(1)
        self.step()
        self.assertEqual(self.watcher.state.games["uuid-1"]["status"], "published")
        self.review.side_effect = [ExplainError("Quota used up."), Result("uuid-2", None, None)]
        self.play(2)
        self.step()
        self.assertEqual(self.watcher.state.games["uuid-2"]["status"], "published without explanations")
        self.assertIn("Quota used up.", self.logs)
        self.review.side_effect = RuntimeError("boom")
        self.play(3)
        for _ in range(4):
            self.step(15)
        self.assertEqual(self.watcher.state.games["uuid-3"]["status"], "failed")
        self.assertIn("could not be reviewed", self.logs)
        self.fetch.side_effect = FetchError("HTTP 403")
        logs = [self.step(15) and self.logs for _ in range(8)]
        self.assertEqual("".join(logs).count("cannot check for new games"), 1)
        self.send.assert_not_called()
        self.assertEqual(self.restart(mail=None).state.games.keys(), {"uuid-1", "uuid-2", "uuid-3"})

    def test_final_model_errors_send_the_facts_right_away(self):
        self.review.side_effect = [ExplainError("Quota used up."), Result("uuid-1", "note", None)]
        self.now += 60
        self.play(1)
        self.step()
        self.assertEqual(self.sent(), ["uuid-1"])
        self.assertIsNone(self.review.call_args.args[1].model)

    def test_a_sent_email_is_not_sent_again_when_recording_it_fails(self):
        self.now += 60
        self.play(1)
        save = watch.write_atomic
        full = lambda path, text: save(path, text) if '"sent"' not in text else self.fail_with(OSError("disk full"))
        with mock.patch.object(watch, "write_atomic", side_effect=full):
            for _ in range(4):
                self.step(15)
        self.assertEqual(self.sent(), ["uuid-1"])
        self.assertEqual(self.notice.call_count, 1)  # one alert about the disk
        self.step(15)
        self.assertEqual(json.loads(self.path.read_text())["games"]["uuid-1"]["status"], "sent")

    def test_without_email_a_review_is_not_repeated_when_recording_it_fails(self):
        self.watcher = self.restart(mail=None)
        self.now += 60
        self.play(1)
        save = watch.write_atomic
        full = lambda path, text: save(path, text) if '"published"' not in text else self.fail_with(OSError("disk full"))
        with mock.patch.object(watch, "write_atomic", side_effect=full):
            for _ in range(4):
                self.step(15)
        self.step(15)
        self.assertEqual(self.review.call_count, 1)
        self.assertEqual(self.watcher.state.games["uuid-1"]["status"], "published")

    def test_a_full_disk_does_not_use_up_the_attempts(self):
        self.now += 60
        self.play(1)
        with mock.patch.object(watch, "write_atomic", side_effect=OSError("disk full")):
            for _ in range(6):
                self.step(15)
        self.review.assert_not_called()
        self.assertEqual(self.notice.call_count, 1)
        self.step(15)
        self.assertEqual(self.sent(), ["uuid-1"])

    def test_disk_alert_is_sent_even_after_email_trouble(self):
        self.now += 60
        self.play(1)
        self.send.side_effect = emailer.MailError("down")
        for _ in range(3):
            self.step(15)
        self.send.side_effect = None
        with mock.patch.object(watch, "write_atomic", side_effect=OSError("disk full")):
            for _ in range(5):
                self.step(15)
        self.assertEqual(self.notice.call_count, 1)

    def test_a_clock_set_back_does_not_stop_the_checks(self):
        self.step()
        polls = self.fetch.call_count
        self.assertLessEqual(self.step(-180), watch.MAX_WAIT_S)
        self.assertEqual(self.fetch.call_count, polls + 1)

    def test_email_trouble_does_not_use_up_the_attempts(self):
        self.now += 60
        self.play(1)
        self.send.side_effect = emailer.MailError("down")
        for _ in range(watch.MAX_REVIEW_ATTEMPTS + 2):
            self.watcher = self.restart()
            self.step()
        self.notice.assert_not_called()

    def test_stopping_leaves_the_next_games_for_later(self):
        for number in (1, 2):
            self.now += 60
            self.play(number)
        self.send.side_effect = lambda *a: self.watcher.stop.set()
        self.step()
        self.assertEqual(self.sent(), ["uuid-1"])
        self.watcher = self.restart()
        self.step()
        self.assertEqual(self.sent(), ["uuid-1", "uuid-2"])

    def fail_with(self, error):
        raise error

    def test_email_retries_do_not_speed_up_polling(self):
        self.now += 60
        self.play(1)
        self.send.side_effect = emailer.MailError("down")
        self.step()
        polls = self.fetch.call_count
        self.fetch.side_effect = FetchError("HTTP 429")
        waits = [self.step(self.wait_minutes) for _ in range(10) if self.set_wait()]
        self.assertLess(self.fetch.call_count - polls, 8)
        self.assertTrue(waits)

    def set_wait(self) -> bool:
        due = [self.watcher.next_poll, *(p.next_try for p in self.watcher.queue.values())]
        self.wait_minutes = max(1, min(due) - self.now) / 60
        return True

    def test_a_game_that_always_fails_ends_in_an_email_and_does_not_block_others(self):
        def review(record, settings, notice=None):
            if record.uuid == "uuid-1":
                raise RuntimeError("boom")
            return Result(record.uuid, notice, settings.model)

        self.review.side_effect = review
        self.now += 60
        self.play(1)
        self.play(2)
        for _ in range(4):
            self.step(15)
        self.assertEqual(self.sent(), ["uuid-2"])
        self.assertIn("boom", self.notice.call_args.args[1])
        self.step(15)
        self.assertEqual(self.notice.call_count, 1)

    def test_a_game_that_kills_the_process_is_not_tried_forever(self):
        self.review.side_effect = KeyboardInterrupt
        self.now += 60
        self.play(1)
        for _ in range(watch.MAX_REVIEW_ATTEMPTS + 1):  # the last one without the model
            self.watcher = self.restart()
            with self.assertRaises(KeyboardInterrupt):
                self.watcher.step()
        self.assertIsNone(self.review.call_args.args[1].model)
        self.watcher = self.restart()
        self.step()
        self.assertEqual(self.review.call_count, watch.MAX_REVIEW_ATTEMPTS + 1)
        self.assertEqual(self.notice.call_count, 1)

    def test_a_waiting_failure_email_does_not_give_a_killer_game_more_tries(self):
        self.send.side_effect = emailer.MailError("down")
        self.review.side_effect = KeyboardInterrupt
        self.now += 60
        self.play(1)
        for _ in range(3 * watch.MAX_REVIEW_ATTEMPTS):
            self.watcher = self.restart()
            try:
                self.step()
            except KeyboardInterrupt:
                pass
        self.assertEqual(self.review.call_count, watch.MAX_REVIEW_ATTEMPTS + 1)
        self.send.side_effect = None
        self.watcher = self.restart()
        self.step()
        self.assertEqual(self.watcher.state.games["uuid-1"]["status"], "failed")

    def test_facts_that_wait_for_the_email_are_prepared_again_without_the_model(self):
        self.send.side_effect = emailer.MailError("down")
        self.review.side_effect = KeyboardInterrupt
        self.now += 60
        self.play(1)
        for _ in range(watch.MAX_REVIEW_ATTEMPTS):
            self.watcher = self.restart()
            with self.assertRaises(KeyboardInterrupt):
                self.watcher.step()
        self.review.side_effect = lambda record, settings, notice=None: Result(record.uuid, notice, settings.model)
        for _ in range(3):
            self.watcher = self.restart()
            self.step()
            self.assertIsNone(self.review.call_args.args[1].model)
        self.assertEqual(self.review.call_count, watch.MAX_REVIEW_ATTEMPTS + 3)
        self.notice.assert_not_called()  # the facts are there, so this is no failure

    def test_a_game_that_cannot_be_read_causes_an_email(self):
        self.now += 60
        self.play(1, pgn="1. P-K4 P-K4")
        self.play(2)
        self.step()
        self.assertEqual(self.sent(), ["uuid-2"])
        self.assertIn("live/1: The game has a move that cannot be read: P-K4", self.notice.call_args.args[1])

    def test_an_unreadable_game_is_reported_once_and_reviewed_if_it_gets_better(self):
        self.now += 60
        self.play(1, pgn="1. P-K4 P-K4")
        self.send.side_effect = emailer.MailError("down")
        self.step()
        self.watcher = self.restart()  # the email did not get out, so it is still due
        self.send.side_effect = None
        with mock.patch.object(self.watcher.state, "save", side_effect=OSError("disk full")):
            self.step()
        self.assertIn("disk full", self.logs)
        self.step()
        self.assertEqual(self.send.call_count, 2)
        for _ in range(3):
            self.watcher = self.restart()
            self.step(60)
        self.assertEqual(self.send.call_count, 2)
        self.games[0]["pgn"] = "1. e4 e5"
        self.step()
        self.assertEqual(self.sent(), ["uuid-1"])

    def test_a_game_corrected_before_the_alert_got_out_is_not_reported_or_sent_twice(self):
        self.now += 60
        self.play(1, pgn="1. P-K4 P-K4")
        self.send.side_effect = emailer.MailError("down")
        self.step()
        self.games[0]["pgn"] = "1. e4 e5"
        self.send.side_effect = lambda message, mail: self.fail_with(emailer.MailError("down")) if message[0] == "notice" else None
        self.step()
        self.send.side_effect = None
        self.step()
        self.watcher = self.restart()
        self.step()
        self.assertEqual(self.sent(), ["uuid-1"])
        self.assertEqual(self.watcher.state.games["uuid-1"]["status"], "sent")

    def test_many_unreadable_games_are_counted_in_the_email(self):
        self.now += 60
        for number in range(13):
            self.play(number, pgn="1. P-K4 P-K4")
        self.step()
        self.assertIn("and 3 more, which are in the log", self.notice.call_args.args[1])

    def test_a_restart_during_the_last_attempt_still_gives_the_facts(self):
        self.review.side_effect = ExplainError("busy", retryable=True)
        self.now += 60
        self.play(1)
        for _ in range(watch.MAX_REVIEW_ATTEMPTS - 1):
            self.step(15)
        self.review.side_effect = KeyboardInterrupt
        self.now += 15 * 60
        with self.assertRaises(KeyboardInterrupt):
            self.watcher.step()
        self.review.side_effect = lambda record, settings, notice=None: Result(record.uuid, notice, settings.model)
        self.watcher = self.restart()
        self.step()
        self.assertEqual(self.sent(), ["uuid-1"])
        self.assertIn("none of the 4 tries so far finished", self.send.call_args.args[0][2])

    def test_a_game_without_moves_is_skipped_without_an_email(self):
        self.now += 60
        self.play(1, pgn='[Event "Live Chess"]\n[Date "2026.12.15"]\n\n0-1')
        self.play(2)
        self.step()
        self.assertEqual(self.sent(), ["uuid-2"])
        self.assertIn("ended before the first move", self.logs)
        self.notice.assert_not_called()

    def test_the_email_does_not_deny_explanations_that_the_page_has(self):
        self.review.side_effect = lambda record, settings, notice=None: (
            Result(record.uuid, None, "from an earlier run") if settings.model is None else self.fail_with(ExplainError("Quota used up.")))
        self.now += 60
        self.play(1)
        self.step()
        self.assertIsNone(self.send.call_args.args[0][2])
        self.assertEqual(self.watcher.state.games["uuid-1"]["status"], "sent")

    def test_the_command_for_another_try_has_the_same_options(self):
        self.review.side_effect = [ExplainError("Quota used up."), Result("uuid-1", None, None)]
        self.watcher.settings = Settings(self.path.parent, "gemini-4-hydrogen", effort="low", seconds=0.25, max_moments=4)
        self.now += 60
        self.play(1)
        self.step()
        command = self.send.call_args.args[0][2].partition("python -m chess_review ")[2].split()
        args = watch.cli._parse_args(command)
        settings = watch.cli.settings_from(args)
        self.assertEqual((args.username, settings), ("meplayer", self.watcher.settings))
        self.assertEqual(args.game_url, self.games[0]["url"])

    def test_a_long_outage_sends_one_alert_and_then_recovers(self):
        self.fetch.side_effect = FetchError("HTTP 403")
        waits = [self.step(15) for _ in range(8)]
        self.assertEqual(self.notice.call_count, 1)
        self.assertIn("HTTP 403", self.notice.call_args.args[1])
        self.assertEqual(waits[-1], watch.MAX_WAIT_S)
        self.fetch.side_effect = lambda *a: (list(self.games), "etag")
        self.play(1)
        self.assertEqual(self.step(15), 60)
        self.assertEqual(self.sent(), ["uuid-1"])

    def test_unusable_state_file_stops_the_start(self):
        for text in ("", "{", "[]", '{"version": 99}', '{"version": 1, "watching_since": null, "games": {}}',
                     '{"version": 1, "watching_since": Infinity, "games": {}}',
                     '{"version": 1, "watching_since": 1, "games": {"a": {"status": "snet", "attempts": 0, "end_time": 1}}}',
                     '{"version": 1, "watching_since": 1, "games": {"a": 5}}'):
            self.path.write_text(text)
            with self.subTest(text), self.assertRaisesRegex(ValueError, "Delete it"):
                self.restart()
        self.assertEqual(self.path.read_text(), text)

    def test_state_file_records_the_outcome(self):
        self.now += 60
        self.play(1)
        self.step()
        self.assertEqual(json.loads(self.path.read_text())["games"]["uuid-1"]["status"], "sent")


class StartTest(unittest.TestCase):
    """The real start-up path; only chess.com, the mail server and the Stockfish lookup are replaced."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = folder.name
        environment = {"GEMINI_API_KEY": "placeholder", "GMAIL_ADDRESS": "me@example.com", "GMAIL_APP_PASSWORD": "x"}
        self.login = mock.Mock()
        for patcher in (
            mock.patch.dict(os.environ, environment), mock.patch.object(watch, "find_stockfish"),
            mock.patch.object(emailer, "check_login", self.login), mock.patch.object(watch.signal, "signal"),
            mock.patch.object(watch.cli, "setup_logging"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def main(self, *extra) -> int:
        return watch.main(["meplayer", "--out", self.out, *extra])

    def test_wrong_settings_stop_it_before_it_watches(self):
        with mock.patch.object(watch.Watcher, "run") as run:
            self.login.side_effect = emailer.MailError("bad login")
            self.assertEqual(self.main(), 1)
            for name in ("GEMINI_API_KEY", "GMAIL_APP_PASSWORD"):
                with mock.patch.dict(os.environ, {name: ""}):
                    self.assertEqual(self.main(), 1)
            with mock.patch.dict(os.environ, {"SITE_URL": "ftp://example.com"}):
                self.assertEqual(self.main(), 1)
            run.assert_not_called()

    def test_email_can_be_turned_off_but_is_never_just_missing(self):
        with mock.patch.object(watch.Watcher, "run"), mock.patch.dict(os.environ, {"GMAIL_ADDRESS": "", "GMAIL_APP_PASSWORD": ""}):
            self.assertEqual(self.main(), 1)
            self.assertEqual(self.main("--no-email"), 0)
        self.login.assert_not_called()

    def test_a_second_watcher_refuses_to_start(self):
        codes = []
        with mock.patch.object(watch.Watcher, "run", side_effect=lambda: codes.append(self.main())):
            self.assertEqual(self.main(), 0)
        self.assertEqual(codes, [1])


if __name__ == "__main__":
    unittest.main()
