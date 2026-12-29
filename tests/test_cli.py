import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from chess_review import cli, emailer, explain, pipeline
from tests.helpers import analysed_plies, game_record
from tests.test_pipeline import ANSWER

ENVIRONMENT = {"GEMINI_API_KEY": "placeholder", "GMAIL_ADDRESS": "me@example.com", "GMAIL_APP_PASSWORD": "x",
               "CHESSCOM_USERNAME": "MePlayer"}


class CliTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = folder.name
        self.find = self.patch(cli, "find_game", return_value=game_record())
        self.engine = self.patch(pipeline, "analyse_game", side_effect=analysed_plies)
        self.model = self.patch(explain, "_call", return_value=(ANSWER, 10, 5))
        self.send = self.patch(emailer, "send")
        self.patch(cli, "setup_logging")

    def patch(self, target, name, **kwargs):
        patcher = mock.patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def main(self, *extra, username="meplayer", **environment) -> int:
        with mock.patch.dict(os.environ, ENVIRONMENT | environment), mock.patch("builtins.print"):
            return cli.main([username, "--out", self.out, *extra])

    def test_email_is_sent_only_when_asked(self):
        self.assertEqual(self.main(), 0)
        self.send.assert_not_called()
        self.assertEqual(self.main("--email", EMAIL_TO="you@example.com"), 0)
        self.assertEqual(self.send.call_args.args[0]["To"], "you@example.com")

    def test_the_page_exists_when_the_email_with_its_link_goes_out(self):
        page = Path(self.out) / "meplayer" / "site" / "games" / "uuid-1.html"
        self.send.side_effect = lambda message, config: self.assertTrue(page.exists())
        self.assertEqual(self.main("--email", SITE_URL="https://chess.example.com/"), 0)
        self.assertIn("https://chess.example.com/games/uuid-1.html", self.send.call_args.args[0].get_content())

    def test_a_review_of_somebody_else_does_not_link_into_the_players_site(self):
        self.find.return_value = game_record(username="them")
        with self.assertLogs("chess_review", "WARNING"):
            self.assertEqual(self.main("--email", username="them", SITE_URL="https://chess.example.com"), 0)
        self.assertNotIn("chess.example.com", self.send.call_args.args[0].get_content())

    def test_spaces_around_the_username_do_not_matter(self):
        self.assertEqual(self.main(username=" MePlayer "), 0)
        self.assertEqual(self.find.call_args.args, ("meplayer",))

    def test_refresh_reaches_the_pipeline(self):
        self.main()
        self.main()
        self.assertEqual(self.model.call_count, 1)
        self.main("--refresh")
        self.assertEqual(self.model.call_count, 2)

    def test_missing_settings_are_reported_before_any_work(self):
        self.assertEqual(self.main(GEMINI_API_KEY=""), 1)
        self.assertEqual(self.main("--email", GMAIL_APP_PASSWORD=""), 1)
        self.assertEqual(self.main("--email", SITE_URL="chess.example.com"), 1)
        self.find.assert_not_called()

    def test_free_paths_need_no_key_and_never_call_the_model(self):
        self.assertEqual(self.main("--no-llm", GEMINI_API_KEY=""), 0)
        self.assertEqual(self.main("--show-prompt", GEMINI_API_KEY=""), 0)
        self.model.assert_not_called()

    def test_max_effort_is_refused_for_gemini(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.main("--effort", "max")


if __name__ == "__main__":
    unittest.main()
