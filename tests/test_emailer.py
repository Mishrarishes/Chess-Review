import os
import smtplib
import ssl
import unittest
from dataclasses import replace
from unittest import mock

from chess_review import emailer
from chess_review.emailer import MailConfig, MailError
from tests.helpers import game_review

CONFIG = MailConfig("me@example.com", "placeholder", "me@example.com")


LINK = "https://chess.example.com/games/uuid-1.html"


class MessageTest(unittest.TestCase):
    def text(self, link=LINK, note=None, **kwargs) -> str:
        message = emailer.build_review(game_review(**kwargs), CONFIG, link, note)
        self.assertEqual(message.get_content_type(), "text/plain")
        return message.get_content()

    def test_short_message_has_the_link_and_the_headlines_only(self):
        text = self.text(moments=3)
        self.assertEqual((text.count(LINK), text.count("Head & line")), (1, 3))
        self.assertNotIn("wins a pawn", text)
        self.assertLess(len(text), 600)

    def test_without_a_link_the_message_has_everything(self):
        text = self.text(link=None)
        for part in ("Nxe5 wins a pawn.", "Lesson: A lesson.", "SITE_URL", "https://www.chess.com/game/live/uuid-1"):
            self.assertIn(part, text)
        self.assertIn("- Your opponent's best reply is Nf6.", self.text(link=None, explained=False))
        self.assertNotIn("Set SITE_URL", text)  # it may be set, but belong to another player's site

    def test_the_note_and_a_clean_game_are_mentioned(self):
        self.assertIn("quota used up", self.text(note="No explanations: quota used up.", explained=False))
        self.assertIn("No move cost you", self.text(moments=0))

    def test_subject(self):
        message = emailer.build_review(game_review(), CONFIG, LINK)
        self.assertEqual(message["Subject"], "Chess review vs them: you lost (checkmated), 1 blunder")


class SendTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(smtplib, "SMTP_SSL")
        self.smtp = patcher.start()
        self.addCleanup(patcher.stop)
        self.server = self.smtp.return_value
        self.message = emailer.build_notice("Subject\nline", "text", replace(CONFIG, recipient="you@example.com"))

    def test_message_goes_to_the_recipient_over_checked_tls(self):
        emailer.send(self.message, CONFIG)
        self.server.send_message.assert_called_once_with(self.message)
        self.assertEqual((self.message["Subject"], self.message["To"]), ("Subject line", "you@example.com"))
        context = self.smtp.call_args.kwargs["context"]
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertNotIn("placeholder", self.message.as_string())

    def test_trouble_after_the_message_was_accepted_is_not_a_failure(self):
        # Reporting it as one made the watcher send the same email again and again.
        for trouble in (smtplib.SMTPResponseException(421, b"bye"), smtplib.SMTPServerDisconnected(), TimeoutError()):
            self.server.quit.side_effect = trouble
            emailer.send(self.message, CONFIG)

    def test_sending_again_keeps_the_same_message_id(self):
        first = self.message["Message-ID"]
        emailer.send(self.message, CONFIG)
        emailer.send(self.message, CONFIG)
        self.assertEqual(self.message.get_all("Message-ID"), [first])

    def test_refused_message_is_a_mail_error(self):
        self.server.send_message.side_effect = smtplib.SMTPDataError(550, b"no")
        with self.assertRaises(MailError):
            emailer.send(self.message, CONFIG)

    def test_wrong_password_is_explained_without_showing_it(self):
        self.server.login.side_effect = smtplib.SMTPAuthenticationError(535, b"bad credentials")
        with self.assertRaises(MailError) as caught:
            emailer.check_login(CONFIG)
        self.assertIn("app password", str(caught.exception))
        self.assertNotIn("placeholder", str(caught.exception) + repr(CONFIG))

    def test_network_trouble_becomes_a_mail_error(self):
        self.smtp.side_effect = TimeoutError("timed out")
        with self.assertRaises(MailError):
            emailer.send(self.message, CONFIG)


class ConfigTest(unittest.TestCase):
    def config(self, **env):
        with mock.patch.dict(os.environ, env, clear=True):
            return MailConfig.from_env()

    def test_reads_settings_and_drops_spaces_from_the_password(self):
        config = self.config(GMAIL_ADDRESS="me@example.com", GMAIL_APP_PASSWORD="abcd efgh")
        self.assertEqual((config.password, config.recipient), ("abcdefgh", "me@example.com"))
        config = self.config(GMAIL_ADDRESS="me@example.com", GMAIL_APP_PASSWORD="x", EMAIL_TO="you@example.com")
        self.assertEqual((config.sender, config.recipient), ("me@example.com", "you@example.com"))

    def test_missing_or_malformed_settings(self):
        with self.assertRaisesRegex(MailError, "GMAIL_ADDRESS and GMAIL_APP_PASSWORD"):
            self.config()
        for bad in ("nobody", "a@b.c, d@e.f", "a@b.c\nBcc: x@y.z"):
            with self.subTest(bad), self.assertRaisesRegex(MailError, "EMAIL_TO"):
                self.config(GMAIL_ADDRESS="me@example.com", GMAIL_APP_PASSWORD="x", EMAIL_TO=bad)


if __name__ == "__main__":
    unittest.main()
