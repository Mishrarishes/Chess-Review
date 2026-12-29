"""Tell the player by email that a review is ready, with a link to its page.

Plain text on purpose: the page has the boards, and a short message reads the same in every mail program.
"""

from __future__ import annotations

import os
import smtplib
import ssl
from dataclasses import dataclass, field
from email.message import EmailMessage
from email.utils import formatdate, make_msgid

from .facts import CriticalMoment
from .pipeline import GameReview, count_text

SMTP_TIMEOUT_S = 30


class MailError(RuntimeError):
    """The email settings are incomplete, or the mail server did not accept the message."""


@dataclass(frozen=True)
class MailConfig:
    sender: str
    password: str = field(repr=False)
    recipient: str
    host: str = "smtp.gmail.com"
    port: int = 465

    @classmethod
    def from_env(cls) -> MailConfig:
        sender = os.environ.get("GMAIL_ADDRESS", "").strip()
        # Google shows app passwords in groups of four; the spaces are not part of the password.
        password = "".join(os.environ.get("GMAIL_APP_PASSWORD", "").split())
        missing = [name for name, value in (("GMAIL_ADDRESS", sender), ("GMAIL_APP_PASSWORD", password)) if not value]
        if missing:
            raise MailError(f"Email is not set up. Set {' and '.join(missing)}.")
        recipient = os.environ.get("EMAIL_TO", "").strip() or sender
        for name, address in (("GMAIL_ADDRESS", sender), ("EMAIL_TO", recipient)):
            if address.count("@") != 1 or any(c.isspace() or c in ",;<>" for c in address):
                raise MailError(f"{name} must be a single email address.")
        return cls(sender, password, recipient)


def _connect(config: MailConfig) -> smtplib.SMTP_SSL:
    # The default context checks the server's certificate and host name.
    server = smtplib.SMTP_SSL(config.host, config.port, local_hostname="localhost", timeout=SMTP_TIMEOUT_S,
                              context=ssl.create_default_context())
    try:
        server.login(config.sender, config.password)
    except BaseException:
        server.close()
        raise
    return server


def _mail_error(error: Exception) -> MailError:
    if isinstance(error, smtplib.SMTPAuthenticationError):
        return MailError(
            "The mail server rejected the login. GMAIL_APP_PASSWORD must be an app password from "
            "myaccount.google.com/apppasswords, not your normal password."
        )
    return MailError(f"Could not send email: {type(error).__name__}: {error}")


def check_login(config: MailConfig) -> None:
    """Log in and out again, so wrong settings show up now and not after the next game."""
    try:
        _hang_up(_connect(config))
    except (smtplib.SMTPException, OSError) as e:
        raise _mail_error(e) from e


def send(message: EmailMessage, config: MailConfig) -> None:
    """Send a finished message. Returning means the server accepted it; MailError means it may be sent again."""
    try:
        server = _connect(config)
        try:
            server.send_message(message)
        finally:
            _hang_up(server)
    except (smtplib.SMTPException, OSError) as e:
        raise _mail_error(e) from e


def _hang_up(server: smtplib.SMTP_SSL) -> None:
    # Trouble while saying goodbye says nothing about the message, and must not cause it to be sent twice.
    try:
        server.quit()
    except (smtplib.SMTPException, OSError):
        server.close()


def _new_message(subject: str, config: MailConfig) -> EmailMessage:
    """Headers are set once, when the message is written, so sending it again is recognisably the same message."""
    message = EmailMessage()
    message["Subject"] = " ".join(subject.split())
    message["From"] = config.sender
    message["To"] = config.recipient
    message["Date"] = formatdate(localtime=False)
    message["Message-ID"] = make_msgid(domain="chess-review.invalid")  # the default would reveal this machine's name
    return message


def build_notice(subject: str, text: str, config: MailConfig) -> EmailMessage:
    """A plain-text message."""
    message = _new_message(subject, config)
    message.set_content(text)
    return message


def subject(result: GameReview) -> str:
    ctx = result.ctx
    found = {label: n for label, n in result.analysis.counts.items() if n}
    return (
        f"Chess review vs {ctx.opponent}: {ctx.result}, "
        + (count_text(dict(reversed(found.items()))) if found else "no significant mistakes")
    )


def _moment_text(moment: CriticalMoment, result: GameReview, full: bool) -> str:
    explanation = result.review.explanations.get(moment.ply) if result.review else None
    lines = [
        f"{moment.label.capitalize()}: {moment.move_label}{moment.played_san}, better was {moment.best_san} "
        f"(winning chance {moment.win_before:.0f}% -> {moment.win_after:.0f}%)"
    ]
    if explanation:
        lines.append(explanation.headline)
    if full and explanation:
        lines += [explanation.why, explanation.idea, f"Lesson: {explanation.lesson}"]
        if explanation.unverified_moves:
            lines.append(f"Check this one: {', '.join(explanation.unverified_moves)} is not in the engine lines.")
    elif full:
        lines += [f"- {fact}" for fact in moment.facts]
    return "\n".join(line for line in lines if line)


def build_review(result: GameReview, config: MailConfig, link: str | None, note: str | None = None) -> EmailMessage:
    """A short message that leads to the game's page. Without a `link` there is nowhere to go, so it has the full text.

    `note` is only for the player, for example why there are no explanations.
    """
    ctx = result.ctx
    parts = [
        f"{ctx.player} vs {ctx.opponent}, {ctx.time_control}: {ctx.result}.",
        f"Read the review: {link}" if link else "",
        note or "",
        *(_moment_text(m, result, full=link is None) for m in result.analysis.moments),
        "" if result.analysis.moments else "No move cost you a meaningful share of your winning chances.",
        "" if link else f"Game: {result.record.url}\n\nThis message has the whole review because there is no web address to link to (SITE_URL in the README).",
    ]
    return build_notice(subject(result), "\n\n".join(part for part in parts if part), config)
