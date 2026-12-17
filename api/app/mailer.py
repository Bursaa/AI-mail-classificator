import asyncio
import smtplib
from collections.abc import Awaitable, Callable
from email.message import EmailMessage
from email.utils import formatdate, make_msgid

from app.config import settings
from app.departments import ALLOWED_RECIPIENTS

EmailSender = Callable[..., Awaitable[None]]


def _clean_header(value: str, max_len: int = 200) -> str:
    """Usuwa znaki nowej linii i nadmiarowe białe znaki (ochrona przed CRLF header injection)."""
    return " ".join(value.split())[:max_len]


def build_message(
    *,
    recipient: str,
    subject: str,
    body: str,
    reply_to: str,
    mail_from: str | None = None,
) -> EmailMessage:
    normalized_recipient = recipient.strip().lower()
    if normalized_recipient not in ALLOWED_RECIPIENTS:
        raise ValueError(f"Adres odbiorcy spoza dozwolonej listy działów: {recipient}")

    clean_reply_to = _clean_header(reply_to, max_len=254)
    if not clean_reply_to:
        raise ValueError("Nagłówek Reply-To nie może być pusty.")

    msg = EmailMessage()
    msg["From"] = _clean_header(mail_from or settings.mail_from, max_len=254)
    msg["To"] = normalized_recipient
    msg["Reply-To"] = clean_reply_to
    msg["Subject"] = _clean_header(subject) or "Nowe zgłoszenie użytkownika"
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="ai-router.local")
    msg.set_content(body, charset="utf-8")
    return msg


def _send_sync(msg: EmailMessage) -> None:
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as smtp:
        smtp.send_message(msg)


async def send_email(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
    msg = build_message(
        recipient=recipient,
        subject=subject,
        body=body,
        reply_to=reply_to,
    )
    # smtplib jest synchroniczny, dlatego wysyłkę wykonujemy w puli wątków bez blokowania pętli zdarzeń.
    await asyncio.to_thread(_send_sync, msg)
