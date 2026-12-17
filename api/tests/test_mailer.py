from unittest.mock import MagicMock, patch

import pytest

from app.departments import ALLOWED_RECIPIENTS
from app.mailer import build_message, send_email


@pytest.mark.parametrize("recipient", sorted(ALLOWED_RECIPIENTS))
def test_build_message_allows_all_configured_departments(recipient: str) -> None:
    msg = build_message(
        recipient=recipient,
        subject="Zgłoszenie testowe",
        body="Treść po polsku: ąęćłńóśźż",
        reply_to="jan.nowak@example.com",
    )

    assert msg["To"] == recipient
    assert msg["Reply-To"] == "jan.nowak@example.com"
    assert msg["Subject"] == "Zgłoszenie testowe"
    assert "ąęćłńóśźż" in msg.get_content()


def test_build_message_rejects_unallowed_recipient() -> None:
    with pytest.raises(ValueError, match="spoza dozwolonej listy"):
        build_message(
            recipient="attacker@evil.example.com",
            subject="Test",
            body="Treść",
            reply_to="jan.nowak@example.com",
        )


def test_build_message_strips_header_injection_newlines() -> None:
    msg = build_message(
        recipient="it@example.com",
        subject="Awaria VPN\r\nBcc: secret@evil.example.com",
        body="Nie działa VPN.",
        reply_to="jan.nowak@example.com\r\nCc: leak@evil.example.com",
    )

    assert "\r" not in msg["Subject"]
    assert "\n" not in msg["Subject"]
    assert "\r" not in msg["Reply-To"]
    assert "\n" not in msg["Reply-To"]


async def test_send_email_uses_smtp_with_reply_to() -> None:
    smtp_instance = MagicMock()
    smtp_cm = MagicMock()
    smtp_cm.__enter__.return_value = smtp_instance

    with patch("app.mailer.smtplib.SMTP", return_value=smtp_cm) as smtp_cls:
        await send_email(
            recipient="help-desk@example.com",
            subject="Problem z drukarką",
            body="Drukarka na 2. piętrze zacina papier.",
            reply_to="anna.kowalska@example.com",
        )

    smtp_cls.assert_called_once()
    smtp_instance.send_message.assert_called_once()
    sent_msg = smtp_instance.send_message.call_args.args[0]
    assert sent_msg["To"] == "help-desk@example.com"
    assert sent_msg["Reply-To"] == "anna.kowalska@example.com"
