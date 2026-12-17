from typing import Any
from uuid import uuid4

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.agent import process_submission
from app.config import Settings
from app.departments import FALLBACK_DEPARTMENT
from app.storage import InMemoryStorage


def _test_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "api_key": "test-key",
        "ollama_model": "qwen2.5:3b",
        "ollama_timeout_s": 5.0,
        "agent_max_retries": 2,
    }
    defaults.update(overrides)
    return Settings(**defaults)


async def test_single_department_routing_via_tool_call() -> None:
    storage = InMemoryStorage()
    msg_id = str(uuid4())
    sender = "jan.nowak@example.com"
    original_text = "Chciałbym zgłosić urlop wypoczynkowy na jutro."
    await storage.create_message(
        message_id=msg_id,
        sender=sender,
        message=original_text,
        model="qwen2.5:3b",
    )

    sent_emails: list[dict[str, str]] = []

    async def fake_sender(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
        sent_emails.append(
            {"recipient": recipient, "subject": subject, "body": body, "reply_to": reply_to}
        )

    def llm_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="send_department_email",
                        args={"recipients": ["kadry@example.com"]},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Przekazano do działu kadr.")])

    decisions = await process_submission(
        message_id=msg_id,
        sender_email=sender,
        message=original_text,
        storage=storage,
        email_sender=fake_sender,
        model=FunctionModel(llm_fn),
        cfg=_test_settings(),
    )

    assert len(decisions) == 1
    assert decisions[0].recipient == "kadry@example.com"
    assert decisions[0].is_fallback is False

    assert len(sent_emails) == 1
    assert sent_emails[0]["recipient"] == "kadry@example.com"
    assert sent_emails[0]["reply_to"] == sender
    assert original_text in sent_emails[0]["body"]

    saved = await storage.get_message(msg_id)
    assert saved is not None
    assert saved["status"] == "routed"
    assert saved["attempts"] == 1
    assert len(saved["decisions"]) == 1


async def test_multi_department_routing_and_deduplication() -> None:
    storage = InMemoryStorage()
    msg_id = str(uuid4())
    sender = "marta.wisniewska@example.com"
    original_text = "Nie działa mi laptop służbowy oraz chcę złożyć wniosek o urlop na piątek."
    await storage.create_message(
        message_id=msg_id,
        sender=sender,
        message=original_text,
        model="qwen2.5:3b",
    )

    sent_emails: list[dict[str, str]] = []

    async def fake_sender(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
        sent_emails.append(
            {"recipient": recipient, "subject": subject, "body": body, "reply_to": reply_to}
        )

    def llm_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="send_department_email",
                        # Lista z celowym duplikatem w obrębie jednego wywołania:
                        args={
                            "recipients": [
                                "help-desk@example.com",
                                "kadry@example.com",
                                "kadry@example.com",
                            ]
                        },
                    ),
                    # Celowy duplikat tego samego działu w osobnym wywołaniu — powinien zostać odfiltrowany:
                    ToolCallPart(
                        tool_name="send_department_email",
                        args={"recipients": ["kadry@example.com"]},
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Przekazano do help-desku oraz kadr.")])

    decisions = await process_submission(
        message_id=msg_id,
        sender_email=sender,
        message=original_text,
        storage=storage,
        email_sender=fake_sender,
        model=FunctionModel(llm_fn),
        cfg=_test_settings(),
    )

    assert [d.recipient for d in decisions] == ["help-desk@example.com", "kadry@example.com"]
    assert len(sent_emails) == 2
    assert {e["reply_to"] for e in sent_emails} == {sender}

    saved = await storage.get_message(msg_id)
    assert saved is not None
    assert saved["status"] == "routed"
    assert len(saved["decisions"]) == 2


async def test_retries_when_model_skips_tool_then_recovers() -> None:
    storage = InMemoryStorage()
    msg_id = str(uuid4())
    sender = "piotr.zielinski@example.com"
    original_text = "Padł serwer produkcyjny i VPN w biurze nie łączy."
    await storage.create_message(
        message_id=msg_id,
        sender=sender,
        message=original_text,
        model="qwen2.5:3b",
    )

    sent_emails: list[dict[str, str]] = []

    async def fake_sender(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
        sent_emails.append(
            {"recipient": recipient, "subject": subject, "body": body, "reply_to": reply_to}
        )

    call_count = 0

    def flaky_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        # Pierwsza próba: model odpowiada samym tekstem bez tool calla
        if call_count == 1:
            return ModelResponse(parts=[TextPart(content="To sprawa dla działu IT.")])
        # Druga próba (pierwszy retry): model wywołuje narzędzie
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="send_department_email",
                        args={"recipients": ["it@example.com"]},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Wysłano do IT.")])

    decisions = await process_submission(
        message_id=msg_id,
        sender_email=sender,
        message=original_text,
        storage=storage,
        email_sender=fake_sender,
        model=FunctionModel(flaky_llm),
        cfg=_test_settings(agent_max_retries=2),
    )

    assert len(decisions) == 1
    assert decisions[0].recipient == "it@example.com"
    assert decisions[0].is_fallback is False

    saved = await storage.get_message(msg_id)
    assert saved is not None
    assert saved["status"] == "routed"
    assert saved["attempts"] == 2


async def test_fallback_to_other_and_fallback_status_after_two_retries() -> None:
    storage = InMemoryStorage()
    msg_id = str(uuid4())
    sender = "klient@example.com"
    original_text = "Wiadomość, przy której lokalny model uległ awarii."
    await storage.create_message(
        message_id=msg_id,
        sender=sender,
        message=original_text,
        model="qwen2.5:3b",
    )

    sent_emails: list[dict[str, str]] = []

    async def fake_sender(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
        sent_emails.append(
            {"recipient": recipient, "subject": subject, "body": body, "reply_to": reply_to}
        )

    llm_invocations = 0

    def broken_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal llm_invocations
        llm_invocations += 1
        raise RuntimeError("Ollama connection refused")

    decisions = await process_submission(
        message_id=msg_id,
        sender_email=sender,
        message=original_text,
        storage=storage,
        email_sender=fake_sender,
        model=FunctionModel(broken_llm),
        cfg=_test_settings(agent_max_retries=2),
    )

    # 1 próba pierwotna + 2 ponowienia = 3 wywołania
    assert llm_invocations == 3
    assert len(decisions) == 1
    assert decisions[0].recipient == FALLBACK_DEPARTMENT
    assert decisions[0].is_fallback is True

    assert len(sent_emails) == 1
    assert sent_emails[0]["recipient"] == FALLBACK_DEPARTMENT
    assert sent_emails[0]["reply_to"] == sender
    assert original_text in sent_emails[0]["body"]

    saved = await storage.get_message(msg_id)
    assert saved is not None
    assert saved["status"] == "fallback"
    assert saved["attempts"] == 3
    assert "Ollama connection refused" in (saved["error"] or "")
    assert saved["decisions"][0]["is_fallback"] is True


async def test_failed_status_when_both_llm_and_fallback_smtp_fail() -> None:
    storage = InMemoryStorage()
    msg_id = str(uuid4())
    sender = "klient@example.com"
    original_text = "Wiadomość przy jednoczesnej awarii LLM i SMTP."
    await storage.create_message(
        message_id=msg_id,
        sender=sender,
        message=original_text,
        model="qwen2.5:3b",
    )

    async def broken_sender(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
        raise ConnectionError("SMTP server down")

    def broken_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("Ollama connection refused")

    decisions = await process_submission(
        message_id=msg_id,
        sender_email=sender,
        message=original_text,
        storage=storage,
        email_sender=broken_sender,
        model=FunctionModel(broken_llm),
        cfg=_test_settings(agent_max_retries=2),
    )

    assert decisions == []
    saved = await storage.get_message(msg_id)
    assert saved is not None
    assert saved["status"] == "failed"
    assert saved["attempts"] == 3
    assert "Ollama connection refused" in (saved["error"] or "")
    assert "SMTP server down" in (saved["error"] or "")
