import json
import logging
from typing import Any

from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.config import Settings
from app.logging_config import JsonFormatter
from app.main import create_app
from app.storage import InMemoryStorage


def _build_test_setup(**cfg_overrides: Any):
    cfg = Settings(
        api_key="secret-test-api-key",
        ollama_model="qwen2.5:3b",
        agent_max_retries=2,
        **cfg_overrides,
    )
    storage = InMemoryStorage()
    sent_emails: list[dict[str, str]] = []

    async def fake_sender(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
        sent_emails.append(
            {"recipient": recipient, "subject": subject, "body": body, "reply_to": reply_to}
        )

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="send_department_email",
                        args={"recipients": ["help-desk@example.com"]},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Zgłoszenie wysłane.")])

    app = create_app(
        cfg=cfg,
        storage=storage,
        email_sender=fake_sender,
        model=FunctionModel(fake_llm),
    )
    return app, storage, sent_emails, cfg


def test_swagger_docs_exposed_at_api_v1_docs() -> None:
    app, _, _, _ = _build_test_setup()
    with TestClient(app) as client:
        docs_resp = client.get("/api/v1/docs")
        assert docs_resp.status_code == 200
        assert "swagger" in docs_resp.text.lower()

        openapi_resp = client.get("/api/v1/openapi.json")
        assert openapi_resp.status_code == 200
        schema = openapi_resp.json()
        assert "/api/v1/messages" in schema["paths"]
        assert "APIKeyHeader" in schema["components"]["securitySchemes"]


def test_healthcheck_returns_ok_without_auth() -> None:
    app, _, _, _ = _build_test_setup()
    with TestClient(app) as client:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database"] is True
        assert body["worker_running"] is True


def test_messages_endpoint_requires_valid_api_key() -> None:
    app, _, _, _ = _build_test_setup()
    payload = {"email": "jan.nowak@example.com", "message": "Nie działa mi komputer"}

    with TestClient(app) as client:
        missing = client.post("/api/v1/messages", json=payload)
        assert missing.status_code == 401

        wrong = client.post(
            "/api/v1/messages",
            json=payload,
            headers={"X-API-Key": "wrong-key"},
        )
        assert wrong.status_code == 401


def test_messages_endpoint_validates_payload() -> None:
    app, _, _, cfg = _build_test_setup()
    headers = {"X-API-Key": cfg.api_key}

    with TestClient(app) as client:
        bad_email = client.post(
            "/api/v1/messages",
            json={"email": "not-an-email", "message": "Test"},
            headers=headers,
        )
        assert bad_email.status_code == 422

        blank_msg = client.post(
            "/api/v1/messages",
            json={"email": "jan.nowak@example.com", "message": "   "},
            headers=headers,
        )
        assert blank_msg.status_code == 422


def test_messages_endpoint_returns_202_and_processes_asynchronously() -> None:
    app, storage, sent_emails, cfg = _build_test_setup()
    headers = {"X-API-Key": cfg.api_key}
    payload = {
        "email": "jan.nowak@example.com",
        "message": "Nie działa mi komputer po dzisiejszej aktualizacji.",
    }

    with TestClient(app) as client:
        resp = client.post("/api/v1/messages", json=payload, headers=headers)
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "queued"
        msg_id = data["id"]

        # Przy zamykaniu kontekstu TestClient lifespan czeka na opróżnienie kolejki workera (drain)

    assert len(sent_emails) == 1
    assert sent_emails[0]["recipient"] == "help-desk@example.com"
    assert sent_emails[0]["reply_to"] == "jan.nowak@example.com"
    assert "Nie działa mi komputer" in sent_emails[0]["body"]

    record = storage._items[msg_id]
    assert record.data["status"] == "routed"
    assert record.decisions[0]["recipient"] == "help-desk@example.com"


def test_messages_endpoint_returns_503_when_queue_is_full() -> None:
    app, storage, _, cfg = _build_test_setup(queue_max_size=1)
    headers = {"X-API-Key": cfg.api_key}
    payload = {"email": "jan.nowak@example.com", "message": "Test przepełnienia kolejki"}

    with TestClient(app) as client:
        # Zatrzymujemy konsumpcję, aby deterministycznie zapełnić kolejkę o rozmiarze 1
        for worker_task in app.state.worker._tasks:
            worker_task.cancel()

        first = client.post("/api/v1/messages", json=payload, headers=headers)
        assert first.status_code == 202

        second = client.post("/api/v1/messages", json=payload, headers=headers)
        assert second.status_code == 503
        second_records = [
            entry for entry in storage._items.values() if entry.data["status"] == "failed"
        ]
        assert len(second_records) == 1

        # Opróżniamy sztucznie zablokowany element przed wyjściem z TestClient
        app.state.worker._queue.get_nowait()
        app.state.worker._queue.task_done()


def test_json_formatter_outputs_structured_json() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="app.agent",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Agent wysłał wiadomość",
        args=(),
        exc_info=None,
    )
    record.event = "department_email_sent"
    record.recipient = "kadry@example.com"

    formatted = formatter.format(record)
    parsed = json.loads(formatted)
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "app.agent"
    assert parsed["event"] == "department_email_sent"
    assert parsed["recipient"] == "kadry@example.com"


async def test_startup_recovers_unfinished_messages_without_duplicates() -> None:
    from uuid import uuid4
    from app.storage import RoutingDecisionRecord

    cfg = Settings(api_key="secret-test-api-key", ollama_model="qwen2.5:3b", agent_max_retries=2)
    storage = InMemoryStorage()

    # 1) Zgłoszenie 'queued' sprzed restartu
    queued_id = str(uuid4())
    await storage.create_message(
        message_id=queued_id,
        sender="jan.nowak@example.com",
        message="Nie działa mi komputer.",
        model="qwen2.5:3b",
    )

    # 2) Zgłoszenie wielowątkowe 'processing' przerwane po wysłaniu pierwszego maila (kadry@)
    partial_id = str(uuid4())
    await storage.create_message(
        message_id=partial_id,
        sender="anna.kowalska@example.com",
        message="Proszę o zaświadczenie o zarobkach i naprawę drukarki.",
        model="qwen2.5:3b",
    )
    await storage.mark_processing(partial_id, attempt=1)
    await storage.record_decision(
        message_id=partial_id,
        decision=RoutingDecisionRecord(
            recipient="kadry@example.com",
            subject="Zaświadczenie o zarobkach",
            reasoning="Wysłano przed restartem.",
            is_fallback=False,
        ),
    )

    # 3) Zgłoszenie już zakończone ('routed') — nie powinno być wznawiane
    done_id = str(uuid4())
    await storage.create_message(
        message_id=done_id,
        sender="gotowe@example.com",
        message="Stare zgłoszenie.",
        model="qwen2.5:3b",
    )
    await storage.mark_routed(done_id, attempts=1, agent_summary="OK")

    sent_emails: list[dict[str, str]] = []

    async def fake_sender(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
        sent_emails.append({"recipient": recipient, "subject": subject, "reply_to": reply_to})

    def recovery_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        first_prompt = str(messages[0])
        if len(messages) == 1:
            if "anna.kowalska@example.com" in first_prompt:
                # Model próbuje wywołać oba działy — kadry@ musi zostać pominięte jako duplikat!
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="send_department_email",
                            args={"recipients": ["kadry@example.com"]},
                        ),
                        ToolCallPart(
                            tool_name="send_department_email",
                            args={"recipients": ["help-desk@example.com"]},
                        ),
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="send_department_email",
                        args={"recipients": ["help-desk@example.com"]},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Obsłużono.")])

    app = create_app(
        cfg=cfg,
        storage=storage,
        email_sender=fake_sender,
        model=FunctionModel(recovery_llm),
    )

    with TestClient(app):
        pass

    # Wysłano dokładnie 2 nowe maile: 1 dla queued_id oraz 1 brakujący (help-desk@) dla partial_id
    assert len(sent_emails) == 2
    assert {(e["reply_to"], e["recipient"]) for e in sent_emails} == {
        ("jan.nowak@example.com", "help-desk@example.com"),
        ("anna.kowalska@example.com", "help-desk@example.com"),
    }

    queued_saved = await storage.get_message(queued_id)
    partial_saved = await storage.get_message(partial_id)
    assert queued_saved is not None and queued_saved["status"] == "routed"
    assert partial_saved is not None and partial_saved["status"] == "routed"
    assert [d["recipient"] for d in partial_saved["decisions"]] == [
        "kadry@example.com",
        "help-desk@example.com",
    ]
