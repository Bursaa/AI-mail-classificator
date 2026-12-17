import asyncio
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.agent import process_submission
from app.config import Settings
from app.ollama_pool import OllamaPool
from app.storage import InMemoryStorage
from app.worker import QueuedSubmission, SubmissionQueueWorker

SENDER = "jan.nowak@example.com"


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "api_key": "test-key",
        "ollama_model": "qwen2.5:3b",
        "ollama_timeout_s": 10.0,
        "agent_max_retries": 0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _routing_llm(calls: list[int] | None = None):
    def llm_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if calls is not None:
            calls.append(len(messages))
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="send_department_email", args={"recipients": ["it@example.com"]})]
            )
        return ModelResponse(parts=[TextPart(content="Przekazano do IT.")])

    return llm_fn


# --- Konfiguracja -----------------------------------------------------------------------


def test_worker_concurrency_defaults_to_one_and_rejects_zero() -> None:
    assert _settings().worker_concurrency == 1
    assert _settings().agent_reasoning_enabled is True
    with pytest.raises(ValidationError):
        _settings(worker_concurrency=0)


# --- Pula instancji Ollamy --------------------------------------------------------------


def _pool_with(endpoints: list[str]) -> OllamaPool:
    async def resolver() -> list[str]:
        return list(endpoints)

    return OllamaPool("http://ollama:11434", resolver=resolver)


async def test_pool_leases_distinct_instances_and_waits_when_all_busy() -> None:
    pool = _pool_with(["http://10.0.0.1:11434", "http://10.0.0.2:11434"])

    first_cm = pool.lease()
    second_cm = pool.lease()
    first = await first_cm.__aenter__()
    second = await second_cm.__aenter__()
    assert {first, second} == {"http://10.0.0.1:11434", "http://10.0.0.2:11434"}

    acquired = asyncio.Event()

    async def third_request() -> str:
        async with pool.lease() as url:
            acquired.set()
            return url

    task = asyncio.create_task(third_request())
    await asyncio.sleep(0.05)
    assert not acquired.is_set()  # obie instancje zajęte, żądanie czeka

    await first_cm.__aexit__(None, None, None)
    assert await asyncio.wait_for(task, timeout=2) == first  # zwolniona instancja trafia do oczekującego
    await second_cm.__aexit__(None, None, None)


async def test_pool_balances_sequential_requests_across_instances() -> None:
    pool = _pool_with(["http://10.0.0.1:11434", "http://10.0.0.2:11434"])
    used: list[str] = []
    for _ in range(4):
        async with pool.lease() as url:
            used.append(url)
    assert used[0] != used[1]
    assert used.count("http://10.0.0.1:11434") == 2
    assert used.count("http://10.0.0.2:11434") == 2


async def test_pool_falls_back_to_configured_url_when_resolution_fails() -> None:
    async def failing_resolver() -> list[str]:
        raise OSError("DNS niedostępny")

    pool = OllamaPool("http://ollama:11434", resolver=failing_resolver)
    async with pool.lease() as url:
        assert url == "http://ollama:11434"


# --- Równoległość workerów ---------------------------------------------------------------


async def _run_worker(concurrency: int, items: int) -> int:
    storage = InMemoryStorage()
    in_flight = 0
    max_in_flight = 0

    async def slow_sender(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.1)
        in_flight -= 1

    worker = SubmissionQueueWorker(
        storage=storage,
        email_sender=slow_sender,
        model=FunctionModel(_routing_llm()),
        cfg=_settings(worker_concurrency=concurrency),
    )
    for _ in range(items):
        message_id = str(uuid4())
        await storage.create_message(
            message_id=message_id, sender=SENDER, message="VPN nie działa.", model="qwen2.5:3b"
        )
        worker.enqueue(QueuedSubmission(message_id=message_id, sender_email=SENDER, message="VPN nie działa."))

    worker.start()
    assert worker.is_running
    await asyncio.wait_for(worker.drain(), timeout=10)
    await worker.stop()
    assert not worker.is_running
    return max_in_flight


async def test_worker_processes_submissions_in_parallel_up_to_concurrency() -> None:
    assert await _run_worker(concurrency=3, items=6) == 3


async def test_single_worker_processes_sequentially() -> None:
    assert await _run_worker(concurrency=1, items=3) == 1


# --- Wyłączanie uzasadnienia decyzji ------------------------------------------------------


async def _route(*, reasoning_enabled: bool) -> tuple[list[int], InMemoryStorage, str, list[str]]:
    storage = InMemoryStorage()
    message_id = str(uuid4())
    await storage.create_message(
        message_id=message_id, sender=SENDER, message="VPN nie działa.", model="qwen2.5:3b"
    )
    sent: list[str] = []

    async def sender(*, recipient: str, subject: str, body: str, reply_to: str) -> None:
        sent.append(recipient)

    calls: list[int] = []
    await process_submission(
        message_id=message_id,
        sender_email=SENDER,
        message="VPN nie działa.",
        storage=storage,
        email_sender=sender,
        model=FunctionModel(_routing_llm(calls)),
        cfg=_settings(agent_reasoning_enabled=reasoning_enabled),
    )
    return calls, storage, message_id, sent


async def test_reasoning_enabled_makes_second_llm_request_and_stores_summary() -> None:
    calls, storage, message_id, sent = await _route(reasoning_enabled=True)
    assert len(calls) == 2
    assert sent == ["it@example.com"]
    saved = await storage.get_message(message_id)
    assert saved is not None
    assert saved["status"] == "routed"
    assert saved["agent_summary"] == "Przekazano do IT."


async def test_reasoning_disabled_skips_second_llm_request() -> None:
    calls, storage, message_id, sent = await _route(reasoning_enabled=False)
    assert len(calls) == 1  # tylko wywołanie narzędzia, bez żądania o uzasadnienie
    assert sent == ["it@example.com"]
    saved = await storage.get_message(message_id)
    assert saved is not None
    assert saved["status"] == "routed"
    assert saved["agent_summary"] is None
