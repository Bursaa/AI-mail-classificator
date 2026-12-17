from contextlib import asynccontextmanager
import logging
import secrets
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from pydantic_ai.models import Model

from app.config import Settings, settings
from app.logging_config import configure_logging
from app.mailer import EmailSender, send_email
from app.schemas import HealthResponse, MessageAcceptedResponse, MessageCreateRequest
from app.storage import MessageRepository, PostgresStorage
from app.worker import QueuedSubmission, QueueFullError, SubmissionQueueWorker

logger = logging.getLogger("app.api")

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="Klucz API autoryzujący dostęp do endpointu routingu wiadomości.",
)


def create_app(
    *,
    cfg: Settings = settings,
    storage: MessageRepository | None = None,
    email_sender: EmailSender = send_email,
    model: Model | None = None,
) -> FastAPI:
    configure_logging(cfg.log_level)

    # Pula połączeń rośnie wraz z liczbą równoległych workerów (każdy zapisuje stan zgłoszenia).
    repo: MessageRepository = storage or PostgresStorage(
        cfg.database_url, max_size=max(10, cfg.worker_concurrency * 2 + 2)
    )
    worker = SubmissionQueueWorker(
        storage=repo,
        email_sender=email_sender,
        model=model,
        cfg=cfg,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await repo.open()
        await worker.recover_unfinished()
        worker.start()
        app.state.storage = repo
        app.state.worker = worker
        app.state.settings = cfg
        logger.info(
            "Serwis AI Mail Router jest gotowy do przyjmowania zgłoszeń.",
            extra={
                "event": "app_started",
                "model": cfg.ollama_model,
                "worker_concurrency": cfg.worker_concurrency,
                "reasoning_enabled": cfg.agent_reasoning_enabled,
            },
        )
        try:
            yield
        finally:
            await worker.stop()
            await repo.close()
            logger.info("Zamknięto serwis AI Mail Router.", extra={"event": "app_stopped"})

    app = FastAPI(
        title="AI Mail Router PoC",
        description=(
            "Inteligentny mikroserwis kategoryzacji i routingu wiadomości e-mail "
            "wykorzystujący lokalny model LLM (Ollama) oraz AI Agenta (`pydantic-ai`) "
            "z obsługą function/tool calling."
        ),
        version="1.0.0",
        docs_url="/api/v1/docs",
        openapi_url="/api/v1/openapi.json",
        redoc_url="/api/v1/redoc",
        lifespan=lifespan,
    )
    app.state.storage = repo
    app.state.worker = worker
    app.state.settings = cfg

    async def verify_api_key(
        provided_key: str | None = Security(api_key_header),
    ) -> str:
        if not provided_key or not secrets.compare_digest(provided_key, cfg.api_key):
            logger.warning(
                "Odrzucono żądanie z powodu brakującego lub nieprawidłowego klucza API.",
                extra={"event": "auth_rejected"},
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Brakujący lub nieprawidłowy klucz API (nagłówek X-API-Key).",
            )
        return provided_key

    @app.post(
        "/api/v1/messages",
        response_model=MessageAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["Messages"],
        summary="Przyjmij wiadomość do asynchronicznej kategoryzacji i routingu",
        dependencies=[Depends(verify_api_key)],
    )
    async def submit_message(
        payload: MessageCreateRequest,
        request: Request,
    ) -> MessageAcceptedResponse:
        active_repo: MessageRepository = request.app.state.storage
        active_worker: SubmissionQueueWorker = request.app.state.worker
        active_cfg: Settings = request.app.state.settings

        message_id = str(uuid4())
        sender = str(payload.email)

        await active_repo.create_message(
            message_id=message_id,
            sender=sender,
            message=payload.message,
            model=active_cfg.ollama_model,
        )

        try:
            active_worker.enqueue(
                QueuedSubmission(
                    message_id=message_id,
                    sender_email=sender,
                    message=payload.message,
                )
            )
        except QueueFullError as exc:
            await active_repo.mark_failed(
                message_id,
                attempts=0,
                error=str(exc),
            )
            logger.error(
                "Odrzucono zgłoszenie z powodu przepełnienia kolejki.",
                extra={"event": "queue_full", "message_id": message_id, "sender": sender},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Kolejka przetwarzania jest chwilowo pełna. Spróbuj ponownie później.",
            ) from exc

        logger.info(
            "Przyjęto nowe zgłoszenie do kolejki asynchronicznej.",
            extra={
                "event": "message_queued",
                "message_id": message_id,
                "sender": sender,
                "queue_size": active_worker.queue_size,
            },
        )
        return MessageAcceptedResponse(id=message_id)

    @app.get(
        "/api/v1/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Sprawdź stan zdrowia serwisu",
    )
    async def healthcheck(request: Request) -> HealthResponse:
        active_repo: MessageRepository = request.app.state.storage
        active_worker: SubmissionQueueWorker = request.app.state.worker
        active_cfg: Settings = request.app.state.settings

        db_ok = await active_repo.ping()
        worker_ok = active_worker.is_running
        overall_ok = db_ok and worker_ok

        if not overall_ok:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Serwis nie jest w pełni gotowy.",
            )

        return HealthResponse(
            status="ok",
            database=db_ok,
            worker_running=worker_ok,
            queue_size=active_worker.queue_size,
            model=active_cfg.ollama_model,
        )

    return app


app = create_app()
