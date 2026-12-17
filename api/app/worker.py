import asyncio
import logging
from dataclasses import dataclass

from pydantic_ai.models import Model

from app.agent import process_submission
from app.config import Settings, settings
from app.mailer import EmailSender, send_email
from app.ollama_pool import OllamaPool
from app.storage import MessageRepository, RoutingDecisionRecord

logger = logging.getLogger("app.worker")


class QueueFullError(RuntimeError):
    """Wyjątek rzucany, gdy kolejka w pamięci osiągnęła maksymalną pojemność."""


@dataclass(slots=True, frozen=True)
class QueuedSubmission:
    message_id: str
    sender_email: str
    message: str
    prior_decisions: tuple[RoutingDecisionRecord, ...] = ()


class SubmissionQueueWorker:
    """Asynchroniczny worker przetwarzający zgłoszenia z kolejki asyncio w tle."""

    def __init__(
        self,
        *,
        storage: MessageRepository,
        email_sender: EmailSender = send_email,
        model: Model | None = None,
        cfg: Settings = settings,
    ) -> None:
        self._storage = storage
        self._email_sender = email_sender
        self._model = model
        self._cfg = cfg
        self._queue: asyncio.Queue[QueuedSubmission] = asyncio.Queue(
            maxsize=cfg.queue_max_size
        )
        self._tasks: list[asyncio.Task[None]] = []
        # Pula instancji Ollamy (repliki kontenera); przy wstrzykniętym modelu (testy) nieużywana.
        self._pool: OllamaPool | None = OllamaPool(cfg.ollama_url) if model is None else None

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    @property
    def is_running(self) -> bool:
        return bool(self._tasks) and all(not task.done() for task in self._tasks)

    async def recover_unfinished(self) -> int:
        """Wznawia przy starcie zgłoszenia pozostawione w statusie 'queued' lub 'processing'."""
        unfinished = await self._storage.list_unfinished_messages(
            limit=self._cfg.queue_max_size
        )
        recovered = 0
        for rec in unfinished:
            try:
                self.enqueue(
                    QueuedSubmission(
                        message_id=rec.message_id,
                        sender_email=rec.sender,
                        message=rec.message,
                        prior_decisions=tuple(rec.prior_decisions),
                    )
                )
                recovered += 1
            except QueueFullError:
                logger.warning(
                    "Kolejka zapełniona podczas wznawiania niedokończonych zgłoszeń ze startu.",
                    extra={"event": "recovery_queue_full", "recovered": recovered},
                )
                break

        if recovered:
            logger.info(
                "Wznowiono niedokończone zgłoszenia z bazy danych po starcie aplikacji.",
                extra={"event": "unfinished_messages_recovered", "count": recovered},
            )
        return recovered

    def start(self) -> None:
        if self.is_running:
            return
        self._tasks = []
        concurrency = max(1, self._cfg.worker_concurrency)
        self._tasks = [
            asyncio.create_task(self._run_loop(), name=f"submission-queue-worker-{index}")
            for index in range(1, concurrency + 1)
        ]
        logger.info(
            "Uruchomiono asynchroniczne workery kolejki zgłoszeń.",
            extra={
                "event": "worker_started",
                "worker_concurrency": concurrency,
                "queue_max_size": self._cfg.queue_max_size,
            },
        )

    async def stop(self, *, drain_timeout_s: float = 5.0) -> None:
        if not self._tasks:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=drain_timeout_s)
        except TimeoutError:
            logger.warning(
                "Upłynął limit czasu opróżniania kolejki przy zamykaniu workera.",
                extra={"event": "worker_drain_timeout", "remaining": self._queue.qsize()},
            )
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        logger.info("Zatrzymano workery kolejki zgłoszeń.", extra={"event": "worker_stopped"})

    def enqueue(self, item: QueuedSubmission) -> None:
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            raise QueueFullError("Kolejka zgłoszeń jest chwilowo pełna.") from exc

    async def drain(self) -> None:
        """Czeka na przetworzenie wszystkich zakolejkowanych elementów (przydatne w testach i przy shutdownie)."""
        await self._queue.join()

    async def _run_loop(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                await process_submission(
                    message_id=item.message_id,
                    sender_email=item.sender_email,
                    message=item.message,
                    storage=self._storage,
                    email_sender=self._email_sender,
                    model=self._model,
                    cfg=self._cfg,
                    prior_decisions=list(item.prior_decisions) if item.prior_decisions else None,
                    ollama_pool=self._pool,
                )
            except Exception:
                logger.exception(
                    "Nieoczekiwany błąd w pętli workera podczas obsługi zgłoszenia.",
                    extra={"event": "worker_unhandled_error", "message_id": item.message_id},
                )
            finally:
                self._queue.task_done()
