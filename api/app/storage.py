from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import UUID

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS messages (
    id              UUID PRIMARY KEY,
    sender          TEXT NOT NULL,
    message         TEXT NOT NULL,
    status          TEXT NOT NULL,
    model           TEXT NOT NULL,
    attempts        INTEGER NOT NULL DEFAULT 0,
    agent_summary   TEXT,
    error           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS routing_decisions (
    id              BIGSERIAL PRIMARY KEY,
    message_id      UUID NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    recipient       TEXT NOT NULL,
    subject         TEXT NOT NULL,
    reasoning       TEXT,
    is_fallback     BOOLEAN NOT NULL DEFAULT FALSE,
    sent_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_messages_status ON messages(status);
CREATE INDEX IF NOT EXISTS idx_routing_decisions_message_id ON routing_decisions(message_id);
"""


@dataclass(slots=True)
class RoutingDecisionRecord:
    recipient: str
    subject: str
    reasoning: str | None = None
    is_fallback: bool = False


@dataclass(slots=True)
class UnfinishedMessageRecord:
    message_id: str
    sender: str
    message: str
    prior_decisions: list[RoutingDecisionRecord] = field(default_factory=list)


class MessageRepository(Protocol):
    async def open(self) -> None: ...
    async def close(self) -> None: ...
    async def ping(self) -> bool: ...

    async def create_message(
        self,
        *,
        message_id: str,
        sender: str,
        message: str,
        model: str,
    ) -> None: ...

    async def mark_processing(self, message_id: str, *, attempt: int) -> None: ...

    async def record_decision(
        self,
        *,
        message_id: str,
        decision: RoutingDecisionRecord,
    ) -> None: ...

    async def mark_routed(
        self,
        message_id: str,
        *,
        attempts: int,
        agent_summary: str | None = None,
    ) -> None: ...

    async def mark_fallback(
        self,
        message_id: str,
        *,
        attempts: int,
        error: str,
    ) -> None: ...

    async def mark_failed(
        self,
        message_id: str,
        *,
        attempts: int,
        error: str,
    ) -> None: ...

    async def list_unfinished_messages(
        self,
        *,
        limit: int = 1000,
    ) -> list[UnfinishedMessageRecord]: ...

    async def get_message(self, message_id: str) -> dict[str, Any] | None: ...


class PostgresStorage:
    """Trwały magazyn zgłoszeń oraz decyzji routingu Agenta AI w PostgreSQL."""

    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 10) -> None:
        self._pool = AsyncConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            open=False,
            kwargs={"row_factory": dict_row},
        )

    async def open(self) -> None:
        await self._pool.open()
        async with self._pool.connection() as conn:
            await conn.execute(_SCHEMA_SQL)
            await conn.commit()

    async def close(self) -> None:
        await self._pool.close()

    async def ping(self) -> bool:
        try:
            async with self._pool.connection() as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception:
            return False

    async def create_message(
        self,
        *,
        message_id: str,
        sender: str,
        message: str,
        model: str,
    ) -> None:
        uid = UUID(message_id)
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO messages (id, sender, message, status, model)
                VALUES (%s, %s, %s, 'queued', %s)
                """,
                (uid, sender, message, model),
            )
            await conn.commit()

    async def mark_processing(self, message_id: str, *, attempt: int) -> None:
        uid = UUID(message_id)
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                UPDATE messages
                SET status = 'processing', attempts = %s, updated_at = NOW()
                WHERE id = %s
                """,
                (attempt, uid),
            )
            await conn.commit()

    async def record_decision(
        self,
        *,
        message_id: str,
        decision: RoutingDecisionRecord,
    ) -> None:
        uid = UUID(message_id)
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO routing_decisions (message_id, recipient, subject, reasoning, is_fallback)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    uid,
                    decision.recipient,
                    decision.subject,
                    decision.reasoning,
                    decision.is_fallback,
                ),
            )
            await conn.commit()

    async def mark_routed(
        self,
        message_id: str,
        *,
        attempts: int,
        agent_summary: str | None = None,
    ) -> None:
        uid = UUID(message_id)
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                UPDATE messages
                SET status = 'routed',
                    attempts = %s,
                    agent_summary = %s,
                    error = NULL,
                    updated_at = NOW()
                WHERE id = %s
                """,
                (attempts, agent_summary, uid),
            )
            await conn.commit()

    async def mark_fallback(
        self,
        message_id: str,
        *,
        attempts: int,
        error: str,
    ) -> None:
        uid = UUID(message_id)
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                UPDATE messages
                SET status = 'fallback',
                    attempts = %s,
                    error = %s,
                    updated_at = NOW()
                WHERE id = %s
                """,
                (attempts, error, uid),
            )
            await conn.commit()

    async def mark_failed(
        self,
        message_id: str,
        *,
        attempts: int,
        error: str,
    ) -> None:
        uid = UUID(message_id)
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                UPDATE messages
                SET status = 'failed',
                    attempts = %s,
                    error = %s,
                    updated_at = NOW()
                WHERE id = %s
                """,
                (attempts, error, uid),
            )
            await conn.commit()

    async def list_unfinished_messages(
        self,
        *,
        limit: int = 1000,
    ) -> list[UnfinishedMessageRecord]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, sender, message
                FROM messages
                WHERE status IN ('queued', 'processing')
                ORDER BY created_at ASC
                LIMIT %s
                """,
                (limit,),
            )
            rows = await cur.fetchall()
            if not rows:
                return []

            ids = [row["id"] for row in rows]
            dec_cur = await conn.execute(
                """
                SELECT message_id, recipient, subject, reasoning, is_fallback
                FROM routing_decisions
                WHERE message_id = ANY(%s)
                ORDER BY id ASC
                """,
                (ids,),
            )
            dec_rows = await dec_cur.fetchall()

        decisions_by_msg: dict[UUID, list[RoutingDecisionRecord]] = {}
        for d in dec_rows:
            decisions_by_msg.setdefault(d["message_id"], []).append(
                RoutingDecisionRecord(
                    recipient=d["recipient"],
                    subject=d["subject"],
                    reasoning=d["reasoning"],
                    is_fallback=d["is_fallback"],
                )
            )

        return [
            UnfinishedMessageRecord(
                message_id=str(row["id"]),
                sender=row["sender"],
                message=row["message"],
                prior_decisions=decisions_by_msg.get(row["id"], []),
            )
            for row in rows
        ]

    async def get_message(self, message_id: str) -> dict[str, Any] | None:
        uid = UUID(message_id)
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM messages WHERE id = %s", (uid,))
            msg = await cur.fetchone()
            if msg is None:
                return None
            dec_cur = await conn.execute(
                """
                SELECT recipient, subject, reasoning, is_fallback, sent_at
                FROM routing_decisions
                WHERE message_id = %s
                ORDER BY id ASC
                """,
                (uid,),
            )
            decisions = await dec_cur.fetchall()
            result = dict(msg)
            result["id"] = str(result["id"])
            result["decisions"] = [dict(d) for d in decisions]
            return result


@dataclass
class _MemEntry:
    data: dict[str, Any]
    decisions: list[dict[str, Any]] = field(default_factory=list)


class InMemoryStorage:
    """Lekka implementacja repozytorium w pamięci na potrzeby szybkich testów jednostkowych."""

    def __init__(self) -> None:
        self._items: dict[str, _MemEntry] = {}
        self.opened: bool = False

    async def open(self) -> None:
        self.opened = True

    async def close(self) -> None:
        self.opened = False

    async def ping(self) -> bool:
        return True

    async def create_message(
        self,
        *,
        message_id: str,
        sender: str,
        message: str,
        model: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._items[message_id] = _MemEntry(
            data={
                "id": message_id,
                "sender": sender,
                "message": message,
                "status": "queued",
                "model": model,
                "attempts": 0,
                "agent_summary": None,
                "error": None,
                "created_at": now,
                "updated_at": now,
            }
        )

    async def mark_processing(self, message_id: str, *, attempt: int) -> None:
        entry = self._items[message_id]
        entry.data["status"] = "processing"
        entry.data["attempts"] = attempt
        entry.data["updated_at"] = datetime.now(timezone.utc).isoformat()

    async def record_decision(
        self,
        *,
        message_id: str,
        decision: RoutingDecisionRecord,
    ) -> None:
        entry = self._items[message_id]
        entry.decisions.append(
            {
                "recipient": decision.recipient,
                "subject": decision.subject,
                "reasoning": decision.reasoning,
                "is_fallback": decision.is_fallback,
                "sent_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    async def mark_routed(
        self,
        message_id: str,
        *,
        attempts: int,
        agent_summary: str | None = None,
    ) -> None:
        entry = self._items[message_id]
        entry.data["status"] = "routed"
        entry.data["attempts"] = attempts
        entry.data["agent_summary"] = agent_summary
        entry.data["error"] = None
        entry.data["updated_at"] = datetime.now(timezone.utc).isoformat()

    async def mark_fallback(
        self,
        message_id: str,
        *,
        attempts: int,
        error: str,
    ) -> None:
        entry = self._items[message_id]
        entry.data["status"] = "fallback"
        entry.data["attempts"] = attempts
        entry.data["error"] = error
        entry.data["updated_at"] = datetime.now(timezone.utc).isoformat()

    async def mark_failed(
        self,
        message_id: str,
        *,
        attempts: int,
        error: str,
    ) -> None:
        entry = self._items[message_id]
        entry.data["status"] = "failed"
        entry.data["attempts"] = attempts
        entry.data["error"] = error
        entry.data["updated_at"] = datetime.now(timezone.utc).isoformat()

    async def list_unfinished_messages(
        self,
        *,
        limit: int = 1000,
    ) -> list[UnfinishedMessageRecord]:
        results: list[UnfinishedMessageRecord] = []
        for msg_id, entry in self._items.items():
            if entry.data["status"] in ("queued", "processing"):
                results.append(
                    UnfinishedMessageRecord(
                        message_id=msg_id,
                        sender=entry.data["sender"],
                        message=entry.data["message"],
                        prior_decisions=[
                            RoutingDecisionRecord(
                                recipient=d["recipient"],
                                subject=d["subject"],
                                reasoning=d["reasoning"],
                                is_fallback=d["is_fallback"],
                            )
                            for d in entry.decisions
                        ],
                    )
                )
                if len(results) >= limit:
                    break
        return results

    async def get_message(self, message_id: str) -> dict[str, Any] | None:
        entry = self._items.get(message_id)
        if entry is None:
            return None
        result = dict(entry.data)
        result["decisions"] = [dict(d) for d in entry.decisions]
        return result
