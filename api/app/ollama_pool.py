"""Pula instancji Ollamy: rozdziela równoległe żądania LLM pomiędzy repliki kontenera `ollama`.

Docker Compose (`OLLAMA_INSTANCES=N`) uruchamia N replik usługi `ollama`, a wewnętrzny DNS
zwraca adresy IP wszystkich replik pod jedną nazwą hosta. Pula odkrywa te adresy i przydziela
każdemu wywołaniu modelu jedną wolną instancję (maksymalnie jedno żądanie na instancję),
dzięki czemu równoległe workery nie spowalniają się wzajemnie na tej samej instancji CPU.
"""

import asyncio
import ipaddress
import logging
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

logger = logging.getLogger("app.ollama_pool")

Resolver = Callable[[], Awaitable[list[str]]]


class OllamaPool:
    def __init__(
        self,
        base_url: str,
        *,
        refresh_s: float = 5.0,
        resolver: Resolver | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        parts = urlsplit(self._base_url)
        self._scheme = parts.scheme or "http"
        self._host = parts.hostname or "localhost"
        self._port = parts.port or 11434
        self._refresh_s = refresh_s
        self._resolver = resolver
        self._endpoints: list[str] = []
        self._resolved_at = float("-inf")
        self._in_flight: dict[str, int] = {}
        self._last_used: dict[str, int] = {}
        self._tick = 0
        self._cond = asyncio.Condition()

    @property
    def endpoints(self) -> list[str]:
        return list(self._endpoints)

    async def _resolve(self) -> list[str]:
        now = time.monotonic()
        if self._endpoints and now - self._resolved_at < self._refresh_s:
            return self._endpoints

        endpoints: list[str]
        try:
            if self._resolver is not None:
                endpoints = await self._resolver()
            else:
                endpoints = await self._resolve_dns()
        except OSError:
            endpoints = []

        if not endpoints:
            # Brak wyniku DNS (np. adres z hosta): używamy skonfigurowanego URL bez zmian.
            endpoints = self._endpoints or [self._base_url]

        if endpoints != self._endpoints:
            logger.info(
                "Zaktualizowano listę instancji Ollamy.",
                extra={"event": "ollama_instances_updated", "instances": endpoints},
            )
        self._endpoints = endpoints
        self._resolved_at = now
        return endpoints

    async def _resolve_dns(self) -> list[str]:
        try:
            ipaddress.ip_address(self._host)
            return [self._base_url]
        except ValueError:
            pass
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(
            self._host, self._port, family=socket.AF_INET, type=socket.SOCK_STREAM
        )
        ips = sorted({str(info[4][0]) for info in infos})
        return [f"{self._scheme}://{ip}:{self._port}" for ip in ips]

    @asynccontextmanager
    async def lease(self) -> AsyncIterator[str]:
        """Rezerwuje wolną instancję Ollamy na czas jednego wywołania modelu (czeka, gdy wszystkie zajęte)."""
        async with self._cond:
            while True:
                endpoints = await self._resolve()
                free = [e for e in endpoints if self._in_flight.get(e, 0) < 1]
                if free:
                    # Najdawniej używana wolna instancja: równomierne rozłożenie obciążenia.
                    chosen = min(free, key=lambda e: self._last_used.get(e, -1))
                    self._tick += 1
                    self._last_used[chosen] = self._tick
                    self._in_flight[chosen] = self._in_flight.get(chosen, 0) + 1
                    break
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=self._refresh_s)
                except asyncio.TimeoutError:
                    pass  # ponowne odpytanie DNS (repliki mogły się zmienić)
        try:
            yield chosen
        finally:
            async with self._cond:
                self._in_flight[chosen] = max(0, self._in_flight.get(chosen, 1) - 1)
                self._cond.notify_all()
