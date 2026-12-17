from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_key: str = "dev-api-key-change-me"

    ollama_url: str = "http://ollama:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout_s: float = 180.0

    smtp_host: str = "mailhog"
    smtp_port: int = 1025
    mail_from: str = "ai-router@example.com"

    database_url: str = "postgresql://router:router-secret@postgres:5432/mail_router"

    agent_max_retries: int = 2
    # Czy po wywołaniu narzędzia pytać model o końcowe uzasadnienie (drugie żądanie do LLM).
    # Na produkcji można wyłączyć (AGENT_REASONING_ENABLED=false), aby zaoszczędzić jedno wywołanie LLM.
    agent_reasoning_enabled: bool = True
    # Liczba workerów przetwarzających zgłoszenia równolegle (każdy zajmuje jedną instancję Ollamy).
    worker_concurrency: int = Field(default=1, ge=1)
    queue_max_size: int = 1000
    log_level: str = "INFO"

    @property
    def ollama_openai_base_url(self) -> str:
        base = self.ollama_url.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        return base


settings = Settings()
