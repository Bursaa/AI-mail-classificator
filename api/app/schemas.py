from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class MessageCreateRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "email": "jan.nowak@example.com",
                    "message": "Nie działa mi komputer służbowy, czarny ekran po włączeniu.",
                },
                {
                    "email": "anna.kowalska@example.com",
                    "message": "Chciałabym zgłosić urlop wypoczynkowy na jutro.",
                },
            ]
        }
    )

    email: EmailStr = Field(
        ...,
        description="Adres e-mail nadawcy zgłoszenia (ustawiany jako Reply-To w przekazywanym mailu).",
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="Niestandaryzowana treść zgłoszenia od użytkownika.",
    )

    @field_validator("message")
    @classmethod
    def validate_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Treść wiadomości nie może składać się wyłącznie z białych znaków.")
        return stripped


class MessageAcceptedResponse(BaseModel):
    id: str = Field(..., description="Unikalny identyfikator przyjętego zgłoszenia (UUID).")
    status: Literal["queued"] = Field(
        default="queued",
        description="Status przyjęcia wiadomości do kolejki asynchronicznej.",
    )
    detail: str = Field(
        default="Zgłoszenie zostało przyjęte do asynchronicznego przetworzenia.",
        description="Komunikat informacyjny.",
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    worker_running: bool
    queue_size: int
    model: str
