"""Request bodies. Lengths are limited so one request cannot be huge."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

MAX_TITLE = 500
MAX_DESCRIPTION = 20000


class PredictRequest(BaseModel):
    title: str = Field(default="", max_length=MAX_TITLE)
    description: str = Field(default="", max_length=MAX_DESCRIPTION)

    @model_validator(mode="after")
    def _needs_text(self) -> PredictRequest:
        if not self.title.strip() and not self.description.strip():
            raise ValueError("A ticket needs a title or a description")
        return self


class Snapshot(BaseModel):
    """What the model suggested when the user pressed Classify."""

    category: str | None = None
    priority: str | None = None
    group: str | None = None


class CreateTicketRequest(PredictRequest):
    category: str | None = None
    priority: str | None = None
    group: str | None = None
    predictions_snapshot: Snapshot = Field(default_factory=Snapshot)
    confidences: dict[str, float | None] = Field(default_factory=dict)
    model_versions: dict[str, str | None] = Field(default_factory=dict)
