"""Initial immutable evidence contracts; locators refer to original material."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImmutableModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Transformation(StrEnum):
    DIRECT_EXTRACTION = "DIRECT_EXTRACTION"
    DETERMINISTIC_TRANSFORMATION = "DETERMINISTIC_TRANSFORMATION"
    MACHINE_RECONSTRUCTION = "MACHINE_RECONSTRUCTION"
    MODEL_INTERPRETATION = "MODEL_INTERPRETATION"
    HUMAN_CORRECTION = "HUMAN_CORRECTION"


class ContentType(StrEnum):
    TEXT = "TEXT"
    HEADING = "HEADING"
    PARAGRAPH = "PARAGRAPH"
    TABLE = "TABLE"
    FORMULA = "FORMULA"
    EXERCISE = "EXERCISE"
    OCR_TEXT = "OCR_TEXT"
    AUDIO_TRANSCRIPT = "AUDIO_TRANSCRIPT"
    VIDEO_SUBTITLE = "VIDEO_SUBTITLE"
    VISUAL_DESCRIPTION = "VISUAL_DESCRIPTION"
    IMAGE = "IMAGE"
    VIDEO_FRAME = "VIDEO_FRAME"


class TextLocator(ImmutableModel):
    kind: Literal["text"] = "text"
    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def valid_range(self) -> Self:
        if self.end < self.start:
            raise ValueError("end must not precede start")
        return self


class BoundingBox(ImmutableModel):
    x0: float = Field(ge=0)
    y0: float = Field(ge=0)
    x1: float = Field(ge=0)
    y1: float = Field(ge=0)

    @model_validator(mode="after")
    def valid_box(self) -> Self:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("bounding box endpoints are reversed")
        return self


class PageLocator(ImmutableModel):
    kind: Literal["page"] = "page"
    page: int = Field(ge=1)
    bbox: BoundingBox | None = None


class ImageLocator(ImmutableModel):
    kind: Literal["image"] = "image"
    bbox: BoundingBox | None = None


class TimeLocator(ImmutableModel):
    kind: Literal["audio", "video"]
    start_seconds: float = Field(ge=0, allow_inf_nan=False)
    end_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    track_id: str | None = None
    frame_id: str | None = None

    @model_validator(mode="after")
    def valid_range(self) -> Self:
        if self.end_seconds is not None and self.end_seconds < self.start_seconds:
            raise ValueError("end must not precede start")
        return self


SourceLocator = Annotated[TextLocator | PageLocator | ImageLocator | TimeLocator, Field(discriminator="kind")]


class Provenance(ImmutableModel):
    method: str
    provider: str
    provider_version: str | None = None
    model_name: str | None = None
    model_revision: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    prompt_version: str | None = None
    parent_evidence: tuple[UUID, ...] = ()
    transformation: Transformation
    native_scores: dict[str, Any] = Field(default_factory=dict)


class Source(ImmutableModel):
    id: UUID
    title: str
    source_type: str
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceVersion(ImmutableModel):
    id: UUID
    source_id: UUID
    version: int = Field(ge=1)
    original_filename: str
    media_type: str
    size_bytes: int = Field(ge=0)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    storage_reference: str
    created_at: datetime


class ContentUnit(ImmutableModel):
    id: UUID
    source_version_id: UUID
    extraction_run_id: UUID
    content_type: ContentType
    raw_text: str | None = None
    normalized_text: str | None = None
    asset_reference: str | None = None
    content_hash: str | None = None
    sequence_index: int = Field(ge=0)
    stream_id: str
    locator: SourceLocator
    provenance: Provenance
    parent_unit_ids: tuple[UUID, ...] = ()
    review_status: str = "unreviewed"
    metadata: dict[str, Any] = Field(default_factory=dict)


class HumanRevision(ImmutableModel):
    id: UUID
    content_unit_id: UUID
    revised_text: str
    created_at: datetime
    reason: str | None = None


class RunStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INTERRUPTED = "INTERRUPTED"


class ExtractionRun(ImmutableModel):
    id: UUID
    source_version_id: UUID
    profile_snapshot: dict[str, Any]
    status: RunStatus
    started_at: datetime | None = None
    completed_at: datetime | None = None
    providers: tuple[str, ...] = ()
    metrics: dict[str, Any] = Field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
