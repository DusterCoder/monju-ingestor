"""Strict UTF-8 text decoding without removing source content."""

import hashlib
import unicodedata
from uuid import UUID, uuid4

from monju_ingestor.domain.models import (
    ContentType,
    ContentUnit,
    Provenance,
    TextLocator,
    Transformation,
)


def extract_text(data: bytes, source_version_id: UUID, run_id: UUID) -> ContentUnit:
    """Produce one structural unit with offsets into the original decoded text.

    UTF-8 is decoded strictly; a leading byte-order mark remains part of raw text.
    Normalization is a separate derived value and must not be used for raw offsets.
    """
    raw = data.decode("utf-8", errors="strict")
    normalized = unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n"))
    return ContentUnit(
        id=uuid4(),
        source_version_id=source_version_id,
        extraction_run_id=run_id,
        content_type=ContentType.TEXT,
        raw_text=raw,
        normalized_text=normalized,
        content_hash=hashlib.sha256(data).hexdigest(),
        sequence_index=0,
        stream_id="text",
        locator=TextLocator(start=0, end=len(raw)),
        provenance=Provenance(
            method="utf-8 decoding",
            provider="python",
            transformation=Transformation.DIRECT_EXTRACTION,
            parameters={"encoding": "utf-8", "normalization": "NFC and LF in normalized_text only"},
        ),
        metadata={"encoding": "utf-8"},
    )
