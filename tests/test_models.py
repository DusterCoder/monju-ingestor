from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from monju_ingestor.domain.models import (
    BoundingBox,
    Provenance,
    SourceLocator,
    Transformation,
)


def test_text_offsets_are_half_open_and_ordered() -> None:
    adapter = TypeAdapter(SourceLocator)
    locator = adapter.validate_python({"kind": "text", "start": 0, "end": 3})
    assert locator.model_dump() == {"kind": "text", "start": 0, "end": 3}
    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "text", "start": 3, "end": 2})


def test_time_range_and_bounding_box_are_validated() -> None:
    adapter = TypeAdapter(SourceLocator)
    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "video", "start_seconds": 4, "end_seconds": 3})
    with pytest.raises(ValidationError):
        BoundingBox(x0=3, y0=0, x1=2, y1=1)


def test_provenance_preserves_distinct_evidence_references() -> None:
    references = (uuid4(), uuid4())
    provenance = Provenance(method="ocr", provider="tesseract", parent_evidence=references,
                            transformation=Transformation.MACHINE_RECONSTRUCTION)
    assert provenance.parent_evidence == references
    assert provenance.transformation == "MACHINE_RECONSTRUCTION"
