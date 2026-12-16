from uuid import uuid4

import pytest

from monju_ingestor.application.text import extract_text


def test_text_preserves_original_and_tracks_offsets() -> None:
    text = "# Heading\r\nCafe\N{COMBINING ACUTE ACCENT}\rnext\nnext!"
    unit = extract_text(text.encode(), uuid4(), uuid4())
    assert unit.raw_text == text
    assert unit.normalized_text == "# Heading\nCafé\nnext\nnext!"
    assert unit.locator.model_dump() == {"kind": "text", "start": 0, "end": len(text)}


def test_non_utf8_is_rejected_without_lossy_decoding() -> None:
    with pytest.raises(UnicodeDecodeError):
        extract_text(b"\xff", uuid4(), uuid4())


def test_bom_is_not_removed_from_raw_text() -> None:
    unit = extract_text(b"\xef\xbb\xbftext", uuid4(), uuid4())
    assert unit.raw_text == "\ufefftext"
