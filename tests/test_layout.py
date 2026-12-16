"""Layout geometry must describe the same rotated crop rendered by Poppler."""

import io
import subprocess
import threading
from pathlib import Path

import pytest
from test_pdf import make_pdf

from monju_ingestor.application.layout import extract_layout
from monju_ingestor.application.ocr import image_dimensions


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_native_boxes_match_rendered_crop(tmp_path: Path, rotation: int) -> None:
    pypdf = pytest.importorskip("pypdf")
    page = pypdf.PdfReader(io.BytesIO(make_pdf())).pages[0]
    page.cropbox.lower_left = (20, 10)
    page.cropbox.upper_right = (280, 210)
    page.rotate(rotation)
    writer = pypdf.PdfWriter()
    writer.add_page(page)
    path = tmp_path / "rotated.pdf"
    with path.open("wb") as stream:
        writer.write(stream)

    result = extract_layout(path, 1, threading.Event())["pages"][0]
    assert result["status"] == "DETECTED"
    assert (result["width"], result["height"]) == ((200, 260) if rotation in (90, 270) else (260, 200))
    png = subprocess.run(["pdftoppm", "-f", "1", "-l", "1", "-cropbox", "-scale-to", "600",
                          "-singlefile", "-png", str(path)], capture_output=True, check=True).stdout
    width, height = image_dimensions(png)
    pixels = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                            input=png, capture_output=True, check=True).stdout
    # Each detected text block must overlap visible dark pixels in the independently rendered page.
    for region in result["regions"]:
        x0, y0, x1, y1 = region["bounding_box"]
        left, right = max(0, int(x0 * width / result["width"])), min(width, int(x1 * width / result["width"]) + 1)
        top, bottom = max(0, int(y0 * height / result["height"])), min(height, int(y1 * height / result["height"]) + 1)
        assert any(pixels[y * width + x] < 100 for y in range(top, bottom) for x in range(left, right))


def test_missing_rotation_is_an_explicit_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from monju_ingestor.application import layout

    monkeypatch.setattr(layout.ocr, "run_process", lambda *args, **kwargs: b"")
    result = extract_layout(tmp_path / "missing.pdf", 2, threading.Event())
    assert [page["status"] for page in result["pages"]] == ["FAILED", "FAILED"]
