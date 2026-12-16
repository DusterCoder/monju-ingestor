import hashlib
import struct
import subprocess
import threading
import zlib
from pathlib import Path
from uuid import uuid4

import pytest

from monju_ingestor.application.image import extract_image
from monju_ingestor.main import Options, validate


def blank_png() -> bytes:
    def chunk(name: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    width, height = 80, 60
    pixels = b"".join(b"\0" + b"\xff" * width * 3 for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def test_original_image_and_unknown_region_survive_empty_ocr(tmp_path: Path) -> None:
    original = tmp_path / "source.png"
    content = blank_png()
    original.write_bytes(content)
    assert validate(original, original.name) == ("image", "image/png")
    source, version, run = uuid4(), uuid4(), uuid4()
    result = extract_image(original, tmp_path / "assets", source, version, run, "image/png",
                           options=Options(ocr_languages="eng"), cache_dir=tmp_path / "cache", cancel=threading.Event())
    assert result["ocr"]["status"] == "COMPLETED"
    assert [unit["content_type"] for unit in result["units"]] == ["IMAGE"]
    asset, region = result["visual_assets"][0], result["regions"][0]
    assert asset["id"] == result["units"][0]["asset_reference"] == region["asset_id"]
    assert asset["region_id"] == region["id"]
    assert asset["content_hash"] == hashlib.sha256(content).hexdigest()
    assert (tmp_path / "assets" / (asset["id"] + ".png")).read_bytes() == content
    assert region["type"] == "UNKNOWN" and region["bounding_box"] == [0, 0, 80, 60]
    assert region["transform_to_source"] == [1, 0, 0, 1, 0, 0]
    assert original.read_bytes() == content


@pytest.mark.parametrize("extension,codec,media", [("jpg", "mjpeg", "image/jpeg"), ("webp", "libwebp", "image/webp"), ("tiff", "tiff", "image/tiff")])
def test_supported_image_formats_preserve_original(tmp_path: Path, extension: str, codec: str, media: str) -> None:
    png = tmp_path / "original.png"
    png.write_bytes(blank_png())
    image = tmp_path / f"input.{extension}"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(png), "-frames:v", "1", "-c:v", codec, str(image)], check=True)
    assert validate(image, image.name) == ("image", media)
    result = extract_image(image, tmp_path / "assets", uuid4(), uuid4(), uuid4(), media,
                           options=Options(ocr_mode="off"), cache_dir=None, cancel=threading.Event())
    asset = result["visual_assets"][0]
    unit = result["units"][0]
    assert asset["content_hash"] == hashlib.sha256(image.read_bytes()).hexdigest()
    assert (tmp_path / "assets" / unit["metadata"]["filename"]).read_bytes() == image.read_bytes()
    assert result["ocr"]["status"] == "DISABLED"


def test_ocr_error_is_partial_and_retains_visual_evidence(tmp_path: Path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(blank_png())
    result = extract_image(image, tmp_path / "assets", uuid4(), uuid4(), uuid4(), "image/png",
                           options=Options(ocr_languages="xyz"), cache_dir=None, cancel=threading.Event())
    assert result["ocr"]["status"] == "PARTIAL"
    assert result["visual_assets"][0]["type"] == "UNKNOWN"
    assert (tmp_path / "assets" / result["units"][0]["metadata"]["filename"]).exists()


def test_multipage_tiff_is_explicitly_rejected(tmp_path: Path) -> None:
    # One empty IFD whose next-IFD pointer is nonzero.
    source = tmp_path / "multipage.tiff"
    source.write_bytes(b"II\x2a\x00\x08\x00\x00\x00\x00\x00\x0e\x00\x00\x00")
    with pytest.raises(ValueError, match="Multipage TIFF"):
        validate(source, source.name)


def test_truncated_image_fails_validation(tmp_path: Path) -> None:
    source = tmp_path / "broken.png"
    source.write_bytes(blank_png()[:40])
    with pytest.raises((ValueError, subprocess.SubprocessError)):
        validate(source, source.name)


def test_identical_images_keep_distinct_occurrences(tmp_path: Path) -> None:
    image = tmp_path / "same.png"
    image.write_bytes(blank_png())
    first = extract_image(image, tmp_path / "one", uuid4(), uuid4(), uuid4(), "image/png",
                          options=Options(ocr_mode="off"), cache_dir=None, cancel=threading.Event())
    second = extract_image(image, tmp_path / "two", uuid4(), uuid4(), uuid4(), "image/png",
                           options=Options(ocr_mode="off"), cache_dir=None, cancel=threading.Event())
    a, b = first["visual_assets"][0], second["visual_assets"][0]
    assert a["content_hash"] == b["content_hash"]
    assert a["id"] != b["id"] and a["region_id"] != b["region_id"]
    assert a["source_id"] != b["source_id"]


def test_process_image_persists_result_and_purges_cached_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import json

    from monju_ingestor import main
    from monju_ingestor.application import ocr

    monkeypatch.setenv("MONJU_INGESTOR_DATA", str(tmp_path))
    main.initialize()
    source_id, version_id, run_id = map(str, (uuid4(), uuid4(), uuid4()))
    original = main.original_path(source_id)
    original.write_bytes(blank_png())
    options = Options(ocr_languages="eng")
    with main.connect() as db:
        db.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)",
                   (source_id, version_id, "image.png", "image", "image/png", original.stat().st_size,
                    hashlib.sha256(original.read_bytes()).hexdigest(), main.now()))
        db.execute("INSERT INTO runs (id,source_id,status,created_at,config) VALUES (?,?,?,?,?)",
                   (run_id, source_id, "QUEUED", main.now(), options.model_dump_json()))
    asyncio.run(main.process(run_id, main.source_row(source_id), options, threading.Event()))
    result = main.run_detail(run_id)
    assert result["status"] == "COMPLETED"
    assert result["result"]["visual_assets"][0]["content_hash"] == hashlib.sha256(blank_png()).hexdigest()
    asset_id = result["result"]["visual_assets"][0]["id"]
    asset_path = tmp_path / "assets" / run_id / (asset_id + ".png")
    assert main.asset_integrity(run_id, asset_id)["status"] == "VERIFIED"
    asset_path.write_bytes(b"corrupt")
    assert main.asset_integrity(run_id, asset_id)["status"] == "MISMATCH"
    asset_path.unlink()
    assert main.asset_integrity(run_id, asset_id)["status"] == "MISSING"
    with main.connect() as db:
        row = db.execute("SELECT details FROM ocr_page_progress WHERE run_id=?", (run_id,)).fetchone()
    assert row is not None and json.loads(row["details"])["cache_key"]
    assert ocr.cache_status(tmp_path / "ocr-cache")["entries"] == 1
    assert main.delete_source(source_id)["status"] == "deleted"
    assert ocr.cache_status(tmp_path / "ocr-cache")["entries"] == 0


def test_image_ocr_text_and_cache_keep_fresh_provenance(tmp_path: Path) -> None:
    from test_pdf import make_pdf

    pdf = tmp_path / "fixture.pdf"
    png = tmp_path / "text.png"
    pdf.write_bytes(make_pdf())
    with png.open("wb") as output:
        subprocess.run(["pdftoppm", "-r", "144", "-png", "-singlefile", str(pdf)], check=True, stdout=output)
    opts = Options(ocr_languages="eng")
    first = extract_image(png, tmp_path / "a", uuid4(), uuid4(), uuid4(), "image/png",
                          options=opts, cache_dir=tmp_path / "cache", cancel=threading.Event())
    source, version, run = uuid4(), uuid4(), uuid4()
    second = extract_image(png, tmp_path / "b", source, version, run, "image/png",
                           options=opts, cache_dir=tmp_path / "cache", cancel=threading.Event())
    texts = [unit for unit in second["units"] if unit["content_type"] == "OCR_TEXT"]
    assert len(texts) == 1 and "definition" in texts[0]["raw_text"].lower()
    assert first["ocr"]["cache_hit"] is False and second["ocr"]["cache_hit"] is True
    assert texts[0]["source_version_id"] == str(version) and texts[0]["extraction_run_id"] == str(run)
    assert texts[0]["provenance"]["transformation"] == "MACHINE_RECONSTRUCTION"
    assert second["visual_assets"][0]["source_id"] == str(source)
    assert first["visual_assets"][0]["id"] != second["visual_assets"][0]["id"]
