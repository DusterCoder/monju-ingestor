"""Conservative image ingestion: retain original pixels and full-image evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from monju_ingestor.application import ocr
from monju_ingestor.domain.models import (
    ContentType,
    ContentUnit,
    ImageLocator,
    Provenance,
    Transformation,
)

MAX_PIXELS = 100_000_000


def _reject_multipage_tiff(path: Path) -> None:
    """Reject multi-IFD TIFFs until frame-wise provenance is supported."""
    with path.open("rb") as file:
        header = file.read(8)
        if len(header) != 8 or header[:2] not in (b"II", b"MM"):
            raise ValueError("Invalid TIFF header")
        endian = "<" if header[:2] == b"II" else ">"
        magic, offset = struct.unpack(endian + "HI", header[2:])
        if magic != 42 or offset < 8:
            raise ValueError("Unsupported or invalid TIFF header")
        size = path.stat().st_size
        if offset + 2 > size:
            raise ValueError("Invalid TIFF image directory")
        file.seek(offset)
        count_data = file.read(2)
        count = struct.unpack(endian + "H", count_data)[0]
        next_pos = offset + 2 + count * 12
        if next_pos + 4 > size:
            raise ValueError("Invalid TIFF image directory")
        file.seek(next_pos)
        if struct.unpack(endian + "I", file.read(4))[0]:
            raise ValueError("Multipage TIFF is not yet supported; original is not modified")


def inspect_image(path: Path, mime_type: str, cancel: threading.Event | None = None) -> tuple[int, int]:
    if mime_type == "image/tiff":
        _reject_multipage_tiff(path)
    data = ocr.run_process([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height", "-of", "json", str(path),
    ], timeout=30, cancel=cancel)
    streams = json.loads(data).get("streams", [])
    expected = {"image/png": "png", "image/jpeg": "mjpeg", "image/webp": "webp", "image/tiff": "tiff"}
    if len(streams) != 1 or streams[0].get("codec_name") != expected.get(mime_type):
        raise ValueError("Image decoder does not match the declared format")
    width, height = streams[0].get("width"), streams[0].get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0 or width * height > MAX_PIXELS:
        raise ValueError("Invalid image dimensions or image exceeds 100 million pixels")
    return width, height


def extract_image(
    path: Path, assets: Path, source_id: UUID, version: UUID, run: UUID,
    mime_type: str, *, options: Any, cache_dir: Path | None,
    cancel: threading.Event, progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    future = ocr.submit(
        _extract_image, path, assets, source_id, version, run, mime_type,
        options, cache_dir, cancel, progress, cancel=cancel,
    )
    return future.result()


def _extract_image(
    path: Path, assets: Path, source_id: UUID, version: UUID, run: UUID,
    mime_type: str, options: Any, cache_dir: Path | None, cancel: threading.Event,
    progress: Callable[[str], None] | None,
) -> dict[str, Any]:
    """Keep the original image as UNKNOWN, independently of OCR outcome."""
    width, height = inspect_image(path, mime_type, cancel)
    if cancel.is_set():
        raise ocr.Cancelled("Image extraction cancelled")
    # Decode once before accepting this as an extraction. No autorotation: bbox
    # coordinates refer to the untransformed original raster, not display EXIF.
    scale = f"scale=w='min(iw,{options.ocr_max_dimension})':h='min(ih,{options.ocr_max_dimension})':force_original_aspect_ratio=decrease"
    if options.ocr_grayscale:
        scale += ",format=gray"
    rendered = ocr.run_process([
        "ffmpeg", "-v", "error", "-xerror", "-noautorotate", "-i", str(path),
        "-frames:v", "1", "-vf", scale, "-f", "image2pipe", "-vcodec", "png", "-",
    ], timeout=options.ocr_timeout, cancel=cancel)
    render_width, render_height = ocr.image_dimensions(rendered)
    if len(rendered) > 128 * 1024 * 1024:
        raise ValueError("Decoded image exceeds 128 MB")
    assets.mkdir(parents=True, exist_ok=True)
    asset_id, region_id = uuid4(), uuid4()
    suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/tiff": ".tiff"}[mime_type]
    target = assets / (str(asset_id) + suffix)
    shutil.copyfile(path, target)
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    locator = ImageLocator()
    image_unit = ContentUnit(
        id=uuid4(), source_version_id=version, extraction_run_id=run,
        content_type=ContentType.IMAGE, asset_reference=str(asset_id), content_hash=digest,
        sequence_index=0, stream_id="image-original", locator=locator,
        provenance=Provenance(method="original image copy", provider="ingestor", transformation=Transformation.DIRECT_EXTRACTION),
        metadata={"filename": target.name, "media_type": mime_type, "width": width, "height": height, "region_id": str(region_id)},
    )
    units = [image_unit.model_dump(mode="json")]
    region = {
        "id": str(region_id), "source_id": str(source_id), "source_version_id": str(version),
        "extraction_run_id": str(run), "type": "UNKNOWN", "page_number": 1,
        "bounding_box": [0, 0, width, height], "coordinate_system": "ORIGINAL_IMAGE_PIXELS",
        "reading_order": 0, "classification_confidence": None,
        "extraction_method": "ORIGINAL_IMAGE", "asset_id": str(asset_id), "status": "PRESERVED",
        "transform_to_source": [1, 0, 0, 1, 0, 0],
    }
    visual_asset = {
        "id": str(asset_id), "source_id": str(source_id), "source_version_id": str(version),
        "extraction_run_id": str(run), "type": "UNKNOWN", "page_number": 1,
        "region_id": str(region_id), "bounding_box": region["bounding_box"],
        "coordinate_system": "ORIGINAL_IMAGE_PIXELS", "reading_order": 0,
        "content_hash": digest, "mime_type": mime_type, "storage_reference": str(asset_id),
        "width": width, "height": height, "extraction_method": "ORIGINAL_IMAGE",
        "classification_confidence": None, "auxiliary_text": None,
        "transform_to_source": region["transform_to_source"],
    }
    warnings = ["Layout is not classified: the complete original image is preserved as UNKNOWN."]
    if options.ocr_dpi is not None:
        warnings.append("PDF DPI settings do not apply to a standalone image; its original pixel dimensions are retained.")
    if options.ocr_mode == "selective":
        warnings.append("Selective OCR is unavailable for standalone images; the entire image was submitted for OCR.")
    diagnostic: dict[str, Any] = {"status": "DISABLED", "provider": "tesseract"}
    if options.ocr_mode != "off":
        def recognize() -> tuple[bytes, dict[str, Any]]:
            configured = os.environ.get("MONJU_TESSDATA_" + options.ocr_model_family.upper()) if options.ocr_model_family != "system" else None
            if options.ocr_model_family != "system" and (not configured or not Path(configured).is_dir()):
                raise ValueError(f"Tesseract model family {options.ocr_model_family} is not configured")
            dirs = ["--tessdata-dir", configured] if configured else []
            listing = ocr.run_process(["tesseract", *dirs, "--list-langs"], cancel=cancel).decode("utf-8", errors="replace").splitlines()
            if not listing:
                raise ValueError("Tesseract did not report language data")
            missing = set(options.ocr_languages.split("+")) - set(listing[1:])
            if missing:
                raise ValueError("Tesseract language data unavailable: " + ", ".join(sorted(missing)))
            signature = ocr.run_process(["tesseract", "--version"], cancel=cancel).decode("utf-8", errors="replace").strip()
            import re
            found = re.search(r'"([^"\n]+)"', listing[0])
            model_dir = Path(found.group(1)) if found else None
            model_hashes = {}
            for language in options.ocr_languages.split("+"):
                trained = model_dir / (language + ".traineddata") if model_dir else None
                if trained is None or not trained.is_file():
                    break
                with trained.open("rb") as stream:
                    model_hashes[language] = hashlib.file_digest(stream, "sha256").hexdigest()
            safe_cache = cache_dir if len(model_hashes) == len(options.ocr_languages.split("+")) else None
            settings = {"engine_signature": signature, "model_hashes": model_hashes, "languages": options.ocr_languages,
                        "psm": options.ocr_psm, "oem": options.ocr_oem, "threads": options.ocr_threads,
                        "preprocessing_version": "ffmpeg-noautorotate-png-v1", "output_version": "tesseract-utf8-text-v1"}
            env = os.environ.copy()
            env["OMP_THREAD_LIMIT"] = str(options.ocr_threads)
            def call() -> bytes:
                result = ocr.run_process(["tesseract", "stdin", "stdout", *dirs, "-l", options.ocr_languages,
                                          "--psm", str(options.ocr_psm), "--oem", str(options.ocr_oem)],
                                         data=rendered, timeout=options.ocr_timeout, cancel=cancel, env=env)
                if len(result) > 64 * 1024 * 1024:
                    raise ValueError("Image OCR text exceeds 64 MB")
                result.decode("utf-8", errors="strict")
                return result
            if safe_cache is not None and progress:
                progress(ocr.cache_key(rendered, settings))
            data, hit, key = ocr.recognize_cached(rendered, settings, safe_cache, options.ocr_cache_max_mb * 1024 * 1024, call, cancel=cancel)
            data.decode("utf-8", errors="strict")
            return data, {"status": "COMPLETED", "provider": "tesseract", "settings": settings,
                          "cache_hit": hit if safe_cache else None, "cache_key": key,
                          "render_width": render_width, "render_height": render_height}
        try:
            for attempt in range(options.ocr_retries + 1):
                try:
                    data, diagnostic = recognize()
                    diagnostic["attempts"] = attempt + 1
                    break
                except (ValueError, UnicodeError, OSError, subprocess.SubprocessError):
                    if attempt == options.ocr_retries:
                        raise
            raw = data.decode("utf-8")
            if raw:
                unit = ContentUnit(id=uuid4(), source_version_id=version, extraction_run_id=run,
                    content_type=ContentType.OCR_TEXT, raw_text=raw, content_hash=hashlib.sha256(data).hexdigest(),
                    sequence_index=1, stream_id="image-ocr", locator=locator,
                    provenance=Provenance(method="full-image optical character recognition", provider="tesseract",
                        transformation=Transformation.MACHINE_RECONSTRUCTION, parameters=diagnostic))
                units.append(unit.model_dump(mode="json"))
                visual_asset["auxiliary_text_unit_id"] = str(unit.id)
        except (ValueError, UnicodeError, OSError, subprocess.SubprocessError) as exc:
            diagnostic = {"status": "PARTIAL", "provider": "tesseract", "error": str(exc)}
            warnings.append("OCR failed; the original visual evidence remains available.")
    return {"kind": "image", "units": units, "regions": [region], "visual_assets": [visual_asset],
            "ocr": diagnostic, "warnings": warnings}
