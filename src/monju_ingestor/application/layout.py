"""Conservative PDF layout evidence from Poppler's native text blocks."""

import math
import re
import subprocess
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from uuid import uuid4

from monju_ingestor.application import ocr

MAX_PAGE_REGIONS = 5000
MAX_LAYOUT_REGIONS = 50000


def native_page(path: Path, page: int, rotation: int, cancel: threading.Event) -> dict[str, Any]:
    raw = ocr.run_process(
        ["pdftotext", "-bbox-layout", "-cropbox", "-f", str(page), "-l", str(page), str(path), "-"],
        cancel=cancel,
    )
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("PDF layout output exceeds the per-page limit")
    root = ET.fromstring(raw)
    pages = root.findall(".//{*}page")
    if len(pages) != 1:
        raise ValueError("Poppler returned an invalid layout page")
    element = pages[0]
    width, height = float(element.attrib["width"]), float(element.attrib["height"])
    # Poppler reports the unrotated crop dimensions, but its block coordinates
    # and pdftoppm's raster are expressed in the rotated page orientation.
    if rotation in (90, 270):
        width, height = height, width
    if not all(math.isfinite(v) and v > 0 for v in (width, height)):
        raise ValueError("Invalid PDF page dimensions")
    regions: list[dict[str, Any]] = []
    for block in element.findall(".//{*}block"):
        if len(regions) >= MAX_PAGE_REGIONS:
            raise ValueError("Too many PDF layout blocks on page")
        box = [float(block.attrib[key]) for key in ("xMin", "yMin", "xMax", "yMax")]
        if not all(math.isfinite(value) for value in box):
            raise ValueError("Invalid PDF layout coordinates")
        if not (box[0] < box[2] and box[1] < box[3]):
            raise ValueError("Invalid PDF layout box")
        text_preview = "\n".join(
            " ".join("".join(word.itertext()) for word in line.findall("{*}word"))
            for line in block.findall("{*}line")
        )
        regions.append({"id": str(uuid4()), "type": "TEXT", "bounding_box": box,
                        "order": len(regions), "method": "poppler-native-text-block",
                        "text_preview": text_preview,
                        "outside_page": not (0 <= box[0] and 0 <= box[1] and box[2] <= width and box[3] <= height)})
    return {"page": page, "status": "DETECTED" if regions else "NO_NATIVE_TEXT",
            "width": width, "height": height, "rotation": rotation, "regions": regions}


def extract_layout(path: Path, pages: int, cancel: threading.Event) -> dict[str, Any]:
    """Keep page errors explicit; never treat an empty native layer as a blank page."""
    results = []
    region_count = 0
    try:
        metadata = ocr.submit(
            lambda: ocr.run_process(["pdfinfo", "-f", "1", "-l", str(pages), str(path)], cancel=cancel),
            cancel=cancel,
        ).result().decode("utf-8", errors="replace")
        rotations = {int(page): int(rotation) % 360 for page, rotation in
                     re.findall(r"Page\s+(\d+)\s+rot:\s*(-?\d+)", metadata)}
    except ocr.Cancelled:
        raise
    except (OSError, subprocess.SubprocessError):
        rotations = {}
    for page in range(1, pages + 1):
        if cancel.is_set():
            raise ocr.Cancelled("Layout extraction cancelled")
        try:
            rotation = rotations.get(page)
            if rotation not in (0, 90, 180, 270):
                raise ValueError("PDF rotation is unavailable or unsupported")
            result = ocr.submit(native_page, path, page, rotation, cancel, cancel=cancel).result()
            if region_count + len(result["regions"]) > MAX_LAYOUT_REGIONS:
                raise ValueError("Too many PDF layout blocks in document")
            region_count += len(result["regions"])
            results.append(result)
        except ocr.Cancelled:
            raise
        except (ValueError, KeyError, ET.ParseError, OSError, subprocess.SubprocessError) as exc:
            # Extraction remains usable; a missing layout must not look like an empty page.
            results.append({"page": page, "status": "FAILED", "error": type(exc).__name__, "regions": []})
    return {"version": "poppler-native-blocks-v1", "coordinate_system": "cropbox-top-left-points",
            "status": "PARTIAL", "pages": results}
