"""Bounded extraction of digital PDF text and embedded image occurrences using Poppler."""

import hashlib
import math
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Generator
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from monju_ingestor.application import ocr
from monju_ingestor.application.layout import extract_layout
from monju_ingestor.domain.models import (
    ContentType,
    ContentUnit,
    PageLocator,
    Provenance,
    Transformation,
)

MAX_PAGES = 1000
MAX_TEXT_BYTES = 64 * 1024 * 1024
MAX_IMAGES = 2000
MAX_IMAGE_BYTES = 200 * 1024 * 1024


_process_context = threading.local()


def command(*args: str) -> bytes:
    return ocr.run_process(
        list(args), timeout=120, cancel=getattr(_process_context, "cancel", None)
    )


def text_parts(text: str, default_type: str) -> list[tuple[str, str]]:
    # Conservative recognition: standalone equations and explicitly labelled exercises.
    # All line endings and whitespace remain in exactly one unit.
    parts: list[tuple[str, str]] = []
    exercise = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        exercise_start = bool(
            re.match(
                r"^(exercise|exercises|esercizio|esercizi)\s*(\d|[.:])",
                stripped,
                re.IGNORECASE,
            )
        )
        if exercise_start:
            exercise = True
        elif not stripped:
            exercise = False
        formula = bool(
            re.fullmatch(
                r"(?:\$\$.+\$\$|\\\[.+\\\]|[^\w\n]*[\wα-ωΑ-Ω][^\n]{0,160}\s*[=≠≤≥]\s*[^\n]+)",
                stripped,
            )
        )
        kind = "EXERCISE" if exercise else ("FORMULA" if formula else default_type)
        if parts and parts[-1][0] == kind and kind != "FORMULA" and not exercise_start:
            parts[-1] = (kind, parts[-1][1] + line)
        else:
            parts.append((kind, line))
    return parts


def native_poppler_pages(
    path: Path, pages: int, workers: int, cancel: threading.Event
) -> Generator[tuple[int, bytes]]:
    """Extract a bounded number of pages globally, yielding in source order."""
    limit = max(1, min(workers, ocr.WORKERS, pages))
    pending: dict[int, Future[bytes]] = {}
    next_page = 1

    def extract(page: int) -> bytes:
        _process_context.cancel = cancel
        try:
            return command(
                "pdftotext", "-layout", "-nopgbrk", "-f", str(page),
                "-l", str(page), str(path), "-",
            )
        finally:
            _process_context.cancel = None

    try:
        for page in range(1, pages + 1):
            while next_page <= pages and len(pending) < limit:
                pending[next_page] = ocr.submit(extract, next_page, cancel=cancel)
                next_page += 1
            future = pending[page]
            while not future.done():
                if cancel.is_set():
                    raise ocr.Cancelled("PDF extraction cancelled")
                wait([future], timeout=0.1)
            data = future.result()
            del pending[page]
            yield page, data
    except BaseException:
        cancel.set()
        for future in pending.values():
            future.cancel()
        wait(pending.values())
        raise


def extract_pdf(
    path: Path,
    assets: Path,
    version: UUID,
    run: UUID,
    ocr_mode: str = "all",
    ocr_languages: str = "ita+eng",
    *,
    pdf_text_backend: str = "poppler",
    ocr_workers: int = 8,
    ocr_threads: int = 1,
    ocr_timeout: int = 120,
    ocr_retries: int = 0,
    ocr_psm: int = 3,
    ocr_oem: int = 3,
    ocr_max_dimension: int = 2400,
    ocr_dpi: int | None = None,
    ocr_grayscale: bool = False,
    ocr_model_family: str = "system",
    cache_dir: Path | None = None,
    cache_max_bytes: int = 512 * 1024 * 1024,
    cancel: threading.Event | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Extract native text, independent OCR and raster images; preserve page provenance."""
    cancel = cancel or threading.Event()
    _process_context.cancel = cancel
    info = command("pdfinfo", str(path)).decode("utf-8", errors="replace")
    match = re.search(r"^Pages:\s*(\d+)", info, re.MULTILINE)
    if not match or not 1 <= int(match.group(1)) <= MAX_PAGES:
        raise ValueError(f"PDF must have between 1 and {MAX_PAGES} pages")
    pages = int(match.group(1))
    page_points: dict[int, float] = {}
    if ocr_dpi is not None and ocr_mode in ("all", "selective"):
        sizes = command("pdfinfo", "-f", "1", "-l", str(pages), str(path)).decode(
            "utf-8", errors="replace"
        )
        for number, width, height in re.findall(
            r"Page\s+(\d+)\s+size:\s*([\d.]+)\s+x\s+([\d.]+)\s+pts", sizes
        ):
            page_points[int(number)] = max(float(width), float(height))
        if len(page_points) != pages or any(v <= 0 for v in page_points.values()):
            raise ValueError(
                "Cannot determine all PDF page dimensions for the requested DPI"
            )
    if pdf_text_backend not in ("poppler", "pypdf"):
        raise ValueError("Unsupported digital PDF extraction backend")
    pdf_reader: Any = None
    backend_version: str | None = None
    if pdf_text_backend == "pypdf":
        import importlib

        try:
            module = importlib.import_module("pypdf")
        except ImportError as exc:
            raise ValueError("pypdf is not installed; install the pdf-python extra") from exc
        backend_version = str(module.__version__)
        pdf_reader = module.PdfReader(path, strict=True)
        if len(pdf_reader.pages) != pages:
            raise ValueError("PDF backends disagree on the page count")
    provenance = Provenance(
        method="digital PDF extraction",
        provider=pdf_text_backend,
        transformation=Transformation.DIRECT_EXTRACTION,
        parameters={"text_mode": "layout", "page_numbers": "one-based", "backend_version": backend_version,
                    "layout_mode_strip_rotated": False if pdf_text_backend == "pypdf" else None},
    )
    units: list[ContentUnit] = []
    ocr_pages: list[dict[str, Any]] = []
    ocr_version: str | None = None
    ocr_signature: str | None = None
    tessdata_dir: Path | None = None
    if ocr_mode in ("all", "selective") and ocr_model_family != "system":
        configured = os.environ.get("MONJU_TESSDATA_" + ocr_model_family.upper())
        if not configured or not Path(configured).is_dir():
            raise ValueError(
                f"Tesseract model family {ocr_model_family} is not configured"
            )
        tessdata_dir = Path(configured)
    tesseract_dir_args = ["--tessdata-dir", str(tessdata_dir)] if tessdata_dir else []
    if ocr_mode in ("all", "selective"):
        langs_output = command("tesseract", *tesseract_dir_args, "--list-langs").decode(
            "utf-8", errors="replace"
        )
        available = langs_output.splitlines()[1:]
        missing = sorted(set(ocr_languages.split("+")) - set(available))
        if missing:
            raise ValueError(
                f"Tesseract language data unavailable: {', '.join(missing)}"
            )
        version_output = subprocess.run(
            ["tesseract", "--version"], check=True, capture_output=True, timeout=10
        )
        ocr_signature = version_output.stdout.decode("utf-8", errors="replace").strip()
        ocr_version = ocr_signature.splitlines()[0]
    total = 0
    native_pages: dict[int, str] = {}
    empty_text_pages: list[int] = []

    def native_pages_iterator() -> Generator[tuple[int, bytes]]:
        if pdf_reader is None:
            yield from native_poppler_pages(path, pages, ocr_workers, cancel)
            return
        for page in range(1, pages + 1):
            if cancel.is_set():
                raise ocr.Cancelled("PDF extraction cancelled")
            raw = pdf_reader.pages[page - 1].extract_text(
                extraction_mode="layout", layout_mode_strip_rotated=False
            )
            yield page, (raw or "").encode("utf-8")

    native_iterator = native_pages_iterator()
    try:
        for page, data in native_iterator:
            if cancel.is_set():
                raise ocr.Cancelled("PDF extraction cancelled")
            total += len(data)
            if total > MAX_TEXT_BYTES:
                raise ValueError("Extracted PDF text exceeds the 64 MB limit")
            text = data.decode("utf-8", errors="strict")
            native_pages[page] = text
            if not text.strip():
                empty_text_pages.append(page)
            parts = text_parts(text, "TEXT")
            for kind, raw in parts:
                units.append(
                    ContentUnit(
                        id=uuid4(),
                        source_version_id=version,
                        extraction_run_id=run,
                        content_type=ContentType(kind),
                        raw_text=raw,
                        content_hash=hashlib.sha256(raw.encode()).hexdigest(),
                        sequence_index=len(units),
                        stream_id="pdf-text",
                        locator=PageLocator(page=page),
                        provenance=provenance,
                    )
                )
    finally:
        native_iterator.close()
    layout = extract_layout(path, pages, cancel)
    listing = command("pdfimages", "-list", str(path)).decode("utf-8", errors="replace")
    rows = [line.split() for line in listing.splitlines()[2:] if line.strip()]
    image_pages = {
        int(row[0])
        for row in rows
        if len(row) >= 3 and row[0].isdigit() and row[2] == "image"
    }
    if ocr_mode in ("all", "selective"):
        data_match = re.search(r'"([^"\n]+)"', langs_output.splitlines()[0])
        model_dir = Path(data_match.group(1)) if data_match else None
        model_hashes: dict[str, str] = {}
        for language in ocr_languages.split("+"):
            trained = model_dir / (language + ".traineddata") if model_dir else None
            if trained is None or not trained.is_file():
                # An unverifiable language model makes cache reuse unsafe.
                cache_dir = None
            else:
                model_hashes[language] = hashlib.sha256(
                    trained.read_bytes()
                ).hexdigest()
        settings = {
            "version": ocr_version,
            "engine_signature": ocr_signature,
            "languages": ocr_languages,
            "model_family": ocr_model_family,
            "model_hashes": model_hashes,
            "psm": ocr_psm,
            "oem": ocr_oem,
            "render_max_dimension_px": ocr_max_dimension,
            "dpi": ocr_dpi,
            "grayscale": ocr_grayscale,
            "preprocessing_version": "none-v1",
            "output_version": "tesseract-utf8-text-v1",
            "threads": ocr_threads,
        }
        effective_workers = max(1, min(ocr_workers, ocr.WORKERS, pages))
        ocr_started = time.monotonic()
        if progress:
            progress(
                {
                    "event": "plan",
                    "total_pages": pages,
                    "effective_workers": effective_workers,
                }
            )
        results: dict[int, tuple[bytes, dict[str, Any]]] = {}
        todo: list[int] = []
        for page in range(1, pages + 1):
            native = native_pages[page]
            # This conservative opt-in heuristic still cannot verify native text fidelity.
            if (
                ocr_mode == "selective"
                and native.strip()
                and page not in image_pages
                and "\ufffd" not in native
                and not any(ord(c) < 32 and c not in "\n\r\t\f" for c in native)
            ):
                diagnostic = {
                    "page": page,
                    "status": "SKIPPED",
                    "strategy": "native-text-only",
                    "reason": "Native text present and no embedded raster images; visual or text-layer completeness is not verified.",
                    "provider": "poppler",
                    "duration_seconds": 0.0,
                    "unprocessed_regions": "entire page not OCRed",
                }
                results[page] = (b"", diagnostic)
                if progress:
                    progress({**diagnostic, "raw_text": ""})
            else:
                todo.append(page)

        def process_page(page: int) -> tuple[bytes, dict[str, Any]]:
            _process_context.cancel = cancel
            started = time.monotonic()
            if progress:
                progress(
                    {
                        "page": page,
                        "status": "PROCESSING",
                        "strategy": "full-page",
                        "provider": "tesseract",
                    }
                )
            attempts = 0
            current_key: str | None = None
            try:
                while True:
                    attempts += 1
                    try:
                        if cancel and cancel.is_set():
                            raise ocr.Cancelled("OCR cancelled")
                        dimension = (
                            min(
                                ocr_max_dimension,
                                math.ceil(page_points[page] * ocr_dpi / 72),
                            )
                            if ocr_dpi is not None
                            else ocr_max_dimension
                        )
                        args = [
                            "pdftoppm",
                            "-f",
                            str(page),
                            "-l",
                            str(page),
                            "-scale-to",
                            str(dimension),
                            "-png",
                            "-singlefile",
                        ]
                        if ocr_grayscale:
                            args.append("-gray")
                        render_start = time.monotonic()
                        rendered = command(*args, str(path))
                        render_time = time.monotonic() - render_start
                        if len(rendered) > 128 * 1024 * 1024:
                            raise ValueError("Rendered page exceeds 128 MB")
                        width, height = ocr.image_dimensions(rendered)
                        env = os.environ.copy()
                        env["OMP_THREAD_LIMIT"] = str(ocr_threads)
                        recognition_time = 0.0

                        def recognize(
                            rendered: bytes = rendered, env: dict[str, str] = env
                        ) -> bytes:
                            nonlocal recognition_time
                            started_ocr = time.monotonic()
                            try:
                                return ocr.run_process(
                                    [
                                        "tesseract",
                                        "stdin",
                                        "stdout",
                                        *tesseract_dir_args,
                                        "-l",
                                        ocr_languages,
                                        "--psm",
                                        str(ocr_psm),
                                        "--oem",
                                        str(ocr_oem),
                                    ],
                                    data=rendered,
                                    timeout=ocr_timeout,
                                    cancel=cancel,
                                    env=env,
                                )
                            finally:
                                recognition_time += time.monotonic() - started_ocr

                        current_key = ocr.cache_key(rendered, settings)
                        if progress and cache_dir is not None:
                            progress(
                                {
                                    "page": page,
                                    "status": "PROCESSING",
                                    "strategy": "full-page",
                                    "provider": "tesseract",
                                    "cache_key": current_key,
                                }
                            )
                        data, hit, key = ocr.recognize_cached(
                            rendered,
                            settings,
                            cache_dir,
                            cache_max_bytes,
                            recognize,
                            cancel=cancel,
                        )
                        parse_start = time.monotonic()
                        text = data.decode("utf-8", errors="strict")
                        parse_time = time.monotonic() - parse_start
                        diagnostic = {
                            "page": page,
                            "status": "COMPLETED",
                            "characters": len(text),
                            "strategy": "full-page",
                            "reason": "Full OCR requested"
                            if ocr_mode == "all"
                            else (
                                "Raster image present or native text absent or suspicious"
                            ),
                            "provider": "tesseract",
                            "render_seconds": round(render_time, 4),
                            "ocr_seconds": round(recognition_time, 4),
                            "parse_seconds": round(parse_time, 4),
                            "duration_seconds": round(time.monotonic() - started, 4),
                            "image_width_px": width,
                            "image_height_px": height,
                            "image_bytes": len(rendered),
                            "requested_dpi": ocr_dpi,
                            "effective_dpi": round(
                                dimension * 72 / page_points[page], 2
                            )
                            if ocr_dpi is not None
                            else None,
                            "cache_hit": hit if cache_dir is not None else None,
                            "cache_key": key,
                            "attempts": attempts,
                            "retries": attempts - 1,
                        }
                        return data, diagnostic
                    except (
                        subprocess.SubprocessError,
                        OSError,
                        UnicodeError,
                        ValueError,
                    ) as exc:
                        if attempts > ocr_retries:
                            return b"", {
                                "page": page,
                                "status": "FAILED",
                                "strategy": "full-page",
                                "provider": "tesseract",
                                "error": str(exc),
                                "attempts": attempts,
                                "retries": attempts - 1,
                                "cache_key": current_key,
                                "duration_seconds": round(
                                    time.monotonic() - started, 4
                                ),
                            }
            finally:
                _process_context.cancel = None

        pending: dict[Future[tuple[bytes, dict[str, Any]]], int] = {}
        iterator = iter(todo)
        try:

            def replenish() -> None:
                while len(pending) < effective_workers:
                    page = next(iterator, None)
                    if page is None:
                        break
                    if progress:
                        progress(
                            {
                                "page": page,
                                "status": "QUEUED",
                                "strategy": "full-page",
                                "provider": "tesseract",
                            }
                        )
                    future = ocr.submit(process_page, page, cancel=cancel)
                    pending[future] = page

            replenish()
            while pending:
                if cancel and cancel.is_set():
                    raise ocr.Cancelled("OCR cancelled")
                completed, _ = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                for future in completed:
                    page = pending.pop(future)
                    data, diagnostic = future.result()
                    total += len(data)
                    if total > MAX_TEXT_BYTES:
                        raise ValueError(
                            "Extracted PDF text and OCR exceed the 64 MB limit"
                        )
                    results[page] = (data, diagnostic)
                    if progress:
                        progress(
                            {
                                **diagnostic,
                                "raw_text": data.decode("utf-8", errors="strict"),
                            }
                        )
                replenish()
        except BaseException:
            cancel.set()
            for future in pending:
                future.cancel()
            # Running subprocesses observe the event; wait until they are reaped.
            wait(pending)
            raise
        for page in sorted(results):
            data, diagnostic = results[page]
            for kind, raw in text_parts(
                data.decode("utf-8", errors="strict"), "OCR_TEXT"
            ):
                units.append(
                    ContentUnit(
                        id=uuid4(),
                        source_version_id=version,
                        extraction_run_id=run,
                        content_type=ContentType(kind),
                        raw_text=raw,
                        content_hash=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                        sequence_index=len(units),
                        stream_id="pdf-ocr",
                        locator=PageLocator(page=page),
                        provenance=Provenance(
                            method="page render and optical character recognition",
                            provider="tesseract",
                            provider_version=ocr_version,
                            transformation=Transformation.MACHINE_RECONSTRUCTION,
                            parameters={
                                **settings,
                                "cache_hit": diagnostic.get("cache_hit", False),
                                "cache_key": diagnostic.get("cache_key"),
                            },
                        ),
                    )
                )
            ocr_pages.append(diagnostic)
        ocr_elapsed = time.monotonic() - ocr_started
        if progress:
            progress({"event": "finished", "elapsed_seconds": round(ocr_elapsed, 4)})
    if len(rows) > MAX_IMAGES:
        raise ValueError("PDF contains too many image objects")
    assets.mkdir(parents=True, exist_ok=True)
    command("pdfimages", "-png", "-p", str(path), str(assets / "image"))
    size = 0
    for row in rows:
        if len(row) < 3 or row[2] != "image":
            continue  # soft masks are not independent image occurrences
        page, number = int(row[0]), int(row[1])
        candidates = list(assets.glob(f"image-{page:03d}-{number:03d}.*"))
        if len(candidates) != 1:
            raise ValueError(
                f"Could not locate extracted image {number} on page {page}"
            )
        image = candidates[0]
        size += image.stat().st_size
        if size > MAX_IMAGE_BYTES:
            raise ValueError("Extracted PDF images exceed the 200 MB limit")
        data = image.read_bytes()
        asset_id = str(uuid4())
        target = assets / (asset_id + image.suffix)
        image.rename(target)
        units.append(
            ContentUnit(
                id=uuid4(),
                source_version_id=version,
                extraction_run_id=run,
                content_type=ContentType.IMAGE,
                asset_reference=asset_id,
                content_hash=hashlib.sha256(data).hexdigest(),
                sequence_index=len(units),
                stream_id="pdf-images",
                locator=PageLocator(page=page),
                provenance=provenance,
                metadata={
                    "media_type": "image/png"
                    if image.suffix == ".png"
                    else "image/x-portable-anymap",
                    "filename": target.name,
                },
            )
        )
    # Remove auxiliary masks; they are not independent visible images.
    for extra in assets.glob("image-*"):
        extra.unlink()
    failures = [item["page"] for item in ocr_pages if item["status"] == "FAILED"]
    warnings: list[str] = []
    failed_layout = [item["page"] for item in layout["pages"] if item["status"] == "FAILED"]
    if failed_layout:
        warnings.append(f"Native text layout failed on {len(failed_layout)} page(s), including {failed_layout[:30]}.")
    if empty_text_pages:
        warnings.append(
            f"No digital text on {len(empty_text_pages)} page(s), including {empty_text_pages[:30]}."
        )
    empty_ocr_pages = [
        item["page"]
        for item in ocr_pages
        if item["status"] == "COMPLETED" and item["characters"] == 0
    ]
    if empty_ocr_pages:
        warnings.append(
            f"OCR recognized no text on {len(empty_ocr_pages)} page(s), including {empty_ocr_pages[:30]}; they may be blank or unreadable."
        )
    if ocr_mode == "selective" and any(
        item["status"] == "SKIPPED" for item in ocr_pages
    ):
        warnings.append(
            "Some pages were not OCRed because native text was present and no raster image was detected; completeness is not verified."
        )
    if failures:
        warnings.append(
            f"OCR failed on {len(failures)} page(s), including {failures[:30]}; results are partial."
        )
    return {
        "kind": "pdf",
        "units": [unit.model_dump(mode="json") for unit in units],
        "warnings": warnings,
        "page_count": pages,
        "layout": layout,
        "ocr": {
            "status": "PARTIAL"
            if failures or any(item["status"] == "SKIPPED" for item in ocr_pages)
            else ("COMPLETED" if ocr_mode in ("all", "selective") else "DISABLED"),
            "provider": "tesseract",
            "provider_version": ocr_version,
            "languages": ocr_languages if ocr_mode in ("all", "selective") else None,
            "render_max_dimension_px": ocr_max_dimension,
            "psm": ocr_psm,
            "effective_workers": effective_workers
            if ocr_mode in ("all", "selective")
            else 0,
            "elapsed_seconds": round(ocr_elapsed, 4)
            if ocr_mode in ("all", "selective")
            else None,
            "settings": settings if ocr_mode in ("all", "selective") else {},
            "pages": ocr_pages,
        },
    }
