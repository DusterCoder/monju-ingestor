"""Local source storage and asynchronous text extraction API."""

import asyncio
import hashlib
import json
import logging
import mimetypes
import os
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from monju_ingestor.application import ocr
from monju_ingestor.application.image import extract_image, inspect_image
from monju_ingestor.application.pdf import extract_pdf
from monju_ingestor.application.text import extract_text

logger = logging.getLogger(__name__)

MAX_BYTES = 500 * 1024 * 1024
TEXT_LIMIT = 5 * 1024 * 1024
EXTENSIONS = {
    ".txt": "text", ".md": "text", ".markdown": "text", ".pdf": "pdf",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image", ".tif": "image", ".tiff": "image",
    ".mp3": "audio", ".wav": "audio", ".m4a": "audio", ".aac": "audio", ".flac": "audio", ".ogg": "audio", ".opus": "audio",
    ".mp4": "video", ".mov": "video", ".mkv": "video", ".webm": "video", ".avi": "video", ".m4v": "video",
}


def data_dir() -> Path:
    return Path(os.environ.get("MONJU_INGESTOR_DATA", "data")).resolve()


def now() -> str:
    return datetime.now(UTC).isoformat()


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(data_dir() / "ingestor.sqlite3", timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def initialize() -> None:
    (data_dir() / "originals").mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS sources (id TEXT PRIMARY KEY, version_id TEXT NOT NULL, filename TEXT NOT NULL,
            kind TEXT NOT NULL, media_type TEXT NOT NULL, size INTEGER NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
            status TEXT NOT NULL, created_at TEXT NOT NULL, completed_at TEXT, config TEXT NOT NULL, result TEXT, error TEXT);
        CREATE TABLE IF NOT EXISTS ocr_page_progress (
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            page INTEGER NOT NULL, status TEXT NOT NULL, details TEXT NOT NULL,
            raw_text TEXT, updated_at TEXT NOT NULL, PRIMARY KEY(run_id, page));
        CREATE TABLE IF NOT EXISTS ocr_service_settings (
            id INTEGER PRIMARY KEY CHECK(id=1), worker_limit INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS ocr_run_progress (
            run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
            total_pages INTEGER NOT NULL, effective_workers INTEGER NOT NULL, started_at TEXT NOT NULL, elapsed_seconds REAL);
        UPDATE runs SET status='INTERRUPTED', completed_at=CURRENT_TIMESTAMP, error='Service restarted during extraction'
            WHERE status IN ('QUEUED', 'RUNNING', 'CANCELLING');
        UPDATE ocr_page_progress SET status='INTERRUPTED' WHERE status IN ('QUEUED','PROCESSING')
            AND run_id IN (SELECT id FROM runs WHERE status='INTERRUPTED');
        """)
        row = db.execute("SELECT worker_limit FROM ocr_service_settings WHERE id=1").fetchone()
        ocr.configure_workers(int(row[0]) if row else ocr.DEFAULT_WORKERS)


def source_row(source_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Source not found")
    return dict(row)


def original_path(source_id: str) -> Path:
    # The identifier is checked and canonicalized before it becomes a path component.
    try:
        canonical = str(uuid.UUID(source_id))
    except ValueError as exc:
        raise HTTPException(404, "Source not found") from exc
    return data_dir() / "originals" / canonical


def validate(path: Path, filename: str) -> tuple[str, str]:
    suffix = Path(filename).suffix.lower()
    kind = EXTENSIONS.get(suffix)
    if not kind:
        raise ValueError("Unsupported file extension")
    with path.open("rb") as file:
        head = file.read(16)
    if not head:
        raise ValueError("Empty files are not supported")
    if kind == "text":
        if path.stat().st_size > TEXT_LIMIT:
            raise ValueError("Text files are limited to 5 MB")
        path.read_bytes().decode("utf-8", errors="strict")
        return kind, "text/markdown" if suffix != ".txt" else "text/plain"
    if kind == "pdf":
        if not head.startswith(b"%PDF-"):
            raise ValueError("File is not a PDF")
        return kind, "application/pdf"
    if kind == "image":
        valid = ((suffix == ".png" and head.startswith(b"\x89PNG\r\n\x1a\n")) or
                 (suffix in (".jpg", ".jpeg") and head.startswith(b"\xff\xd8\xff")) or
                 (suffix == ".webp" and head.startswith(b"RIFF") and head[8:12] == b"WEBP") or
                 (suffix in (".tif", ".tiff") and head[:4] in (b"II*\x00", b"MM\x00*")))
        if not valid:
            raise ValueError("File signature does not match image type")
        media_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        inspect_image(path, media_type)
        ocr.run_process(["ffmpeg", "-v", "error", "-xerror", "-noautorotate", "-i", str(path),
                         "-frames:v", "1", "-f", "null", "-"], timeout=30)
        return kind, media_type
    probe = subprocess.run(["ffprobe", "-protocol_whitelist", "file,pipe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(path)],
                           check=True, capture_output=True, timeout=30)
    streams = json.loads(probe.stdout).get("streams", [])
    if not any(stream.get("codec_type") == kind for stream in streams):
        raise ValueError(f"File does not contain a {kind} stream")
    return kind, mimetypes.guess_type(filename)[0] or "application/octet-stream"


class OcrPoolSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    worker_limit: int = Field(ge=1, le=24, strict=True)


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(default="turbo", pattern="^(turbo|small)$")
    device: str = Field(default="cuda", pattern="^(cuda|cpu)$")
    compute_type: str = Field(default="float16", min_length=1, max_length=30)
    language: str | None = Field(default=None, pattern=r"^[a-zA-Z]{2,8}$")
    pdf_text_backend: str = Field(default="poppler", pattern="^(poppler|pypdf)$")
    ocr_mode: str = Field(default="all", pattern="^(all|selective|off)$")
    ocr_languages: str = Field(default="ita+eng", pattern=r"^[a-z]{3}(\+[a-z]{3}){0,3}$")
    ocr_workers: int = Field(default=8, ge=1, le=24)
    ocr_threads: int = Field(default=1, ge=1, le=4)
    ocr_timeout: int = Field(default=120, ge=1, le=1200)
    ocr_retries: int = Field(default=0, ge=0, le=3)
    ocr_psm: int = Field(default=3, ge=0, le=13)
    ocr_oem: int = Field(default=3, ge=0, le=3)
    ocr_max_dimension: int = Field(default=2400, ge=300, le=8000)
    ocr_dpi: int | None = Field(default=None, ge=72, le=600)
    ocr_grayscale: bool = False
    ocr_model_family: str = Field(default='system', pattern='^(system|fast|standard|best)$')
    ocr_cache: bool = True
    ocr_cache_max_mb: int = Field(default=512, ge=1, le=4096)


async def stream_file(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            yield chunk


async def process(run_id: str, source: dict[str, Any], options: Options, cancel: threading.Event | None = None) -> None:
    with connect() as db:
        db.execute("UPDATE runs SET status='RUNNING' WHERE id=? AND status='QUEUED'", (run_id,))
    try:
        if cancel and cancel.is_set(): raise ocr.Cancelled('Extraction cancelled')
        path = original_path(source["id"])
        if source["kind"] == "text":
            unit = extract_text(path.read_bytes(), uuid.UUID(source["version_id"]), uuid.UUID(run_id))
            result: dict[str, Any] = {"kind": "text", "units": [unit.model_dump(mode="json")]}
        elif source["kind"] == "pdf":
            assets = data_dir() / "assets" / run_id
            try:
                def record_page(page: dict[str, Any]) -> None:
                    if page.get('event') == 'plan':
                        with connect() as db:
                            db.execute('INSERT OR REPLACE INTO ocr_run_progress VALUES (?,?,?,?,NULL)',
                                       (run_id, page['total_pages'], page['effective_workers'], now()))
                        return
                    if page.get('event') == 'finished':
                        with connect() as db:
                            db.execute('UPDATE ocr_run_progress SET elapsed_seconds=? WHERE run_id=?', (page['elapsed_seconds'], run_id))
                        return
                    detail = dict(page); raw_text = detail.pop('raw_text', None)
                    persist_started = time.monotonic()
                    with connect() as db:
                        db.execute("""INSERT INTO ocr_page_progress(run_id,page,status,details,raw_text,updated_at)
                            VALUES (?,?,?,?,?,?) ON CONFLICT(run_id,page) DO UPDATE SET
                            status=excluded.status, details=excluded.details,
                            raw_text=COALESCE(excluded.raw_text,ocr_page_progress.raw_text), updated_at=excluded.updated_at""",
                            (run_id, detail['page'], detail['status'], json.dumps(detail, ensure_ascii=False), raw_text, now()))
                    if detail['status'] in ('COMPLETED', 'FAILED', 'SKIPPED'):
                        detail['persistence_seconds'] = round(time.monotonic() - persist_started, 4)
                        with connect() as db:
                            db.execute('UPDATE ocr_page_progress SET details=? WHERE run_id=? AND page=?',
                                       (json.dumps(detail, ensure_ascii=False), run_id, detail['page']))
                result = await asyncio.to_thread(extract_pdf, path, assets, uuid.UUID(source["version_id"]), uuid.UUID(run_id),
                    options.ocr_mode, options.ocr_languages, pdf_text_backend=options.pdf_text_backend, ocr_workers=options.ocr_workers, ocr_threads=options.ocr_threads,
                    ocr_timeout=options.ocr_timeout, ocr_retries=options.ocr_retries, ocr_psm=options.ocr_psm,
                    ocr_oem=options.ocr_oem, ocr_max_dimension=options.ocr_max_dimension, ocr_dpi=options.ocr_dpi,
                    ocr_grayscale=options.ocr_grayscale, ocr_model_family=options.ocr_model_family, cache_dir=data_dir() / 'ocr-cache' if options.ocr_cache else None,
                    cache_max_bytes=options.ocr_cache_max_mb * 1024 * 1024, cancel=cancel, progress=record_page)
            except Exception:
                shutil.rmtree(assets, ignore_errors=True)
                raise
        elif source["kind"] == "image":
            assets = data_dir() / "assets" / run_id
            try:
                def record_image_cache(key: str) -> None:
                    with connect() as db:
                        db.execute("""INSERT OR REPLACE INTO ocr_page_progress
                            (run_id,page,status,details,raw_text,updated_at) VALUES (?,1,'PROCESSING',?,NULL,?)""",
                            (run_id, json.dumps({"cache_key": key}), now()))
                result = await asyncio.to_thread(
                    extract_image, path, assets, uuid.UUID(source["id"]),
                    uuid.UUID(source["version_id"]), uuid.UUID(run_id), source["media_type"],
                    options=options, cache_dir=data_dir() / "ocr-cache" if options.ocr_cache else None,
                    cancel=cancel or threading.Event(), progress=record_image_cache,
                )
                with connect() as db:
                    db.execute("UPDATE ocr_page_progress SET status=?,updated_at=? WHERE run_id=? AND page=1",
                               ("COMPLETED" if result["ocr"]["status"] == "COMPLETED" else "FAILED", now(), run_id))
            except Exception:
                shutil.rmtree(assets, ignore_errors=True)
                raise
        else:
            url = os.environ.get("INFERENCE_BASE_URL", "http://127.0.0.1:8001")
            params = {k: v for k, v in options.model_dump().items() if k in {"model", "device", "compute_type", "language"} and v is not None}
            async with httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(7200, connect=5)) as client:
                response = await client.post("/api/v1/transcriptions", params=params, content=stream_file(path),
                                             headers={"Content-Type": "application/octet-stream"})
                response.raise_for_status()
                result = response.json()
        if cancel and cancel.is_set(): raise ocr.Cancelled('Extraction cancelled')
        with connect() as db:
            layout_failed = any(page.get("status") == "FAILED" for page in result.get("layout", {}).get("pages", []))
            status = "PARTIAL" if result.get("ocr", {}).get("status") == "PARTIAL" or layout_failed else "COMPLETED"
            db.execute("UPDATE runs SET status=?, completed_at=?, result=? WHERE id=?",
                       (status, now(), json.dumps(result, ensure_ascii=False), run_id))
    except ocr.Cancelled:
        with connect() as db:
            db.execute("UPDATE ocr_page_progress SET status='CANCELLED', updated_at=? WHERE run_id=? AND status IN ('QUEUED','PROCESSING')", (now(), run_id))
            message = 'Extraction cancelled; completed OCR pages remain available in diagnostics.' if source['kind'] == 'pdf' else 'Image extraction cancelled.'
            db.execute("UPDATE runs SET status='CANCELLED', completed_at=?, error=? WHERE id=?", (now(), message, run_id))
    except Exception as exc:
        logger.exception("Extraction run %s failed", run_id)
        message = str(exc)
        if isinstance(exc, httpx.HTTPStatusError):
            message = f"Inference HTTP {exc.response.status_code}: {exc.response.text[:1000]}"
        with connect() as db:
            db.execute("UPDATE ocr_page_progress SET status='INTERRUPTED', updated_at=? WHERE run_id=? AND status IN ('QUEUED','PROCESSING')", (now(), run_id))
            db.execute("UPDATE runs SET status='FAILED', completed_at=?, error=? WHERE id=?", (now(), message, run_id))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    initialize()
    app.state.tasks = set()
    app.state.cancel_events = {}
    app.state.pdf_tasks = set()
    yield
    for event in app.state.cancel_events.values(): event.set()
    for task in app.state.tasks - app.state.pdf_tasks: task.cancel()
    if app.state.tasks:
        await asyncio.gather(*app.state.tasks, return_exceptions=True)


app = FastAPI(title="MONJU Ingestor", version="0.1.0", lifespan=lifespan)


@app.get("/api/v1/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "monju-ingestor"}


@app.post("/api/v1/sources", status_code=201)
async def upload(request: Request, filename: str) -> dict[str, Any]:
    if not filename or len(filename) > 255 or filename != Path(filename).name or "\\" in filename:
        raise HTTPException(422, "Invalid filename")
    source_id, version_id = str(uuid.uuid4()), str(uuid.uuid4())
    path = original_path(source_id)
    pending = path.with_suffix(".upload")
    digest = hashlib.sha256()
    size = 0
    linked = False
    try:
        with pending.open("xb") as output:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Source exceeds 500 MB")
                digest.update(chunk)
                output.write(chunk)
        kind, media_type = await asyncio.to_thread(validate, pending, filename)
        with connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM sources WHERE sha256=? AND size=? ORDER BY created_at LIMIT 1", (digest.hexdigest(), size)).fetchone()
            if existing is not None:
                return {**dict(existing), "duplicate": True}
            os.link(pending, path)
            linked = True
            db.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)",
                       (source_id, version_id, filename, kind, media_type, size, digest.hexdigest(), now()))
    except (ValueError, UnicodeError, subprocess.SubprocessError, OSError, sqlite3.Error, HTTPException) as exc:
        if linked:
            path.unlink(missing_ok=True)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(422, f"Invalid source: {exc}") from exc
    finally:
        pending.unlink(missing_ok=True)
    return {**source_row(source_id), "duplicate": False}


@app.get("/api/v1/sources")
def sources(limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    if not 1 <= limit <= 100 or offset < 0:
        raise HTTPException(422, "Invalid pagination")
    with connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM sources ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset))]


@app.get("/api/v1/sources/{source_id}")
def detail(source_id: str) -> dict[str, Any]:
    return source_row(source_id)


@app.get("/api/v1/sources/{source_id}/original")
def original(source_id: str) -> FileResponse:
    source = source_row(source_id)
    return FileResponse(original_path(source_id), media_type=source["media_type"], filename=source["filename"], content_disposition_type="inline")


@app.post("/api/v1/sources/{source_id}/runs", status_code=202)
async def start_run(source_id: str, options: Options, request: Request) -> dict[str, Any]:
    source = source_row(source_id)
    if source["kind"] not in ("text", "pdf", "image", "audio", "video"):
        raise HTTPException(422, "Extraction for this source type is not available yet")
    run_id = str(uuid.uuid4())
    with connect() as db:
        db.execute("INSERT INTO runs (id,source_id,status,created_at,config) VALUES (?,?,?,?,?)",
                   (run_id, source_id, "QUEUED", now(), options.model_dump_json()))
    cancel = threading.Event()
    request.app.state.cancel_events[run_id] = cancel
    task = asyncio.create_task(process(run_id, source, options, cancel))
    request.app.state.tasks.add(task)
    if source['kind'] in ('pdf', 'image'): request.app.state.pdf_tasks.add(task)
    def cleanup(finished: asyncio.Task[None]) -> None:
        request.app.state.tasks.discard(finished)
        request.app.state.pdf_tasks.discard(finished)
        request.app.state.cancel_events.pop(run_id, None)
    task.add_done_callback(cleanup)
    return run_detail(run_id)


@app.get("/api/v1/sources/{source_id}/runs")
def runs(source_id: str, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    source_row(source_id)
    if not 1 <= limit <= 100 or offset < 0:
        raise HTTPException(422, "Invalid pagination")
    with connect() as db:
        return [run_data(row) for row in db.execute("SELECT * FROM runs WHERE source_id=? ORDER BY created_at DESC LIMIT ? OFFSET ?", (source_id, limit, offset))]


def run_data(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["config"] = json.loads(result["config"])
    if result["result"] is not None:
        result["result"] = json.loads(result["result"])
    return result


@app.get("/api/v1/runs/{run_id}")
def run_detail(run_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Run not found")
    result = run_data(row)
    with connect() as db:
        plan = db.execute('SELECT * FROM ocr_run_progress WHERE run_id=?', (run_id,)).fetchone()
        if plan:
            pages = db.execute('SELECT status,details FROM ocr_page_progress WHERE run_id=?', (run_id,)).fetchall()
            details = [json.loads(p['details']) for p in pages]
            counts = {name.lower(): sum(p['status'] == name for p in pages) for name in ('QUEUED','PROCESSING','COMPLETED','FAILED','SKIPPED','CANCELLED','INTERRUPTED')}
            elapsed_end = datetime.fromisoformat(result['completed_at']) if result.get('completed_at') else datetime.now(UTC)
            if elapsed_end.tzinfo is None: elapsed_end = elapsed_end.replace(tzinfo=UTC)
            elapsed = plan['elapsed_seconds'] if plan['elapsed_seconds'] is not None else max(0.0, (elapsed_end - datetime.fromisoformat(plan['started_at'])).total_seconds())
            completed = counts['completed']
            result['ocr_progress'] = {'total_pages': plan['total_pages'], 'effective_workers': plan['effective_workers'],
                **counts, 'not_scheduled': max(0, plan['total_pages'] - len(pages)),
                'cache_hits': sum(d.get('cache_hit') is True for d in details),
                'cache_misses': sum(d.get('cache_hit') is False for d in details),
                'elapsed_seconds': round(elapsed, 4), 'pages_per_second': round(completed / elapsed, 4) if elapsed else None,
                'worker_cumulative_seconds': round(sum(float(d.get('duration_seconds', 0)) for d in details), 4),
                'average_page_seconds': round(sum(float(d.get('duration_seconds', 0)) for p, d in zip(pages, details) if p['status'] == 'COMPLETED') / completed, 4) if completed else None,
                # Deprecated compatibility alias: this counts completed pages, not detected regions.
                'processed_regions': completed,
                'pool': ocr.pool_status()}
    return result


@app.get("/api/v1/ocr/status")
def ocr_status() -> dict[str, Any]:
    return {'pool': ocr.pool_status(), 'cache': ocr.cache_status(data_dir() / 'ocr-cache')}


_ocr_settings_lock = threading.Lock()


@app.put("/api/v1/ocr/pool")
def update_ocr_pool(settings: OcrPoolSettings) -> dict[str, int]:
    with _ocr_settings_lock:
        with connect() as db:
            db.execute("INSERT INTO ocr_service_settings (id,worker_limit) VALUES (1,?) "
                       "ON CONFLICT(id) DO UPDATE SET worker_limit=excluded.worker_limit", (settings.worker_limit,))
        ocr.configure_workers(settings.worker_limit)
    return ocr.pool_status()


@app.delete("/api/v1/ocr/cache")
def clear_ocr_cache() -> dict[str, int]:
    return {'deleted_entries': ocr.clear_cache(data_dir() / 'ocr-cache')}


@app.get("/api/v1/runs/{run_id}/ocr-pages")
def ocr_pages(run_id: str, limit: int = 100, offset: int = 0, include_text: bool = False) -> list[dict[str, Any]]:
    run_detail(run_id)
    if not 1 <= limit <= 100 or offset < 0: raise HTTPException(422, 'Invalid pagination')
    with connect() as db:
        rows = db.execute("SELECT page,status,details,raw_text,updated_at FROM ocr_page_progress WHERE run_id=? ORDER BY page LIMIT ? OFFSET ?", (run_id, limit, offset)).fetchall()
    output = []
    for row in rows:
        detail = json.loads(row['details']); detail.update(status=row['status'], updated_at=row['updated_at'])
        if include_text: detail['raw_text'] = row['raw_text']
        output.append(detail)
    return output


@app.post("/api/v1/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request) -> dict[str, Any]:
    run = run_detail(run_id)
    source = source_row(run['source_id'])
    if source['kind'] not in ('pdf', 'image'): raise HTTPException(409, 'Cancellation is available for PDF and image extraction only')
    event = request.app.state.cancel_events.get(run_id)
    if event is None:
        if run['status'] in ('COMPLETED', 'PARTIAL', 'FAILED', 'CANCELLED', 'INTERRUPTED'): return run
        raise HTTPException(409, 'Extraction is not managed by this service process')
    with connect() as db:
        db.execute("UPDATE runs SET status='CANCELLING' WHERE id=? AND status IN ('QUEUED','RUNNING')", (run_id,))
    event.set()
    return run_detail(run_id)


@app.get("/api/v1/runs/{run_id}/layout/pages/{page}/preview")
async def layout_page_preview(run_id: str, page: int) -> Response:
    run = run_detail(run_id)
    layout = (run.get("result") or {}).get("layout") or {}
    if not any(item.get("page") == page and item.get("status") != "FAILED"
               for item in layout.get("pages", [])):
        raise HTTPException(404, "Layout page not found")
    source = source_row(run["source_id"])
    if source["kind"] != "pdf":
        raise HTTPException(404, "Layout page not found")

    def render() -> bytes:
        return ocr.run_process(["pdftoppm", "-f", str(page), "-l", str(page), "-cropbox",
                                "-scale-to", "1200", "-singlefile", "-png",
                                str(original_path(run["source_id"]))], timeout=120)

    try:
        data = await asyncio.to_thread(lambda: ocr.submit(render).result())
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(502, "Could not render layout page") from exc
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "private, no-store"})


@app.get("/api/v1/runs/{run_id}/assets/{asset_id}")
def asset(run_id: str, asset_id: str) -> FileResponse:
    try:
        run_id = str(uuid.UUID(run_id))
        asset_id = str(uuid.UUID(asset_id))
    except ValueError as exc:
        raise HTTPException(404, "Asset not found") from exc
    run = run_detail(run_id)
    for unit in (run.get("result") or {}).get("units", []):
        if unit.get("content_type") == "IMAGE" and unit.get("asset_reference") == asset_id:
            filename = unit["metadata"]["filename"]
            return FileResponse(data_dir() / "assets" / run_id / filename, media_type=unit["metadata"]["media_type"])
    raise HTTPException(404, "Asset not found")


@app.get("/api/v1/runs/{run_id}/assets/{asset_id}/integrity")
def asset_integrity(run_id: str, asset_id: str) -> dict[str, Any]:
    response = asset(run_id, asset_id)
    run = run_detail(str(uuid.UUID(run_id)))
    canonical = str(uuid.UUID(asset_id))
    unit = next(item for item in run["result"]["units"] if item.get("asset_reference") == canonical)
    expected = unit.get("content_hash")
    try:
        with Path(response.path).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError:
        return {"status": "MISSING", "asset_id": canonical, "expected_sha256": expected, "actual_sha256": None}
    except OSError:
        return {"status": "INACCESSIBLE", "asset_id": canonical, "expected_sha256": expected, "actual_sha256": None}
    return {"status": "VERIFIED" if actual == expected else "MISMATCH", "asset_id": canonical,
            "expected_sha256": expected, "actual_sha256": actual}


@app.delete("/api/v1/sources/{source_id}")
def delete_source(source_id: str) -> dict[str, str]:
    """Move data to a retryable deletion area before removing database records."""
    path = original_path(source_id)
    source_id = path.name
    trash = data_dir() / "deleting" / source_id
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT 1 FROM sources WHERE id=?", (source_id,)).fetchone()
        if row is not None:
            if db.execute("SELECT 1 FROM runs WHERE source_id=? AND status IN ('QUEUED','RUNNING','CANCELLING')", (source_id,)).fetchone():
                raise HTTPException(409, "Wait for the active extraction to finish before deleting this source")
            run_ids = [r[0] for r in db.execute("SELECT id FROM runs WHERE source_id=?", (source_id,))]
            cache_keys = []
            for run_id in run_ids:
                for progress_row in db.execute('SELECT details FROM ocr_page_progress WHERE run_id=?', (run_id,)):
                    detail = json.loads(progress_row['details'])
                    if isinstance(detail.get('cache_key'), str): cache_keys.append(detail['cache_key'])
            # Cached text is derived from the deleted source. Shared entries may be rebuilt.
            ocr.purge_cache_keys(data_dir() / 'ocr-cache', cache_keys)
            trash.mkdir(parents=True, exist_ok=True)
            moved: list[tuple[Path, Path]] = []
            try:
                for src in [path, *(data_dir() / "assets" / run_id for run_id in run_ids)]:
                    if src.exists():
                        target = trash / ("original" if src == path else src.name)
                        src.rename(target)
                        moved.append((src, target))
                db.execute("DELETE FROM runs WHERE source_id=?", (source_id,))
                db.execute("DELETE FROM sources WHERE id=?", (source_id,))
                db.commit()
            except Exception:
                db.rollback()
                for src, target in reversed(moved):
                    target.rename(src)
                raise
        elif not trash.exists():
            raise HTTPException(404, "Source not found")
    # If cleanup fails, the same request retries deletion of this private tombstone.
    shutil.rmtree(trash)
    return {"status": "deleted"}
