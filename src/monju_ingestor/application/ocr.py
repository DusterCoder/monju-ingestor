"""Bounded, process-wide CPU OCR execution and content-addressed result cache."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

DEFAULT_WORKERS = max(1, min(24, int(os.environ.get("MONJU_OCR_WORKERS", "8"))))
WORKERS = DEFAULT_WORKERS
_pool = ThreadPoolExecutor(max_workers=24, thread_name_prefix="monju-ocr")
_slots = threading.BoundedSemaphore(48)
_cache_locks = [threading.Lock() for _ in range(128)]
_eviction_lock = threading.Lock()
_state_lock = threading.Lock()
_state_changed = threading.Condition(_state_lock)
_queued = 0
_active = 0


def pool_status() -> dict[str, int]:
    with _state_lock:
        return {
            "worker_limit": WORKERS,
            "active_workers": _active,
            "available_workers": max(0, WORKERS - _active),
            "queued_pages": _queued,
        }


def configure_workers(limit: int) -> None:
    if isinstance(limit, bool) or not 1 <= limit <= 24:
        raise ValueError("OCR worker limit must be between 1 and 24")
    global WORKERS
    with _state_changed:
        WORKERS = limit
        _state_changed.notify_all()


class Cancelled(Exception):
    """The extraction was cancelled while waiting or executing."""


def submit[T](
    function: Callable[..., T], *args: Any, cancel: threading.Event | None = None
) -> Future[T]:
    """Limit running and submitted pages across all documents in this process."""
    while not _slots.acquire(timeout=0.1):
        if cancel is not None and cancel.is_set():
            raise Cancelled("OCR cancelled while waiting for capacity")
    if cancel is not None and cancel.is_set():
        _slots.release()
        raise Cancelled("OCR cancelled while waiting for capacity")
    global _queued
    with _state_lock:
        _queued += 1

    def wrapped() -> T:
        global _queued, _active
        with _state_changed:
            while _active >= WORKERS:
                if cancel is not None and cancel.is_set():
                    _queued -= 1
                    raise Cancelled("OCR cancelled while waiting for an active worker")
                _state_changed.wait(timeout=0.1)
            if cancel is not None and cancel.is_set():
                _queued -= 1
                raise Cancelled("OCR cancelled before processing")
            _queued -= 1
            _active += 1
        try:
            return function(*args)
        finally:
            with _state_changed:
                _active -= 1
                _state_changed.notify_all()

    try:
        future = _pool.submit(wrapped)
    except BaseException:
        with _state_lock:
            _queued -= 1
        _slots.release()
        raise

    def done(finished: Future[T]) -> None:
        global _queued
        if finished.cancelled():
            with _state_lock:
                _queued -= 1
        _slots.release()

    future.add_done_callback(done)
    return future


def run_process(
    args: list[str],
    *,
    data: bytes | None = None,
    timeout: float = 120,
    cancel: threading.Event | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    """Terminate the child on timeout or cancellation, and reap it before returning."""
    if cancel is not None and cancel.is_set():
        raise Cancelled("OCR cancelled")
    process = subprocess.Popen(
        args,
        stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    started = time.monotonic()
    supplied = data
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled("OCR cancelled")
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(args, timeout)
            try:
                stdout, stderr = process.communicate(
                    input=supplied, timeout=min(0.2, remaining)
                )
                break
            except subprocess.TimeoutExpired:
                supplied = None
        if process.returncode:
            raise subprocess.CalledProcessError(
                process.returncode, args, output=stdout, stderr=stderr
            )
        return stdout
    except BaseException:
        process.kill()
        process.communicate()
        raise


def image_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Poppler returned an invalid PNG")
    return struct.unpack(">II", data[16:24])


def cache_key(image: bytes, config: dict[str, Any]) -> str:
    envelope = {"image_sha256": hashlib.sha256(image).hexdigest(), **config}
    return hashlib.sha256(
        json.dumps(
            envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def recognize_cached(
    image: bytes,
    config: dict[str, Any],
    directory: Path | None,
    max_bytes: int,
    recognize: Callable[[], bytes],
    cancel: threading.Event | None = None,
) -> tuple[bytes, bool, str]:
    """Cache exact output only; callers create fresh source/run provenance."""
    key = cache_key(image, config)
    if directory is None or max_bytes <= 0:
        return recognize(), False, key
    lock = _cache_locks[int(key[:8], 16) % len(_cache_locks)]
    while not lock.acquire(timeout=0.1):
        if cancel is not None and cancel.is_set():
            raise Cancelled("OCR cancelled while waiting for cache")
    try:
        if cancel is not None and cancel.is_set():
            raise Cancelled("OCR cancelled while waiting for cache")
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (key + ".json")
        try:
            entry = json.loads(target.read_text(encoding="utf-8"))
            data = base64.b64decode(entry["data"], validate=True)
            if (
                entry["key"] != key
                or hashlib.sha256(data).hexdigest() != entry["sha256"]
            ):
                raise ValueError("cache entry checksum mismatch")
            os.utime(target, None)
            return data, True, key
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass
        data = recognize()
        payload = json.dumps(
            {
                "key": key,
                "sha256": hashlib.sha256(data).hexdigest(),
                "data": base64.b64encode(data).decode("ascii"),
            },
            separators=(",", ":"),
        ).encode()
        if len(payload) <= max_bytes:
            with _eviction_lock:
                with tempfile.NamedTemporaryFile(
                    dir=directory, prefix=".writing-", delete=False
                ) as temp:
                    temporary = Path(temp.name)
                    try:
                        temp.write(payload)
                        temp.flush()
                        os.fsync(temp.fileno())
                    except BaseException:
                        temporary.unlink(missing_ok=True)
                        raise
                try:
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
                entries = sorted(
                    (p for p in directory.glob("*.json") if p.is_file()),
                    key=lambda p: p.stat().st_mtime_ns,
                )
                total = sum(p.stat().st_size for p in entries)
                for path in entries:
                    if total <= max_bytes:
                        break
                    size = path.stat().st_size
                    path.unlink(missing_ok=True)
                    total -= size
        return data, False, key
    finally:
        lock.release()


def cache_status(directory: Path) -> dict[str, int]:
    with _eviction_lock:
        entries = list(directory.glob("*.json")) if directory.exists() else []
        sizes = [p.stat().st_size for p in entries if p.exists()]
        return {"entries": len(sizes), "bytes": sum(sizes)}


def clear_cache(directory: Path) -> int:
    # Hold the same lock order as recognition before deleting entries.
    for lock in _cache_locks:
        lock.acquire()
    try:
        with _eviction_lock:
            entries = list(directory.glob("*.json")) if directory.exists() else []
            for path in entries:
                path.unlink(missing_ok=True)
            return len(entries)
    finally:
        for lock in reversed(_cache_locks):
            lock.release()


def purge_cache_keys(directory: Path, keys: list[str]) -> int:
    """Discard derived cache entries for deleted sources; shared entries may be rebuilt."""
    removed = 0
    for key in set(keys):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            continue
        lock = _cache_locks[int(key[:8], 16) % len(_cache_locks)]
        with lock, _eviction_lock:
            path = directory / (key + ".json")
            if path.exists():
                path.unlink()
                removed += 1
    return removed
