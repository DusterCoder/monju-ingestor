import asyncio
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from test_ocr import scanned_pdf
from test_pdf import make_pdf

from monju_ingestor.application import ocr
from monju_ingestor.application.pdf import extract_pdf
from monju_ingestor.main import app


def test_cache_key_invalidation_and_parallel_single_flight(tmp_path: Path) -> None:
    config = {"version": "5", "languages": "eng", "psm": 3}
    image = b"image"
    calls = 0
    lock = threading.Lock()
    output = []

    def recognize() -> bytes:
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.04)
        return b"unchanged OCR output\n"

    def work() -> None:
        output.append(ocr.recognize_cached(image, config, tmp_path, 100000, recognize))

    threads = [threading.Thread(target=work) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls == 1 and sum(hit for _, hit, _ in output) == 4
    assert all(value == b"unchanged OCR output\n" for value, _, _ in output)
    assert ocr.cache_key(image, config) != ocr.cache_key(image, {**config, "psm": 6})
    assert ocr.clear_cache(tmp_path) == 1
    assert ocr.cache_status(tmp_path) == {"entries": 0, "bytes": 0}


def test_cache_eviction_honors_limit(tmp_path: Path) -> None:
    for index in range(10):
        ocr.recognize_cached(
            str(index).encode(), {"version": "x"}, tmp_path, 600, lambda: b"x" * 100
        )
    assert ocr.cache_status(tmp_path)["bytes"] <= 600


def test_global_pool_limit_across_documents() -> None:
    active = 0
    maximum = 0
    lock = threading.Lock()

    def page() -> None:
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.04)
        with lock:
            active -= 1

    futures = [ocr.submit(page) for _ in range(ocr.WORKERS * 2)]
    for future in futures:
        future.result(timeout=5)
    assert 1 <= maximum <= ocr.WORKERS
    if ocr.WORKERS > 1:
        assert maximum > 1
    assert ocr.pool_status()["active_workers"] == 0


def test_native_poppler_pages_are_bounded_and_ordered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from monju_ingestor.application import pdf

    active = 0
    maximum = 0
    lock = threading.Lock()
    second_started = threading.Event()

    def command(*args: str) -> bytes:
        nonlocal active, maximum
        page = int(args[args.index("-f") + 1])
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            if page == 1:
                assert second_started.wait(3)
            elif page == 2:
                second_started.set()
            return f"page {page}".encode()
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(pdf, "command", command)
    previous = ocr.WORKERS
    try:
        ocr.configure_workers(2)
        pages = list(pdf.native_poppler_pages(tmp_path / "input.pdf", 5, 2, threading.Event()))
        assert pages == [(i, f"page {i}".encode()) for i in range(1, 6)]
        assert maximum == 2
    finally:
        ocr.configure_workers(previous)


def test_native_poppler_failure_cancels_and_joins_other_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from monju_ingestor.application import pdf

    running = threading.Event()
    stopped = threading.Event()
    cancel = threading.Event()

    def command(*args: str) -> bytes:
        page = int(args[args.index("-f") + 1])
        if page == 1:
            assert running.wait(3)
            raise subprocess.CalledProcessError(1, args)
        running.set()
        assert cancel.wait(3)
        stopped.set()
        raise ocr.Cancelled("cancelled")

    monkeypatch.setattr(pdf, "command", command)
    previous = ocr.WORKERS
    try:
        ocr.configure_workers(2)
        with pytest.raises(subprocess.CalledProcessError):
            list(pdf.native_poppler_pages(tmp_path / "input.pdf", 3, 2, cancel))
        assert cancel.is_set() and stopped.is_set()
    finally:
        ocr.configure_workers(previous)


def test_native_parallel_extraction_matches_sequential_pdf(
    tmp_path: Path,
) -> None:
    import subprocess

    source = tmp_path / "single.pdf"
    document = tmp_path / "multiple.pdf"
    source.write_bytes(make_pdf())
    subprocess.run(["pdfunite", *([str(source)] * 4), str(document)], check=True)
    sequential = extract_pdf(
        document, tmp_path / "sequential", uuid4(), uuid4(), "off", "eng", ocr_workers=1
    )
    parallel = extract_pdf(
        document, tmp_path / "parallel", uuid4(), uuid4(), "off", "eng", ocr_workers=4
    )
    def evidence(result: dict[str, object]) -> list[tuple[object, ...]]:
        units = result["units"]
        assert isinstance(units, list)
        return [
            (unit["locator"]["page"], unit["content_type"], unit["raw_text"], unit["content_hash"])
            for unit in units if unit["stream_id"] == "pdf-text"
        ]

    assert evidence(parallel) == evidence(sequential)
    assert {row[0] for row in evidence(parallel)} == {1, 2, 3, 4}


def test_native_poppler_consumer_close_cancels_pending_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from monju_ingestor.application import pdf

    running = threading.Event()
    stopped = threading.Event()
    cancel = threading.Event()

    def command(*args: str) -> bytes:
        page = int(args[args.index("-f") + 1])
        if page == 1:
            assert running.wait(3)
            return b"first"
        running.set()
        assert cancel.wait(3)
        stopped.set()
        raise ocr.Cancelled("cancelled")

    monkeypatch.setattr(pdf, "command", command)
    previous = ocr.WORKERS
    try:
        ocr.configure_workers(2)
        pages = pdf.native_poppler_pages(tmp_path / "input.pdf", 2, 2, cancel)
        assert next(pages) == (1, b"first")
        pages.close()
        assert cancel.is_set() and stopped.is_set()
    finally:
        ocr.configure_workers(previous)


def test_timeout_and_cancellation_stop_child() -> None:
    with pytest.raises(__import__("subprocess").TimeoutExpired):
        ocr.run_process(
            [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.1
        )
    cancel = threading.Event()
    timer = threading.Timer(0.1, cancel.set)
    timer.start()
    start = time.monotonic()
    with pytest.raises(ocr.Cancelled):
        ocr.run_process(
            [sys.executable, "-c", "import time; time.sleep(5)"], cancel=cancel
        )
    timer.join()
    assert time.monotonic() - start < 3


def test_selective_retains_mixed_page_and_cache_has_fresh_provenance(
    tmp_path: Path,
) -> None:
    digital = tmp_path / "digital.pdf"
    digital.write_bytes(make_pdf())
    # The fixture contains an image; it must not be excluded merely for having native text.
    result = extract_pdf(
        digital,
        tmp_path / "a",
        uuid4(),
        uuid4(),
        "selective",
        "eng",
        cache_dir=tmp_path / "cache",
    )
    assert result["ocr"]["pages"][0]["status"] == "COMPLETED"
    assert result["ocr"]["pages"][0]["cache_hit"] is False
    version, run = uuid4(), uuid4()
    cached = extract_pdf(
        digital,
        tmp_path / "b",
        version,
        run,
        "selective",
        "eng",
        cache_dir=tmp_path / "cache",
    )
    assert cached["ocr"]["pages"][0]["cache_hit"] is True
    first = [u for u in result["units"] if u["stream_id"] == "pdf-ocr"]
    second = [u for u in cached["units"] if u["stream_id"] == "pdf-ocr"]
    assert [u["raw_text"] for u in first] == [u["raw_text"] for u in second]
    assert second[0]["source_version_id"] == str(version) and second[0][
        "extraction_run_id"
    ] == str(run)
    assert second[0]["id"] != first[0]["id"]


def test_live_progress_and_cooperative_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from monju_ingestor import main

    monkeypatch.setenv("MONJU_INGESTOR_DATA", str(tmp_path))

    def fake_extract(*args: object, **kwargs: object) -> dict[str, object]:
        callback = kwargs["progress"]
        cancel = kwargs["cancel"]
        assert callable(callback) and isinstance(cancel, threading.Event)
        callback({"event": "plan", "total_pages": 2, "effective_workers": 1})
        callback(
            {
                "page": 1,
                "status": "COMPLETED",
                "raw_text": "saved text",
                "duration_seconds": 0.1,
                "cache_hit": False,
            }
        )
        callback({"page": 2, "status": "PROCESSING"})
        assert cancel.wait(5)
        raise ocr.Cancelled("cancelled")

    monkeypatch.setattr(main, "extract_pdf", fake_extract)

    async def work() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            source = (
                await client.post(
                    "/api/v1/sources?filename=source.pdf", content=make_pdf()
                )
            ).json()
            run = (
                await client.post(f"/api/v1/sources/{source['id']}/runs", json={})
            ).json()
            for _ in range(100):
                status = (await client.get(f"/api/v1/runs/{run['id']}")).json()
                if status.get("ocr_progress", {}).get("processing"):
                    break
                await asyncio.sleep(0.01)
            assert status["ocr_progress"]["completed"] == 1
            assert status["ocr_progress"]["processed_regions"] == 1  # Legacy page count, not region coverage.
            assert status["ocr_progress"]["total_pages"] == 2
            response = await client.post(f"/api/v1/runs/{run['id']}/cancel")
            assert response.json()["status"] in ("CANCELLING", "CANCELLED")
            for _ in range(100):
                status = (await client.get(f"/api/v1/runs/{run['id']}")).json()
                if status["status"] == "CANCELLED":
                    break
                await asyncio.sleep(0.01)
            assert status["status"] == "CANCELLED"
            pages = (
                await client.get(
                    f"/api/v1/runs/{run['id']}/ocr-pages?include_text=true"
                )
            ).json()
            assert (
                pages[0]["raw_text"] == "saved text"
                and pages[1]["status"] == "CANCELLED"
            )
            assert (
                await client.delete(f"/api/v1/sources/{source['id']}")
            ).status_code == 200

    asyncio.run(asyncio.wait_for(work(), 10))


def test_selective_skips_text_only_but_not_scanned_or_mixed(tmp_path: Path) -> None:
    text = b"BT /F1 14 Tf 40 170 Td (A complete digital text.) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 220] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(text) + text + b"\nendstream",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(offsets)}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        pdf += f"{offset:010d} 00000 n \n".encode()
    pdf += f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    source = tmp_path / "digital.pdf"
    source.write_bytes(pdf)
    result = extract_pdf(
        source, tmp_path / "digital-assets", uuid4(), uuid4(), "selective", "eng"
    )
    assert result["ocr"]["pages"][0]["status"] == "SKIPPED"
    assert result["ocr"]["pages"][0]["unprocessed_regions"]
    assert any(
        "completeness is not verified" in warning for warning in result["warnings"]
    )
    for mixed in (False, True):
        scan = tmp_path / f"scan-{mixed}.pdf"
        scan.write_bytes(scanned_pdf(tmp_path, header=mixed))
        found = extract_pdf(
            scan, tmp_path / f"assets-{mixed}", uuid4(), uuid4(), "selective", "eng"
        )
        assert found["ocr"]["pages"][0]["status"] == "COMPLETED"
        assert (
            "definition"
            in "".join(
                u["raw_text"] for u in found["units"] if u["stream_id"] == "pdf-ocr"
            ).lower()
        )


def test_requested_dpi_changes_raster_and_preserves_cap(tmp_path: Path) -> None:
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(make_pdf())
    first = extract_pdf(
        pdf,
        tmp_path / "a",
        uuid4(),
        uuid4(),
        "all",
        "eng",
        ocr_dpi=150,
        ocr_max_dimension=2400,
    )
    second = extract_pdf(
        pdf,
        tmp_path / "b",
        uuid4(),
        uuid4(),
        "all",
        "eng",
        ocr_dpi=300,
        ocr_max_dimension=2400,
    )
    a, b = first["ocr"]["pages"][0], second["ocr"]["pages"][0]
    assert a["image_width_px"] < b["image_width_px"] <= 2400
    assert a["effective_dpi"] == 150 and b["effective_dpi"] == 300


def test_restart_marks_ongoing_page_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from monju_ingestor import main

    monkeypatch.setenv("MONJU_INGESTOR_DATA", str(tmp_path))
    main.initialize()
    source, version, run = map(str, (uuid4(), uuid4(), uuid4()))
    with main.connect() as db:
        db.execute(
            "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)",
            (
                source,
                version,
                "x.pdf",
                "pdf",
                "application/pdf",
                10,
                "hash",
                main.now(),
            ),
        )
        db.execute(
            "INSERT INTO runs (id,source_id,status,created_at,config) VALUES (?,?,?,?,?)",
            (run, source, "RUNNING", main.now(), "{}"),
        )
        db.execute(
            "INSERT INTO ocr_page_progress VALUES (?,?,?,?,?,?)",
            (run, 1, "PROCESSING", "{}", None, main.now()),
        )
    main.initialize()
    with main.connect() as db:
        assert (
            db.execute("SELECT status FROM runs WHERE id=?", (run,)).fetchone()[0]
            == "INTERRUPTED"
        )
        assert (
            db.execute(
                "SELECT status FROM ocr_page_progress WHERE run_id=?", (run,)
            ).fetchone()[0]
            == "INTERRUPTED"
        )


def test_source_deletion_removes_associated_cached_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from monju_ingestor import main

    monkeypatch.setenv("MONJU_INGESTOR_DATA", str(tmp_path))
    main.initialize()
    source, version, run = map(str, (uuid4(), uuid4(), uuid4()))
    main.original_path(source).write_bytes(b"original")
    _, _, key = ocr.recognize_cached(
        b"image", {"v": 1}, tmp_path / "ocr-cache", 100000, lambda: b"derived text"
    )
    with main.connect() as db:
        db.execute(
            "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)",
            (source, version, "x.pdf", "pdf", "application/pdf", 8, "hash", main.now()),
        )
        db.execute(
            "INSERT INTO runs (id,source_id,status,created_at,config) VALUES (?,?,?,?,?)",
            (run, source, "COMPLETED", main.now(), "{}"),
        )
        db.execute(
            "INSERT INTO ocr_page_progress VALUES (?,?,?,?,?,?)",
            (
                run,
                1,
                "COMPLETED",
                json.dumps({"cache_key": key}),
                "derived text",
                main.now(),
            ),
        )
    main.delete_source(source)
    assert ocr.cache_status(tmp_path / "ocr-cache")["entries"] == 0
    assert not main.original_path(source).exists()
    with main.connect() as db:
        assert (
            db.execute(
                "SELECT count(*) FROM ocr_page_progress WHERE run_id=?", (run,)
            ).fetchone()[0]
            == 0
        )


def test_failed_render_retries_without_duplicating_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from monju_ingestor.application import pdf as pdf_module

    original = pdf_module.command
    calls = 0

    def flaky(*args: str) -> bytes:
        nonlocal calls
        if args[0] == "pdftoppm":
            calls += 1
            if calls == 1:
                raise subprocess.TimeoutExpired(args, 1)
        return original(*args)

    monkeypatch.setattr(pdf_module, "command", flaky)
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(make_pdf())
    result = extract_pdf(
        pdf, tmp_path / "assets", uuid4(), uuid4(), "all", "eng", ocr_retries=1
    )
    assert calls == 2 and result["ocr"]["pages"][0]["retries"] == 1
    assert result["ocr"]["status"] == "COMPLETED"
    assert result["ocr"]["pages"][0]["characters"] > 0


def test_missing_model_family_fails_explicitly_but_off_needs_no_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MONJU_TESSDATA_BEST", raising=False)
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(make_pdf())
    with pytest.raises(ValueError, match="not configured"):
        extract_pdf(
            pdf, tmp_path / "a", uuid4(), uuid4(), "all", "eng", ocr_model_family="best"
        )
    result = extract_pdf(
        pdf, tmp_path / "b", uuid4(), uuid4(), "off", "eng", ocr_model_family="best"
    )
    assert result["ocr"]["status"] == "DISABLED"


def test_global_pool_can_resize_without_stopping_running_pages() -> None:
    import threading
    import time

    from monju_ingestor.application import ocr

    previous = ocr.WORKERS
    release = threading.Event()
    started: list[int] = []
    lock = threading.Lock()

    def work(index: int) -> int:
        with lock:
            started.append(index)
        assert release.wait(5)
        return index

    futures = []
    try:
        ocr.configure_workers(1)
        futures = [ocr.submit(work, i) for i in range(3)]
        deadline = time.monotonic() + 2
        while len(started) < 1 and time.monotonic() < deadline:
            time.sleep(.01)
        assert len(started) == 1
        ocr.configure_workers(2)
        deadline = time.monotonic() + 2
        while len(started) < 2 and time.monotonic() < deadline:
            time.sleep(.01)
        assert len(started) == 2
        ocr.configure_workers(1)
        assert ocr.pool_status()['active_workers'] == 2
        assert ocr.pool_status()['available_workers'] == 0
        time.sleep(.05)
        assert len(started) == 2
    finally:
        release.set()
        for future in futures:
            future.result(timeout=3)
        ocr.configure_workers(previous)


def test_ocr_pool_configuration_is_persisted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from monju_ingestor import main
    from monju_ingestor.application import ocr

    previous = ocr.WORKERS
    monkeypatch.setenv('MONJU_INGESTOR_DATA', str(tmp_path))
    try:
        main.initialize()
        assert main.update_ocr_pool(main.OcrPoolSettings(worker_limit=3))['worker_limit'] == 3
        ocr.configure_workers(1)
        main.initialize()
        assert ocr.pool_status()['worker_limit'] == 3
    finally:
        ocr.configure_workers(previous)
