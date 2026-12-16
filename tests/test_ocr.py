"""Exercise real Poppler/Tesseract against generated scanned and mixed PDFs."""

import subprocess
import zlib
from pathlib import Path
from uuid import uuid4

import pytest

from monju_ingestor.application.pdf import extract_pdf
from test_pdf import make_pdf


def scanned_pdf(tmp_path: Path, header: bool = False) -> bytes:
    digital = tmp_path / 'digital.pdf'
    digital.write_bytes(make_pdf())
    ppm = subprocess.run(['pdftoppm', '-r', '144', '-singlefile', str(digital)], check=True, capture_output=True).stdout
    magic, dimensions, maxval, pixels = ppm.split(b'\n', 3)
    assert magic == b'P6' and maxval == b'255'
    width, height = (int(value) for value in dimensions.split())
    assert len(pixels) == width * height * 3
    stream = b'q 300 0 0 220 0 0 cm /Im0 Do Q\n'
    if header:
        stream += b'BT /F1 8 Tf 5 210 Td (HEADER) Tj ET\n'
    compressed = zlib.compress(pixels)
    objects = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 220] /Resources << /Font << /F1 4 0 R >> /XObject << /Im0 6 0 R >> >> /Contents 5 0 R >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
        b'<< /Length %d >>\nstream\n' % len(stream) + stream + b'\nendstream',
        b'<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n' % (width, height, len(compressed)) + compressed + b'\nendstream',
    ]
    data = b'%PDF-1.4\n'; offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data)); data += f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n'
    xref = len(data)
    data += f'xref\n0 {len(offsets)}\n'.encode() + b'0000000000 65535 f \n'
    for offset in offsets[1:]:
        data += f'{offset:010d} 00000 n \n'.encode()
    return data + f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()


def test_real_ocr_recognizes_scanned_page_and_preserves_provenance(tmp_path: Path) -> None:
    pdf = tmp_path / 'scan.pdf'; pdf.write_bytes(scanned_pdf(tmp_path))
    result = extract_pdf(pdf, tmp_path / 'assets', uuid4(), uuid4(), 'all', 'ita+eng')
    units = result['units']
    ocr = [u for u in units if u['stream_id'] == 'pdf-ocr']
    recognized = ''.join(u['raw_text'] for u in ocr)
    assert 'definition' in recognized.lower()
    assert result['ocr']['status'] == 'COMPLETED'
    assert result['ocr']['languages'] == 'ita+eng'
    assert ocr[0]['locator']['page'] == 1
    assert ocr[0]['provenance']['transformation'] == 'MACHINE_RECONSTRUCTION'
    assert ocr[0]['provenance']['provider'] == 'tesseract'
    assert any(u['content_type'] == 'IMAGE' for u in units)


def test_ocr_also_runs_when_page_contains_digital_header(tmp_path: Path) -> None:
    pdf = tmp_path / 'mixed.pdf'; pdf.write_bytes(scanned_pdf(tmp_path, header=True))
    result = extract_pdf(pdf, tmp_path / 'assets', uuid4(), uuid4(), 'all', 'ita+eng')
    native = ''.join(u['raw_text'] for u in result['units'] if u['stream_id'] == 'pdf-text')
    ocr = ''.join(u['raw_text'] for u in result['units'] if u['stream_id'] == 'pdf-ocr')
    assert 'HEADER' in native and 'definition' not in native.lower()
    assert 'definition' in ocr.lower()
    assert result['ocr']['status'] == 'COMPLETED'


def test_missing_ocr_language_is_explicit_and_ocr_can_be_disabled(tmp_path: Path) -> None:
    pdf = tmp_path / 'source.pdf'; pdf.write_bytes(make_pdf())
    with pytest.raises(ValueError, match='language data unavailable'):
        extract_pdf(pdf, tmp_path / 'a', uuid4(), uuid4(), 'all', 'xyz')
    result = extract_pdf(pdf, tmp_path / 'b', uuid4(), uuid4(), 'off', 'xyz')
    assert result['ocr']['status'] == 'DISABLED'
    assert not any(u['stream_id'] == 'pdf-ocr' for u in result['units'])


def test_failed_ocr_page_retains_digital_text_and_reports_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from monju_ingestor.application import pdf as pdf_module
    original = pdf_module.command
    def fail_render(*args: str) -> bytes:
        if args[0] == 'pdftoppm':
            raise subprocess.TimeoutExpired(args, 120)
        return original(*args)
    monkeypatch.setattr(pdf_module, 'command', fail_render)
    pdf = tmp_path / 'source.pdf'; pdf.write_bytes(make_pdf())
    result = extract_pdf(pdf, tmp_path / 'assets', uuid4(), uuid4(), 'all', 'ita+eng')
    assert result['ocr']['status'] == 'PARTIAL'
    assert result['ocr']['pages'][0]['status'] == 'FAILED'
    assert 'failed' in result['warnings'][0]
    assert any(unit['stream_id'] == 'pdf-text' for unit in result['units'])


def test_ocr_page_failure_marks_extraction_run_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import json
    from monju_ingestor import main
    monkeypatch.setenv('MONJU_INGESTOR_DATA', str(tmp_path))
    main.initialize()
    source_id, version_id, run_id = map(str, (uuid4(), uuid4(), uuid4()))
    main.original_path(source_id).write_bytes(make_pdf())
    with main.connect() as db:
        db.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)', (source_id, version_id, 'mixed.pdf', 'pdf', 'application/pdf', 1, 'hash', main.now()))
        db.execute('INSERT INTO runs (id,source_id,status,created_at,config) VALUES (?,?,?,?,?)', (run_id, source_id, 'QUEUED', main.now(), '{}'))
    monkeypatch.setattr(main, 'extract_pdf', lambda *args, **kwargs: {'kind':'pdf','ocr':{'status':'PARTIAL'},'warnings':['OCR failed'], 'units':[]})
    asyncio.run(main.process(run_id, main.source_row(source_id), main.Options()))
    with main.connect() as db:
        row = db.execute('SELECT status,result FROM runs WHERE id=?', (run_id,)).fetchone()
    assert row['status'] == 'PARTIAL'
    assert json.loads(row['result'])['warnings'] == ['OCR failed']
