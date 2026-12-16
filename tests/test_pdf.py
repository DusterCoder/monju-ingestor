import asyncio
import hashlib
from pathlib import Path

import httpx
from pytest import MonkeyPatch

from monju_ingestor.main import app


def make_pdf() -> bytes:
    text = b'BT /F1 14 Tf 40 170 Td (A definition of mathematics.) Tj 0 -25 Td (x = y + z) Tj 0 -25 Td (Exercise 1: Solve the problem.) Tj ET\nq 20 0 0 20 40 40 cm /Im0 Do Q'
    objects = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 220] /Resources << /Font << /F1 4 0 R >> /XObject << /Im0 6 0 R >> >> /Contents 5 0 R >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
        b'<< /Length %d >>\nstream\n' % len(text) + text + b'\nendstream',
        b'<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 12 >>\nstream\n' + b'\xff\x00\x00' * 4 + b'\nendstream',
    ]
    data = b'%PDF-1.4\n'
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n'
    xref = len(data)
    data += f'xref\n0 {len(offsets)}\n'.encode() + b'0000000000 65535 f \n'
    for offset in offsets[1:]:
        data += f'{offset:010d} 00000 n \n'.encode()
    return data + f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()


def test_pdf_extracts_text_types_and_image_asset_and_deletes(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv('MONJU_INGESTOR_DATA', str(tmp_path))
    async def work() -> None:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                pdf = make_pdf()
                first = await client.post('/api/v1/sources?filename=lesson.pdf', content=pdf)
                source = first.json()
                duplicate = (await client.post('/api/v1/sources?filename=renamed.pdf', content=pdf)).json()
                assert duplicate['id'] == source['id'] and duplicate['duplicate']
                run = (await client.post(f"/api/v1/sources/{source['id']}/runs", json={})).json()
                for _ in range(300):
                    run = (await client.get(f"/api/v1/runs/{run['id']}")).json()
                    if run['status'] not in ('QUEUED', 'RUNNING'):
                        break
                    await asyncio.sleep(.01)
                assert run['status'] == 'COMPLETED', run
                layout = run['result']['layout']
                assert layout['status'] == 'PARTIAL'
                page = layout['pages'][0]
                assert page['status'] == 'DETECTED' and page['regions']
                assert all(region['method'] == 'poppler-native-text-block' for region in page['regions'])
                preview = await client.get(f"/api/v1/runs/{run['id']}/layout/pages/1/preview")
                assert preview.status_code == 200 and preview.content.startswith(b'\x89PNG\r\n\x1a\n')
                assert (await client.get(f"/api/v1/runs/{run['id']}/layout/pages/2/preview")).status_code == 404
                units = run['result']['units']
                assert {'TEXT', 'FORMULA', 'EXERCISE', 'IMAGE'} <= {u['content_type'] for u in units}
                assert 'A definition' in ''.join(u['raw_text'] or '' for u in units)
                image = next(u for u in units if u['content_type'] == 'IMAGE')
                assert image['locator']['page'] == 1
                asset = await client.get(f"/api/v1/runs/{run['id']}/assets/{image['asset_reference']}")
                assert asset.status_code == 200 and image['content_hash'] == hashlib.sha256(asset.content).hexdigest()
                deleted = await client.delete(f"/api/v1/sources/{source['id']}")
                assert deleted.status_code == 200
                assert (await client.get(f"/api/v1/runs/{run['id']}")).status_code == 404
                assert not list((tmp_path / 'originals').iterdir())
                assert not (tmp_path / 'assets' / run['id']).exists()
    asyncio.run(asyncio.wait_for(work(), 10))


def test_concurrent_duplicate_uploads_keep_one_source(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv('MONJU_INGESTOR_DATA', str(tmp_path))
    async def work() -> None:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                results = await asyncio.gather(*(client.post(f'/api/v1/sources?filename=copy{i}.txt', content=b'same data') for i in range(8)))
                assert all(response.status_code == 201 for response in results)
                assert len({response.json()['id'] for response in results}) == 1
                assert sum(not response.json()['duplicate'] for response in results) == 1
                assert len((await client.get('/api/v1/sources')).json()) == 1
                assert len(list((tmp_path / 'originals').iterdir())) == 1
    asyncio.run(asyncio.wait_for(work(), 10))


def test_optional_pypdf_backend_preserves_page_and_image_provenance(tmp_path: Path) -> None:
    from uuid import uuid4

    import pytest

    from monju_ingestor.application.pdf import extract_pdf

    pytest.importorskip('pypdf')
    pdf = tmp_path / 'document.pdf'
    pdf.write_bytes(make_pdf())
    result = extract_pdf(pdf, tmp_path / 'assets', uuid4(), uuid4(), 'off', 'eng', pdf_text_backend='pypdf')
    text_units = [unit for unit in result['units'] if unit['stream_id'] == 'pdf-text']
    assert 'A definition of mathematics' in ''.join(unit['raw_text'] for unit in text_units)
    assert all(unit['locator']['page'] == 1 for unit in text_units)
    assert all(unit['provenance']['provider'] == 'pypdf' for unit in text_units)
    assert all(unit['provenance']['parameters']['backend_version'] for unit in text_units)
    assert any(unit['content_type'] == 'IMAGE' for unit in result['units'])
    assert result['ocr']['status'] == 'DISABLED'
