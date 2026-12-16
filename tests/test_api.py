import asyncio
import io
import wave
from pathlib import Path

import httpx
from pytest import MonkeyPatch

from monju_ingestor.main import app


def wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b'\x00\x00' * 1600)
    return buffer.getvalue()


def test_upload_persists_original_and_text_run(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv('MONJU_INGESTOR_DATA', str(tmp_path))
    async def exercise() -> None:
        async with app.router.lifespan_context(app):  # noqa: SIM117
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                content = 'Caffè\r\nHello'.encode()
                first = await client.post('/api/v1/sources', params={'filename': 'notes.txt'}, content=content)
                second = await client.post('/api/v1/sources', params={'filename': 'copy.txt'}, content=content)
                assert first.status_code == second.status_code == 201
                source = first.json()
                assert source['id'] == second.json()['id']
                assert second.json()['duplicate'] is True
                assert source['sha256'] == second.json()['sha256']
                assert (await client.get(f"/api/v1/sources/{source['id']}/original")).content == content
                run = (await client.post(f"/api/v1/sources/{source['id']}/runs", json={})).json()
                for _ in range(100):
                    record = (await client.get(f"/api/v1/runs/{run['id']}")).json()
                    if record['status'] not in ('QUEUED', 'RUNNING'):
                        break
                    await asyncio.sleep(.01)
                assert record['status'] == 'COMPLETED'
                assert record['result']['units'][0]['raw_text'] == 'Caffè\r\nHello'
                assert len((await client.get('/api/v1/sources')).json()) == 1
        async with app.router.lifespan_context(app):  # noqa: SIM117
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                assert (await client.get(f"/api/v1/sources/{source['id']}/original")).content == content
                assert (await client.get(f"/api/v1/runs/{run['id']}")).json()['status'] == 'COMPLETED'
    asyncio.run(asyncio.wait_for(exercise(), 3))


def test_validate_actual_file_and_audio(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv('MONJU_INGESTOR_DATA', str(tmp_path))
    async def exercise() -> None:
        async with app.router.lifespan_context(app):  # noqa: SIM117
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                assert (await client.post('/api/v1/sources?filename=wrong.pdf', content=b'not pdf')).status_code == 422
                assert (await client.post('/api/v1/sources?filename=bad.txt', content=b'\xff')).status_code == 422
                assert (await client.post('/api/v1/sources?filename=../bad.txt', content=b'hi')).status_code == 422
                response = await client.post('/api/v1/sources?filename=sound.wav', content=wav_bytes())
                assert response.status_code == 201
                assert response.json()['kind'] == 'audio'
                original = await client.get(f"/api/v1/sources/{response.json()['id']}/original", headers={'Range': 'bytes=0-9'})
                assert original.status_code == 206
    asyncio.run(asyncio.wait_for(exercise(), 3))


def test_restart_marks_active_runs_interrupted(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    from monju_ingestor.main import connect, initialize, now

    monkeypatch.setenv('MONJU_INGESTOR_DATA', str(tmp_path))
    initialize()
    with connect() as db:
        db.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)', ('source', 'version', 'a.txt', 'text', 'text/plain', 1, 'a', now()))
        db.execute('INSERT INTO runs (id,source_id,status,created_at,config) VALUES (?,?,?,?,?)', ('run', 'source', 'RUNNING', now(), '{}'))
    initialize()
    with connect() as db:
        row = db.execute('SELECT status, error FROM runs WHERE id=?', ('run',)).fetchone()
        assert row is not None
        assert row['status'] == 'INTERRUPTED'
        assert 'restarted' in row['error']
