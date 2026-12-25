import asyncio
import errno
import sqlite3
import sys
from contextlib import closing, contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from tab_refiner import uploads
from tab_refiner.api import create_app
from tab_refiner.gp import ROOT
from tab_refiner.media_input import input_options, open_local_media
from tab_refiner.migrations import BASE_SCHEMA, initialize_schema, validate_imported_schema
from tab_refiner.process_io import capture_process
from tab_refiner.session import BrowserSession

ORIGIN = "http://127.0.0.1:8765"
PROJECTS = "/api/v1/projects"
SESSION = "/api/v1/session"
REFERENCE = ROOT / "tests/fixtures/stage0/reference.gp"


def test_browser_session_requires_pairing_and_keeps_owner_actions_separate(tmp_path):
    app = create_app(tmp_path, ORIGIN)
    with TestClient(app, base_url=ORIGIN) as browser:
        assert "set-cookie" not in browser.get("/").headers
        assert browser.get(PROJECTS).status_code == 401
        issuer = browser.post(SESSION + "-ticket", headers={"Authorization": f"Bearer {app.state.token}"})
        assert issuer.status_code == 200
        assert issuer.headers["cache-control"] == "no-store"
        headers = {"Origin": ORIGIN, "X-Tab-Refiner-Ticket": issuer.json()["ticket"]}
        paired = browser.post(SESSION, headers=headers)
        assert paired.status_code == 204
        cookie = paired.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie and "path=/api/" in cookie
        assert browser.get(SESSION).status_code == 204
        assert browser.post(SESSION, headers=headers).status_code == 401
        assert browser.post(SESSION + "-ticket", headers={"Origin": ORIGIN}).status_code == 401
        assert (
            browser.post(PROJECTS, files={"file": (REFERENCE.name, REFERENCE.read_bytes())}).status_code
            == 403
        )
        created = browser.post(
            PROJECTS, headers={"Origin": ORIGIN}, files={"file": (REFERENCE.name, REFERENCE.read_bytes())}
        )
        assert created.status_code == 200, created.text
        assert browser.get(PROJECTS).json()[0]["id"] == created.json()["id"]


def test_browser_ticket_expires(monkeypatch):
    now = 200
    monkeypatch.setattr("tab_refiner.session.time.monotonic", lambda: now)
    session = BrowserSession()
    ticket = session.issue()
    now += 121
    assert not session.redeem(ticket)
    assert session.redeem(session.issue())


def test_upload_budget_counts_stream_bytes_before_parser_spools(monkeypatch):
    seen = []
    monkeypatch.setattr(uploads, "MULTIPART_OVERHEAD", 0)

    class Parser:
        spool_max_size = 1024

        def __init__(self, headers, stream, **kwargs):
            self.stream = stream

        async def parse(self):
            async for chunk in self.stream:
                seen.append(chunk)

    monkeypatch.setattr(uploads, "MultiPartParser", Parser)
    chunks = iter((b"ab", b"cd"))

    async def receive():
        return {"type": "http.request", "body": next(chunks), "more_body": True}

    async def upload():
        request = Request(
            {"type": "http", "headers": [(b"content-type", b"multipart/form-data; boundary=sample")]},
            receive,
        )
        async with uploads.upload_files(request, file=3):
            pytest.fail("Parser received a request above the size limit")

    with pytest.raises(uploads.HTTPException) as error:
        asyncio.run(upload())
    assert error.value.status_code == 413
    assert seen == [b"ab"]


@pytest.mark.parametrize("version", [1, 2])
def test_backup_accepts_only_the_project_schema(version):
    with closing(sqlite3.connect(":memory:")) as db:
        if version == 1:
            for sql in BASE_SCHEMA:
                db.execute(sql)
            db.execute("PRAGMA user_version=1")
        else:
            initialize_schema(db)
        validate_imported_schema(db)
        db.execute("CREATE TABLE metadata (description TEXT)")
        with pytest.raises(ValueError, match="Схема базы"):
            validate_imported_schema(db)


def test_child_output_is_capped_and_normal_bytes_are_complete(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_bytes(b"local input")
    args = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"]
    with source.open("rb") as file:
        result = capture_process(args, input_file=file, output_limit=16)
    assert result.stdout == b"local input"
    with source.open("rb") as file, pytest.raises(ValueError, match="лимит"):
        capture_process(args, input_file=file, output_limit=3)


def test_interrupted_asset_copy_leaves_no_unregistered_asset(tmp_path, monkeypatch, caplog):
    asset_root = tmp_path / "projects"
    app = create_app(asset_root, ORIGIN)
    with TestClient(app, base_url=ORIGIN) as client:
        client.headers.update({"Authorization": f"Bearer {app.state.token}"})
        response = client.post(PROJECTS, files={"file": (REFERENCE.name, REFERENCE.read_bytes())})
        assert response.status_code == 200, response.text
        identifier = response.json()["id"]

        def interrupt(source, output, length):
            output.write(source.read(1))
            raise OSError(errno.EIO, "copy interrupted", "private-recording-path.mp4")

        monkeypatch.setattr("tab_refiner.api.shutil.copyfileobj", interrupt)
        response = client.post(f"{PROJECTS}/{identifier}/media", files={"file": ("clip.mp4", b"clip")})
        assert response.status_code == 500
        assert "private-recording-path.mp4" not in caplog.text
        assert f"errno={errno.EIO}" in caplog.text
        assert not list((asset_root / identifier / "assets").iterdir())
        assert client.get(f"{PROJECTS}/{identifier}").json()["assets"] == []


@pytest.mark.parametrize(
    "filename,container", [("clip.mp4", "mov"), ("clip.mkv", "matroska"), ("clip.wav", "wav")]
)
def test_media_input_has_an_explicit_container_and_handle_only_protocol(filename, container):
    options = input_options(filename)
    assert options[options.index("-f") + 1] == container
    assert options[options.index("-protocol_whitelist") + 1] == "fd"
    if container == "mov":
        assert options[options.index("-enable_drefs") + 1] == "0"


def test_pyav_reads_the_open_file_with_nested_io_disabled(tmp_path, monkeypatch):
    source = tmp_path / "clip.mov"
    source.write_bytes(b"sample")
    decoder = SimpleNamespace(streams=SimpleNamespace(video=[]))

    @contextmanager
    def open_video(file, *, format, options, io_open):
        assert file.read() == b"sample"
        assert format == "mov" and options["enable_drefs"] == "0"
        with pytest.raises(PermissionError):
            io_open("other-input", 0, {})
        yield decoder

    monkeypatch.setattr("tab_refiner.media_input.av.open", open_video)
    with open_local_media(source) as opened:
        assert opened is decoder
