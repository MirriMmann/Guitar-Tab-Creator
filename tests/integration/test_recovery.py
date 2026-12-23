import hashlib
import json
import sqlite3
import zipfile
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tab_refiner.api import create_app
from tab_refiner.backup import export_backup, restore_backup
from tab_refiner.domain import events_with_time

pytest_plugins = ["test_analysis"]


def test_legacy_migration_snapshots_history_and_future_version_is_read_only(audio_project):
    store, state, _ = audio_project
    database = store.directory(state["id"]) / "project.sqlite"
    with sqlite3.connect(database) as db:
        db.execute("PRAGMA user_version=1")
        db.execute("DROP TABLE schema_migrations")
        for table, key in (("project", "id"), ("history", "ordinal")):
            for identity, encoded in db.execute(f"SELECT {key},state FROM {table}").fetchall():
                value = json.loads(encoded)
                value["schema_version"] = 1
                value.pop("recovery", None)
                db.execute(f"UPDATE {table} SET state=? WHERE {key}=?", (json.dumps(value), identity))
    migrated = store.get(state["id"])
    assert migrated["schema_version"] == 2 and migrated["revision"] == state["revision"]
    snapshots = list(database.parent.glob("backups/before-v2-*.sqlite"))
    assert any(sqlite3.connect(p).execute("PRAGMA user_version").fetchone()[0] == 1 for p in snapshots)
    assert migrated["event_ids"] == state["event_ids"]
    with sqlite3.connect(database) as db:
        assert all(
            json.loads(row[0])["schema_version"] == 2 for row in db.execute("SELECT state FROM history")
        )
        db.execute("PRAGMA user_version=999")
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="не поддерживается"):
        store.get(state["id"])
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before
    assert not store.list() and len(store.issues()) == 1


def test_backup_restore_preserves_sources_notes_locks_and_undo(audio_project, tmp_path):
    store, state, asset = audio_project
    event = events_with_time(state)[0]
    original = store.directory(state["id"]) / "original.gp"
    state = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "lock"},
        lambda s: {**s, "locks": {event["id"]: ["fret"]}},
        "Lock",
    )
    cache = original.parent / "assets" / asset["id"] / "model-evidence-cache"
    cache.mkdir()
    (cache / "cached.json").write_text("{}", encoding="utf8")
    path = export_backup(store, state["id"], tmp_path / "проект с медиа.gtrproject")
    with zipfile.ZipFile(path) as archive:
        assert not any("model-evidence-cache" in item for item in archive.namelist())
    restored = restore_backup(store, path)
    assert restored["id"] != state["id"]
    assert restored["name"].endswith("(восстановлено)")
    assert restored["created_at"] > state["created_at"]
    assert restored["score"] == state["score"] and restored["event_ids"] == state["event_ids"]
    assert restored["locks"] == state["locks"] and restored["can_undo"]
    folder = store.directory(restored["id"])
    assert (folder / "original.gp").read_bytes() == original.read_bytes()
    assert (folder / "assets" / asset["id"] / asset["source_file"]).is_file()
    undone = store.change(
        restored["id"], restored["revision"], str(uuid4()), {"kind": "undo"}, lambda s: s, "Undo"
    )
    assert undone["id"] == restored["id"] and not undone["locks"]
    assert store.get(state["id"])["locks"] == state["locks"]


@pytest.mark.parametrize("malicious", ["../outside.txt", "assets/CON", "PROJECT.SQLITE", "C:/outside"])
def test_unsafe_archive_rejected_without_partial_project(audio_project, tmp_path, malicious):
    store, state, _ = audio_project
    good = export_backup(store, state["id"], tmp_path / "good.gtrproject")
    with zipfile.ZipFile(good, "a") as archive:
        archive.writestr(malicious, "malicious")
    with pytest.raises(ValueError):
        restore_backup(store, good)
    assert len(store.list()) == 1 and not list(store.root.glob(".restore-*"))
    assert not (store.root / "outside.txt").exists()


def test_tamper_and_low_disk_never_replace_original(audio_project, tmp_path, monkeypatch):
    store, state, _ = audio_project
    archive = export_backup(store, state["id"], tmp_path / "project.gtrproject")
    bad = tmp_path / "bad.gtrproject"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(bad, "w") as target:
        for item in source.infolist():
            target.writestr(item.filename, b"broken" if item.filename == "original.gp" else source.read(item))
    with pytest.raises(ValueError, match="сумма"):
        restore_backup(store, bad)
    from collections import namedtuple

    usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr("tab_refiner.backup.shutil.disk_usage", lambda _: usage(100, 100, 0))
    with pytest.raises(ValueError, match="места"):
        export_backup(store, state["id"], tmp_path / "no-space.gtrproject")
    assert store.get(state["id"])["revision"] == state["revision"]


def test_backup_api_and_diagnostics_do_not_expose_private_content(audio_project):
    store, state, _ = audio_project
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        client.headers.update(
            {"Authorization": f"Bearer {app.state.token}", "Origin": "http://127.0.0.1:8765"}
        )
        url = f"/api/v1/projects/{state['id']}"
        identifier = client.post(url + "/backup").json()["backup_id"]
        data = client.get(url + "/backup/" + identifier)
        assert data.status_code == 200
        restored = client.post(
            "/api/v1/projects/restore", files={"file": ("project.gtrproject", data.content)}
        )
        assert restored.status_code == 200, restored.text
        assert restored.json()["id"] != state["id"]
        diagnostics = client.get("/api/v1/diagnostics")
        assert app.state.token not in diagnostics.text and str(store.root) not in diagnostics.text
        assert state["name"] not in diagnostics.text and diagnostics.json()["project_count"] == 2
        assert client.get("/api/v1/storage/issues").json() == []
