"""A6b1: actual project storage, publication, recovery and backup invariants."""

import base64
import hashlib
import io
import json
import sqlite3
import threading
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from tab_refiner.api import create_app
from tab_refiner.audio_draft import render_gp
from tab_refiner.backup import export_backup, restore_backup
from tab_refiner.gp import import_gp
from tab_refiner.maintenance import CleanupRequest, clean_storage
from tab_refiner.project import Conflict, Projects
from tab_refiner.research_draft_free import candidates
from tab_refiner.research_partial_grid import partial_grid
from tab_refiner.research_partial_ledger import encode_ledger
from tab_refiner.research_partial_preview import DraftPreviews
from tab_refiner.research_partial_storage import create_draft_project, evidence_status

WAV = "evidence/original.wav"
LEDGER = "evidence/partial-draft-ledger.json"
GP = "original.gp"


@pytest.fixture(scope="module")
def package():
    tuning = [64, 59, 55, 50, 45, 40]
    rows = [
        {"id": identity, "midi": midi, "onset_us": start, "offset_us": end,
         "periodicity": .99, "spread_cents": 10., "frames": 15, "alternatives": []}
        for identity, midi, start, end in [("a", 64, 0, 125000), ("b", 35, 250000, 375000)]
    ]
    report = partial_grid(candidates(rows, tuning, 24, 0), tuning, 24, 0, 120, 0)
    gp = base64.b64decode(render_gp(report["grid"])["data"], validate=True)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as source:
        source.setnchannels(1)
        source.setsampwidth(2)
        source.setframerate(44100)
        source.writeframes(bytes(88200))
    wav = buffer.getvalue()
    # Synthetic WAV verifies storage, not acoustic recognition.
    return wav, gp, encode_ledger(report, wav, gp)


@pytest.fixture
def store(tmp_path):
    return Projects(tmp_path / "projects")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def test_publication_and_reopen_preserve_exact_initial_bundle(store, package):
    wav, gp, ledger = package
    state = create_draft_project(store, wav, gp, ledger, "Phrase")
    identifier = state["id"]
    assert state["revision"] == 0 and not state["can_undo"]
    assert state["assets"] == [] and store.jobs(identifier) == []
    assert state["draft_evidence"] == {
        "schema": "partial-draft-origin-a6b.v1", "provisional": True,
        "audio_sha256": sha(wav), "gp_sha256": sha(gp), "ledger_sha256": sha(ledger),
    }
    assert [p["id"] for p in store.list()] == [identifier]
    folder = store.directory(identifier)
    assert (folder / GP).read_bytes() == gp
    assert (folder / WAV).read_bytes() == wav
    assert (folder / LEDGER).read_bytes() == ledger
    reopened = Projects(store.root)
    assert reopened.get(identifier) == state
    assert evidence_status(reopened, identifier) == {
        "status": "available", "observations": 2, "retained": 1, "excluded": 1,
        "provisional": True, "write_authority": False,
    }


@pytest.mark.parametrize("index", [0, 1, 2])
def test_invalid_package_never_publishes(store, package, index):
    bad = list(package)
    bad[index] += b"altered"
    before = set(store.root.iterdir())
    with pytest.raises(ValueError):
        create_draft_project(store, *bad, "Invalid")
    assert store.list() == []
    assert set(store.root.iterdir()) == before


@pytest.mark.parametrize("filename", ["original.gp", "original.wav", "partial-draft-ledger.json"])
def test_failed_file_write_never_exposes_partial_project(store, package, monkeypatch, filename):
    existing = store.create(import_gp(package[1]), package[1], "Keep", "keep.gp")
    before = set(store.root.iterdir())
    write = Path.write_bytes
    reached = []

    def fail_after_write(path, data):
        count = write(path, data)
        if path.name == filename:
            reached.append(path)
            assert [p["id"] for p in store.list()] == [existing["id"]]
            raise OSError("injected disk write failure")
        return count

    monkeypatch.setattr(Path, "write_bytes", fail_after_write)
    with pytest.raises(OSError, match="injected"):
        create_draft_project(store, *package, "Broken")
    assert len(reached) == 1
    assert store.get(existing["id"]) == existing
    assert set(store.root.iterdir()) == before


def test_successful_publication_never_exposes_partial_files(store, package, monkeypatch):
    write = Path.write_bytes
    observed = []

    def observe_write(path, data):
        count = write(path, data)
        if path.name in ("original.gp", "original.wav", "partial-draft-ledger.json"):
            observed.append(path.name)
            assert store.list() == []
        return count

    monkeypatch.setattr(Path, "write_bytes", observe_write)
    state = create_draft_project(store, *package, "Complete")
    assert set(observed) == {"original.gp", "original.wav", "partial-draft-ledger.json"}
    assert [p["id"] for p in store.list()] == [state["id"]]


def test_edit_undo_redo_and_cache_cleanup_preserve_evidence(store, package):
    state = create_draft_project(store, *package, "Phrase")
    identifier = state["id"]
    metadata = state["draft_evidence"]
    for kind in ("rename", "undo", "redo"):
        state = store.change(identifier, state["revision"], str(uuid4()), {"kind": kind},
                             lambda s: {**s, "name": "Edited"}, kind)
        assert state["draft_evidence"] == metadata
    clean_storage(store, CleanupRequest(action="cache"))
    folder = store.directory(identifier)
    assert (folder / WAV).read_bytes() == package[0]
    assert (folder / LEDGER).read_bytes() == package[2]
    assert evidence_status(store, identifier)["status"] == "available"


@pytest.mark.parametrize("relative", [WAV, GP, LEDGER])
def test_missing_or_changed_evidence_is_not_a_confirmed_empty_ledger(store, package, relative):
    state = create_draft_project(store, *package, "Phrase")
    identifier = state["id"]
    target = store.directory(identifier) / relative
    target.write_bytes(b"changed")
    assert evidence_status(store, identifier) == {
        "status": "unavailable", "provisional": True, "write_authority": False,
    }
    assert store.get(identifier)["score"] == state["score"]
    target.unlink()
    assert evidence_status(store, identifier)["status"] == "unavailable"
    assert store.get(identifier)["score"] == state["score"]


def test_ordinary_project_has_no_draft_evidence(store, package):
    state = store.create(import_gp(package[1]), package[1], "Ordinary", "ordinary.gp")
    assert "draft_evidence" not in state
    assert evidence_status(store, state["id"]) == {"status": "not_applicable", "write_authority": False}


def test_backup_restore_keeps_original_evidence_and_independent_identity(store, package, tmp_path):
    state = create_draft_project(store, *package, "Phrase")
    path = export_backup(store, state["id"], tmp_path / "draft.gtrproject")
    restored = restore_backup(store, path)
    assert restored["id"] != state["id"]
    assert restored["draft_evidence"] == state["draft_evidence"]
    folder = store.directory(restored["id"])
    for relative, data in zip((WAV, GP, LEDGER), package, strict=True):
        assert (folder / relative).read_bytes() == data
    assert evidence_status(store, restored["id"]) == evidence_status(store, state["id"])


@pytest.mark.parametrize("fault", ["missing", "changed"])
def test_restore_refuses_declared_evidence_even_with_updated_archive_manifest(store, package, tmp_path, fault):
    state = create_draft_project(store, *package, "Phrase")
    path = export_backup(store, state["id"], tmp_path / "good.gtrproject")
    bad = tmp_path / "bad.gtrproject"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(bad, "w") as target:
        manifest = json.loads(source.read("manifest.json"))
        for item in source.infolist():
            if item.filename == "manifest.json":
                continue
            data = source.read(item)
            if item.filename == LEDGER:
                if fault == "missing":
                    del manifest["files"][LEDGER]
                    continue
                data = b"{}"
                manifest["files"][LEDGER] = {"sha256": sha(data), "size": len(data)}
            target.writestr(item.filename, data)
        target.writestr("manifest.json", json.dumps(manifest))
    before = set(store.root.iterdir())
    with pytest.raises(ValueError):
        restore_backup(store, bad)
    assert set(store.root.iterdir()) == before
    assert store.get(state["id"]) == state


def test_rename_failure_preserves_existing_project(store, package, monkeypatch):
    existing = store.create(import_gp(package[1]), package[1], "Keep", "keep.gp")
    before = set(store.root.iterdir())
    reached = []

    def fail_rename(path, destination):
        assert (path / WAV).read_bytes() == package[0]
        assert (path / GP).read_bytes() == package[1]
        assert (path / LEDGER).read_bytes() == package[2]
        assert (path / "project.sqlite").is_file()
        assert not destination.exists()
        assert [p["id"] for p in store.list()] == [existing["id"]]
        reached.append(destination)
        raise OSError("injected rename failure")

    monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(OSError, match="injected rename failure"):
        create_draft_project(store, *package, "Broken")
    assert len(reached) == 1
    assert set(store.root.iterdir()) == before
    assert store.get(existing["id"]) == existing


def test_id_collision_never_overwrites_existing_project(store, package, monkeypatch):
    existing = store.create(import_gp(package[1]), package[1], "Keep", "keep.gp")
    folder = store.directory(existing["id"])
    before = set(store.root.iterdir())
    original = (folder / GP).read_bytes()
    monkeypatch.setattr("tab_refiner.project.uuid4", lambda: UUID(existing["id"]))
    with pytest.raises(Conflict):
        create_draft_project(store, *package, "Collision")
    assert set(store.root.iterdir()) == before
    assert (folder / GP).read_bytes() == original
    assert store.get(existing["id"]) == existing
    assert not (folder / "evidence").exists()


def test_sqlite_creation_failure_does_not_publish(store, package, monkeypatch):
    existing = store.create(import_gp(package[1]), package[1], "Keep", "keep.gp")
    before = set(store.root.iterdir())
    connect = sqlite3.connect
    reached = []

    def fail_staged_connect(database, *args, **kwargs):
        path = Path(database)
        if path.parent.parent.name.startswith(".draft-stage-"):
            assert (path.parent / GP).read_bytes() == package[1]
            reached.append(path)
            raise sqlite3.OperationalError("injected SQLite creation failure")
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", fail_staged_connect)
    with pytest.raises(sqlite3.OperationalError, match="injected SQLite creation failure"):
        create_draft_project(store, *package, "Broken")
    assert len(reached) == 1
    assert set(store.root.iterdir()) == before
    assert store.get(existing["id"]) == existing


def test_orphan_stage_is_neither_published_nor_deleted_on_reopen(store, package):
    stage = store.root / ".draft-stage-interrupted-fixture"
    isolated = Projects(stage)
    partial = isolated.create(import_gp(package[1]), package[1], "Interrupted", "draft.gp")
    original = isolated.directory(partial["id"]) / GP
    reopened = Projects(store.root)
    assert reopened.list() == []
    clean_storage(reopened, CleanupRequest(action="cache"))
    assert original.read_bytes() == package[1]
    assert reopened.list() == []


@pytest.mark.parametrize("fault", ["history_digest", "all_null", "all_list"])
def test_restore_rejects_malformed_or_inconsistent_history_origin(store, package, tmp_path, fault):
    state = create_draft_project(store, *package, "Phrase")
    path = export_backup(store, state["id"], tmp_path / "good.gtrproject")
    bad = tmp_path / "bad.gtrproject"
    dbfile = tmp_path / "changed.sqlite"
    with zipfile.ZipFile(path) as source:
        dbfile.write_bytes(source.read("project.sqlite"))
        manifest = json.loads(source.read("manifest.json"))
        with closing(sqlite3.connect(dbfile)) as db, db:
            for table in ("project", "history"):
                if fault == "history_digest" and table == "project":
                    continue
                record = json.loads(db.execute(f"SELECT state FROM {table}").fetchone()[0])
                if fault == "history_digest":
                    record["draft_evidence"]["ledger_sha256"] = "0" * 64
                else:
                    record["draft_evidence"] = None if fault == "all_null" else []
                db.execute(f"UPDATE {table} SET state=?", (json.dumps(record),))
        data = dbfile.read_bytes()
        manifest["files"]["project.sqlite"] = {"sha256": sha(data), "size": len(data)}
        with zipfile.ZipFile(bad, "w") as target:
            for item in source.infolist():
                if item.filename != "manifest.json":
                    target.writestr(item.filename, data if item.filename == "project.sqlite" else source.read(item))
            target.writestr("manifest.json", json.dumps(manifest))
    before = set(store.root.iterdir())
    with pytest.raises(ValueError):
        restore_backup(store, bad)
    assert set(store.root.iterdir()) == before
    assert store.get(state["id"]) == state


class PreviewClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_preview_is_bounded_summary_without_project_or_file_writes(store, package):
    previews = DraftPreviews(store, clock=PreviewClock())
    before = set(store.root.iterdir())
    result = previews.prepare(*package, "Phrase")
    identifier = result["preview_id"]
    assert str(UUID(identifier)) == identifier
    assert result == {
        "preview_id": identifier, "status": "prepared",
        "observations": 2, "retained": 1, "excluded": 1,
        "subdivision": 32, "recognizer": "short-window-yin-r1",
        "provisional": True, "write_authority": False,
    }
    assert set(store.root.iterdir()) == before and store.list() == []
    assert previews.status(identifier) == result


def test_preview_expiry_is_inclusive_and_releases_slot(store, package):
    clock = PreviewClock()
    previews = DraftPreviews(store, clock=clock)
    identifier = previews.prepare(*package, "Phrase")["preview_id"]
    clock.now += 899
    assert previews.status(identifier)["status"] == "prepared"
    clock.now += 1
    assert previews.status(identifier)["status"] == "unavailable"
    with pytest.raises(ValueError):
        previews.commit(identifier)
    assert store.list() == []
    assert previews.prepare(*package, "New")["preview_id"] != identifier


@pytest.mark.parametrize("index", [0, 1, 2])
def test_invalid_preview_does_not_replace_valid_prepared_package(store, package, index):
    previews = DraftPreviews(store)
    identifier = previews.prepare(*package, "Keep")["preview_id"]
    bad = list(package)
    bad[index] += b"altered"
    with pytest.raises(ValueError):
        previews.prepare(*bad, "Bad")
    assert previews.status(identifier)["status"] == "prepared"
    assert store.list() == []


def test_commit_and_reopen_replay_same_project_not_a_second_draft(store, package):
    previews = DraftPreviews(store)
    identifier = previews.prepare(*package, "Phrase")["preview_id"]
    expected = {"preview_id": identifier, "status": "committed", "project_id": identifier}
    assert previews.commit(identifier) == expected
    assert previews.commit(identifier) == expected
    assert [p["id"] for p in store.list()] == [identifier]
    folder = store.directory(identifier)
    for relative, data in zip((WAV, GP, LEDGER), package, strict=True):
        assert (folder / relative).read_bytes() == data
    restarted = DraftPreviews(Projects(store.root))
    assert restarted.status(identifier) == expected
    assert restarted.commit(identifier) == expected
    assert [p["id"] for p in store.list()] == [identifier]


def test_restart_cannot_commit_lost_unpublished_preview(store, package):
    identifier = DraftPreviews(store).prepare(*package, "Phrase")["preview_id"]
    restarted = DraftPreviews(Projects(store.root))
    assert restarted.status(identifier)["status"] == "unavailable"
    with pytest.raises(ValueError):
        restarted.commit(identifier)
    assert store.list() == []


def test_discard_and_wrong_identity_never_publish(store, package):
    previews = DraftPreviews(store)
    identifier = previews.prepare(*package, "Phrase")["preview_id"]
    wrong = str(uuid4())
    assert previews.status(wrong)["status"] == "unavailable"
    with pytest.raises(ValueError):
        previews.commit(wrong)
    previews.discard(identifier)
    assert previews.status(identifier)["status"] == "unavailable"
    with pytest.raises(ValueError):
        previews.commit(identifier)
    assert store.list() == []


def test_failed_rename_can_retry_only_same_prepared_identity(store, package, monkeypatch):
    previews = DraftPreviews(store)
    identifier = previews.prepare(*package, "Phrase")["preview_id"]
    rename = Path.rename

    def fail(path, destination):
        assert destination.name == identifier
        assert not destination.exists()
        raise OSError("injected prepublication failure")

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError, match="injected"):
        previews.commit(identifier)
    assert store.list() == []
    assert previews.status(identifier)["status"] == "prepared"
    monkeypatch.setattr(Path, "rename", rename)
    assert previews.commit(identifier)["project_id"] == identifier
    assert [p["id"] for p in store.list()] == [identifier]


def test_lost_response_after_rename_recovers_verified_receipt(store, package, monkeypatch):
    previews = DraftPreviews(store)
    identifier = previews.prepare(*package, "Phrase")["preview_id"]
    rename = Path.rename

    def publish_then_fail(path, destination):
        rename(path, destination)
        raise OSError("injected lost publication response")

    monkeypatch.setattr(Path, "rename", publish_then_fail)
    result = previews.commit(identifier)
    assert result == {"preview_id": identifier, "status": "committed", "project_id": identifier}
    assert [p["id"] for p in store.list()] == [identifier]
    assert DraftPreviews(Projects(store.root)).commit(identifier) == result


def test_concurrent_prepare_and_commit_cannot_replace_inflight_package(store, package, monkeypatch):
    previews = DraftPreviews(store)
    identifier = previews.prepare(*package, "Phrase")["preview_id"]
    rename = Path.rename
    reached, release = threading.Event(), threading.Event()

    def pause_rename(path, destination):
        reached.set()
        if not release.wait(10):
            raise RuntimeError("test did not release publication")
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", pause_rename)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(previews.commit, identifier)
        try:
            assert reached.wait(10)
            duplicate = pool.submit(previews.commit, identifier)
            replacement = pool.submit(previews.prepare, *package, "Other")
            with pytest.raises(Conflict):
                duplicate.result(timeout=5)
            with pytest.raises(Conflict):
                replacement.result(timeout=5)
        finally:
            release.set()
        assert first.result(timeout=10)["project_id"] == identifier
    assert [p["id"] for p in store.list()] == [identifier]


def test_restored_copy_is_not_a_publication_receipt(store, package, tmp_path):
    previews = DraftPreviews(store)
    identifier = previews.prepare(*package, "Phrase")["preview_id"]
    previews.commit(identifier)
    archive = export_backup(store, identifier, tmp_path / "draft.gtrproject")
    restored = restore_backup(store, archive)
    restarted = DraftPreviews(Projects(store.root))
    assert restarted.status(restored["id"])["status"] == "unavailable"
    with pytest.raises(ValueError):
        restarted.commit(restored["id"])
    assert {p["id"] for p in store.list()} == {identifier, restored["id"]}


@pytest.fixture(scope="module")
def review_package(package):
    tuning = [64, 59, 55, 50, 45, 40]
    # Deliberately synthetic observations: a/b collide, a is shortened by c,
    # c has uncertain pitch, d is unplayable, e needs no special review.
    rows = [
        {"id": identity, "midi": midi, "onset_us": start, "offset_us": end,
         "periodicity": periodicity, "spread_cents": spread, "frames": 15,
         "alternatives": alternatives}
        for identity, midi, start, end, periodicity, spread, alternatives in [
            ("a", 64, 0, 250000, .99, 10., []),
            ("b", 65, 1000, 80000, .94, 20., []),
            ("c", 67, 125000, 250000, .95, 20., [66]),
            ("d", 35, 375000, 437500, .99, 10., []),
            ("e", 69, 500000, 625000, .99, 10., []),
        ]
    ]
    report = partial_grid(candidates(rows, tuning, 24, 0), tuning, 24, 0, 120, 0)
    gp = base64.b64decode(render_gp(report["grid"])["data"], validate=True)
    wav = package[0]
    return wav, gp, encode_ledger(report, wav, gp)


def test_initial_review_queue_prioritizes_excluded_and_preserves_exact_source_evidence(store, review_package):
    initial = create_draft_project(store, *review_package, "Review")
    identifier = initial["id"]
    folder = store.directory(identifier)
    app = create_app(store.root)
    url = "/api/v1/projects/" + identifier + "/research/initial-review"
    with TestClient(app, base_url="http://127.0.0.1:8765",
                    headers={"Authorization": f"Bearer {app.state.token}"}) as client:
        response = client.get(url + "?offset=0&limit=2")
        assert response.status_code == 200, response.text
        first = response.json()
        assert first == {
            "status": "available", "scope": "initial_draft",
            "provisional": True, "write_authority": False,
            "observations": 5, "retained": 3, "excluded": 2,
            "review_items": 4, "offset": 0, "next_offset": 2,
            "items": [
                {"source_id": "b", "onset_us": 1000, "offset_us": 80000,
                 "measured_midi": 65, "measured_alternatives": [],
                 "disposition": "excluded", "reasons": ["attack_collision"],
                 "retained_source_id": "a"},
                {"source_id": "d", "onset_us": 375000, "offset_us": 437500,
                 "measured_midi": 35, "measured_alternatives": [],
                 "disposition": "excluded", "reasons": ["unplayable_pitch"],
                 "retained_source_id": None},
            ],
        }
        second = client.get(url + "?offset=2&limit=2").json()
        assert second == {
            **{k: v for k, v in first.items() if k not in ("items", "offset", "next_offset")},
            "offset": 2, "next_offset": None,
            "items": [
                {"source_id": "a", "onset_us": 0, "offset_us": 250000,
                 "measured_midi": 64, "measured_alternatives": [],
                 "disposition": "retained", "reasons": ["duration_shortened"],
                 "retained_source_id": None},
                {"source_id": "c", "onset_us": 125000, "offset_us": 250000,
                 "measured_midi": 67, "measured_alternatives": [66],
                 "disposition": "retained", "reasons": ["uncertain_observation"],
                 "retained_source_id": None},
            ],
        }
        assert client.get(url + "?offset=0&limit=2").json() == first
        all_items = client.get(url).json()
        assert all_items["items"] == first["items"] + second["items"]
        assert all_items["next_offset"] is None
        assert store.get(identifier) == initial
        assert store.jobs(identifier) == []
        assert tuple((folder / name).read_bytes() for name in (WAV, GP, LEDGER)) == review_package
        # Initial observations remain historical, not links to current event IDs.
        edited = store.change(identifier, 0, str(uuid4()), {"kind": "rename"},
                              lambda state: {**state, "name": "Edited"}, "Rename")
        assert client.get(url).json() == all_items
        assert store.get(identifier) == edited
        assert client.get(url + "?offset=4").json()["items"] == []
        for query in ("?limit=0", "?limit=101", "?offset=-1", "?offset=2401"):
            assert client.get(url + query).status_code == 422


def test_initial_review_distinguishes_unavailable_evidence_from_empty_review(store, package):
    state = create_draft_project(store, *package, "Broken evidence")
    identifier = state["id"]
    app = create_app(store.root)
    url = "/api/v1/projects/" + identifier + "/research/initial-review"
    with TestClient(app, base_url="http://127.0.0.1:8765",
                    headers={"Authorization": f"Bearer {app.state.token}"}) as client:
        assert client.get(url).status_code == 200
        (store.directory(identifier) / LEDGER).write_bytes(b"damaged")
        response = client.get(url)
        assert response.status_code == 200, response.text
        assert response.json() == {
            "status": "unavailable", "scope": "initial_draft",
            "provisional": True, "write_authority": False,
        }
        assert store.get(identifier) == state
        assert store.jobs(identifier) == []


def test_initial_review_is_session_bound_and_not_applicable_to_ordinary_score(store, package):
    state = store.create(import_gp(package[1]), package[1], "Ordinary", "ordinary.gp")
    identifier = state["id"]
    app = create_app(store.root)
    url = "/api/v1/projects/" + identifier + "/research/initial-review"
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.get(url).status_code == 401
        auth = {"Authorization": f"Bearer {app.state.token}"}
        assert client.get(url, headers={**auth, "Origin": "https://example.com"}).status_code == 403
        response = client.get(url, headers=auth)
        assert response.status_code == 200, response.text
        assert response.json() == {"status": "not_applicable", "write_authority": False}
        assert store.get(identifier) == state


def _decision_command(state, source_id, decision, **extra):
    return {
        "kind": "initial_review_decision", "expected_revision": state["revision"],
        "idempotency_key": str(uuid4()),
        "payload": {"source_id": source_id, "decision": decision,
                    "ledger_sha256": state["draft_evidence"]["ledger_sha256"], **extra},
    }


def test_review_decisions_are_explicit_reversible_and_not_score_confirmation(store, review_package, tmp_path):
    initial = create_draft_project(store, *review_package, "Review decisions")
    identifier = initial["id"]
    url = "/api/v1/projects/" + identifier
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765",
                    headers={"Authorization": f"Bearer {app.state.token}"}) as client:
        historical = client.get(url + "/research/initial-review").json()
        assert historical["review_items"] == 4
        request = _decision_command(initial, "b", "reviewed")
        result = client.post(url + "/commands", json=request)
        assert result.status_code == 200, result.text
        marked = store.get(identifier)
        expected = {
            "schema": "initial-review-decisions-a7.v1",
            "ledger_sha256": initial["draft_evidence"]["ledger_sha256"],
            "items": {"b": "reviewed"},
        }
        assert marked["initial_review_decisions"] == expected
        assert marked["revision"] == initial["revision"] + 1
        assert marked["can_undo"]
        assert {k: v for k, v in marked.items() if k not in (
            "initial_review_decisions", "revision", "can_undo", "can_redo"
        )} == {k: v for k, v in initial.items() if k not in ("revision", "can_undo", "can_redo")}
        assert client.post(url + "/commands", json=request).status_code == 200
        assert store.get(identifier) == marked
        deferred = client.post(url + "/commands", json=_decision_command(marked, "d", "deferred"))
        assert deferred.status_code == 200, deferred.text
        state = store.get(identifier)
        assert state["initial_review_decisions"] == {**expected, "items": {"b": "reviewed", "d": "deferred"}}
        for kind, items in (("undo", {"b": "reviewed"}), ("redo", {"b": "reviewed", "d": "deferred"})):
            response = client.post(url + "/commands", json={
                "kind": kind, "expected_revision": state["revision"],
                "idempotency_key": str(uuid4()), "payload": {},
            })
            assert response.status_code == 200, response.text
            state = store.get(identifier)
            assert state["initial_review_decisions"]["items"] == items
            assert state["score"] == initial["score"]
        assert client.get(url + "/research/initial-review").json() == historical
        assert store.jobs(identifier) == []
        assert Projects(store.root).get(identifier) == state
        folder = store.directory(identifier)
        assert tuple((folder / name).read_bytes() for name in (WAV, GP, LEDGER)) == review_package
        backup = export_backup(store, identifier, tmp_path / "decisions.gtrproject")
        restored = restore_backup(store, backup)
        assert restored["id"] != identifier
        assert restored["initial_review_decisions"] == state["initial_review_decisions"]
        assert restored["score"] == initial["score"]
        assert restored["draft_evidence"] == initial["draft_evidence"]


def test_review_decisions_refuse_nonqueued_stale_or_unverified_evidence(store, review_package):
    initial = create_draft_project(store, *review_package, "Review decisions")
    identifier = initial["id"]
    app = create_app(store.root)
    url = "/api/v1/projects/" + identifier + "/commands"
    auth = {"Authorization": f"Bearer {app.state.token}"}
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        valid = _decision_command(initial, "b", "reviewed")
        assert client.post(url, json=valid).status_code == 401
        assert client.post(url, json=valid, headers={**auth, "Origin": "https://example.com"}).status_code == 403
        for request in (
            _decision_command(initial, "e", "reviewed"),
            _decision_command(initial, "missing", "reviewed"),
            _decision_command(initial, "b", "confirmed"),
            _decision_command(initial, "b", True),
            _decision_command(initial, "b", "reviewed", ledger_sha256="0" * 64),
            _decision_command(initial, "b", "reviewed", fret=7),
        ):
            response = client.post(url, json=request, headers=auth)
            assert response.status_code == 422, response.text
            assert store.get(identifier) == initial
        changed = store.change(identifier, 0, str(uuid4()), {"kind": "name"},
                               lambda s: {**s, "name": "Edited"}, "Rename")
        assert client.post(url, json=valid, headers=auth).status_code == 409
        assert store.get(identifier) == changed
        (store.directory(identifier) / LEDGER).write_bytes(b"damaged")
        response = client.post(url, json=_decision_command(changed, "b", "reviewed"), headers=auth)
        assert response.status_code == 422, response.text
        assert store.get(identifier) == changed
        assert store.jobs(identifier) == []


@pytest.mark.parametrize("fault", ["foreign_source", "ordinary_source", "wrong_ledger", "invalid_decision", "history_only"])
def test_restore_refuses_invalid_review_decisions_even_with_matching_manifest(
    store, review_package, tmp_path, fault
):
    initial = create_draft_project(store, *review_package, "Restore decisions")
    identifier = initial["id"]
    metadata = {
        "schema": "initial-review-decisions-a7.v1",
        "ledger_sha256": initial["draft_evidence"]["ledger_sha256"],
        "items": {"b": "reviewed"},
    }
    # Seed a valid state through the trusted internal transaction, independently
    # of the new command implementation. Only the archive is subsequently altered.
    state = store.change(identifier, initial["revision"], str(uuid4()),
                         {"kind": "fixture"}, lambda s: {**s, "initial_review_decisions": metadata}, "Fixture")
    archive = export_backup(store, identifier, tmp_path / "valid.gtrproject")
    restored = restore_backup(store, archive)
    assert restored["initial_review_decisions"] == metadata
    bad = tmp_path / "tampered.gtrproject"
    dbfile = tmp_path / "tampered.sqlite"
    with zipfile.ZipFile(archive) as source:
        manifest = json.loads(source.read("manifest.json"))
        dbfile.write_bytes(source.read("project.sqlite"))
        with closing(sqlite3.connect(dbfile)) as db, db:
            for table in ("project", "history"):
                if fault == "history_only" and table == "project":
                    continue
                key = "id" if table == "project" else "ordinal"
                for row_id, encoded in db.execute(f"SELECT {key},state FROM {table}").fetchall():
                    record = json.loads(encoded)
                    if "initial_review_decisions" not in record:
                        continue
                    decisions = record["initial_review_decisions"]
                    if fault == "wrong_ledger":
                        decisions["ledger_sha256"] = "0" * 64
                    elif fault == "invalid_decision":
                        decisions["items"]["b"] = True
                    elif fault == "ordinary_source":
                        decisions["items"]["e"] = "reviewed"
                    else:
                        decisions["items"]["foreign"] = "reviewed"
                    db.execute(f"UPDATE {table} SET state=? WHERE {key}=?", (json.dumps(record), row_id))
        data = dbfile.read_bytes()
        manifest["files"]["project.sqlite"] = {"size": len(data), "sha256": sha(data)}
        with zipfile.ZipFile(bad, "w") as target:
            for item in source.infolist():
                if item.filename != "manifest.json":
                    target.writestr(item.filename, data if item.filename == "project.sqlite" else source.read(item))
            target.writestr("manifest.json", json.dumps(manifest))
    before = set(store.root.iterdir())
    with pytest.raises(ValueError):
        restore_backup(store, bad)
    assert set(store.root.iterdir()) == before
    assert store.get(identifier) == state


def test_ordinary_project_cannot_receive_initial_review_decisions(store, package):
    state = store.create(import_gp(package[1]), package[1], "Ordinary", "ordinary.gp")
    identifier = state["id"]
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765",
                    headers={"Authorization": f"Bearer {app.state.token}"}) as client:
        response = client.post("/api/v1/projects/" + identifier + "/commands", json={
            "kind": "initial_review_decision", "expected_revision": state["revision"],
            "idempotency_key": str(uuid4()),
            "payload": {"source_id": "b", "decision": "reviewed", "ledger_sha256": sha(package[2])},
        })
        assert response.status_code == 422, response.text
    assert store.get(identifier) == state
    assert store.jobs(identifier) == []
