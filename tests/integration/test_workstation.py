import hashlib
import io
import json
import threading
import zipfile
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tab_refiner.api import create_app
from tab_refiner.gp import ROOT, import_gp, validate_gp
from tab_refiner.project import Projects

ORIGIN = "http://127.0.0.1:8765"
SOURCE = ROOT / "tests/fixtures/stage0/reference.gp"


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "projects")
    with TestClient(app, base_url=ORIGIN) as client:
        client.headers.update({"Authorization": f"Bearer {app.state.token}", "Origin": ORIGIN})
        yield client


def create(client):
    response = client.post("/api/v1/projects", files={"file": ("черновик.gp", SOURCE.read_bytes())})
    assert response.status_code == 200, response.text
    return response.json()


def command(client, p, kind, payload=None, key=None):
    return client.post(
        f"/api/v1/projects/{p['id']}/commands",
        json={
            "expected_revision": p["revision"],
            "idempotency_key": key or str(uuid4()),
            "kind": kind,
            "payload": payload or {},
        },
    )


def test_edit_undo_redo_reopen_export_preserves_other_tracks_and_source(client):
    p = create(client)
    original = p["score"]["score_json"]
    event_id = p["events"][0]["id"]
    old_other = [e for e in p["events"] if e["track"] == 1]
    p = command(client, p, "note", {"id": event_id, "patch": {"fret": 3, "locked_fields": ["fret"]}}).json()
    assert p["events"][0]["base_midi"] == 69
    assert p["events"][0]["locked_fields"] == ["fret"]
    assert [e for e in p["events"] if e["track"] == 1] == old_other
    p = command(client, p, "undo").json()
    assert p["events"][0]["fret"] == 0
    p = command(client, p, "redo").json()
    assert p["events"][0]["fret"] == 3
    reopened = Projects(client.app.state.projects.root).get(p["id"])
    assert reopened["revision"] == p["revision"]
    assert reopened["event_ids"] == p["event_ids"]
    path = client.app.state.projects.directory(p["id"])
    assert (
        hashlib.sha256((path / "original.gp").read_bytes()).digest()
        == hashlib.sha256(SOURCE.read_bytes()).digest()
    )
    result = client.post(f"/api/v1/projects/{p['id']}/export/gp?revision={p['revision']}")
    assert result.status_code == 200, result.text
    exported = import_gp(result.content)
    assert exported["events"][0]["fret"] == 3
    assert [e for e in exported["events"] if e["track"] == 1] == [
        e for e in json.loads(json.dumps(import_gp(SOURCE.read_bytes())))["events"] if e["track"] == 1
    ]
    for kind, signature in [("midi", b"MThd"), ("json", b"{")]:
        response = client.post(f"/api/v1/projects/{p['id']}/export/{kind}?revision={p['revision']}")
        assert response.status_code == 200
        assert response.content.startswith(signature)
    assert client.get(f"/api/v1/projects/{p['id']}/original-score").json()["score_json"] == original


def test_retries_conflicting_revisions_and_redo_branch_are_transactional(client):
    p = create(client)
    payload = {"id": p["events"][0]["id"], "patch": {"fret": 3}}
    result = command(client, p, "note", payload, "same-request-key")
    assert result.status_code == 200
    changed = result.json()
    retry = command(client, p, "note", payload, "same-request-key")
    assert retry.json()["revision"] == changed["revision"]
    assert command(client, p, "note", payload).status_code == 409
    assert (
        command(client, p, "note", {**payload, "patch": {"fret": 4}}, "same-request-key").status_code == 409
    )
    undone = command(client, changed, "undo").json()
    branched = command(client, undone, "note", {**payload, "patch": {"fret": 5}}).json()
    assert not branched["can_redo"]
    assert command(client, branched, "redo").status_code == 409


def test_bad_rhythm_is_visible_and_blocks_export_without_losing_notes(client):
    p = create(client)
    count = len(p["events"])
    p = command(client, p, "note", {"id": p["events"][0]["id"], "patch": {"duration": 2}}).json()
    assert len(p["events"]) == count
    assert p["score"]["diagnostics"][0]["bar"] == 0
    assert client.post(f"/api/v1/projects/{p['id']}/export/gp?revision={p['revision']}").status_code == 422


def test_sync_and_locks_survive_history_and_ties_edit_as_one_pitch(client):
    p = create(client)
    anchors = [
        {"beat": {"num": 0, "den": 1}, "time_us": 1_000_000},
        {"beat": {"num": 4, "den": 1}, "time_us": 4_000_000},
    ]
    p = command(client, p, "sync", {"anchors": anchors}).json()
    assert p["events"][1]["onset_us"] == 1_750_000
    tied = next(e for e in p["events"] if e["tie_origin"])
    p = command(client, p, "note", {"id": tied["id"], "patch": {"fret": 6}}).json()
    tied = next(e for e in p["events"] if e["id"] == tied["id"])
    origin = next(e for e in p["events"] if e["id"] == tied["tie_origin"])
    assert origin["fret"] == tied["fret"] == 6
    bad = command(
        client, p, "sync", {"anchors": [anchors[0], {"beat": {"num": 0, "den": 1}, "time_us": 2_000_000}]}
    )
    assert bad.status_code == 422
    assert client.get(f"/api/v1/projects/{p['id']}").json()["anchors"] == anchors


def test_complex_bend_is_preserved_in_project_and_blocked_on_gp_export(client):
    p = create(client)
    points = [{"position": i / 5, "cents": cents} for i, cents in enumerate([0, 100, 200, 100, 200, 0])]
    p = command(client, p, "note", {"id": p["events"][0]["id"], "patch": {"bend_points": points}}).json()
    assert len(p["events"][0]["bend_points"]) == 6
    response = client.post(f"/api/v1/projects/{p['id']}/export/gp?revision={p['revision']}")
    assert response.status_code == 422
    assert "export changes" in response.json()["detail"]


def test_local_auth_origin_host_and_path_boundaries(client):
    p = create(client)
    assert client.get("/api/v1/projects", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/v1/example", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/v1/projects", headers={"Authorization": "bad"}).status_code == 401
    assert (
        client.post(
            f"/api/v1/projects/{p['id']}/media/local", json={"relative_path": "../package.json"}
        ).status_code
        == 404
    )
    assert client.get("/api/v1/projects/not-a-uuid").status_code == 404
    assert client.post(f"/api/v1/projects/{p['id']}/export/gp?revision=999").status_code == 409


def test_zip_traversal_and_corrupt_input_are_rejected_before_node():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("../../outside", "x")
    with pytest.raises(ValueError, match="Небезопасный"):
        validate_gp(data.getvalue())
    with pytest.raises(ValueError):
        import_gp(b"not a score")


def test_media_completion_updates_redo_history_without_reverting_edits(client):
    p = create(client)
    store = client.app.state.projects
    asset = {"id": "example-asset", "status": "preparing"}
    p = store.change(
        p["id"], p["revision"], str(uuid4()), {"kind": "import"}, lambda s: {**s, "assets": [asset]}, "Импорт"
    )
    p = command(client, p, "note", {"id": p["event_ids"]["0/0/0/0/0/0"], "patch": {"fret": 3}}).json()

    def attach(s):
        s["assets"][0]["status"] = "ready"
        return s

    p = store.change(
        p["id"], None, str(uuid4()), {"kind": "media_ready", "id": asset["id"]}, attach, "Готово"
    )
    p = command(client, p, "undo").json()
    assert p["assets"][0]["status"] == "ready"
    assert p["events"][0]["fret"] == 0
    p = command(client, p, "redo").json()
    assert p["events"][0]["fret"] == 3


def test_interrupted_job_is_reported_on_restart(client):
    p = create(client)
    store = client.app.state.projects
    store.put_job(p["id"], {"id": "interrupted", "status": "running"})
    store.recover_jobs()
    assert store.jobs(p["id"])[0]["status"] == "interrupted"


def test_media_job_keeps_manual_range_alignment_and_notes(client, monkeypatch):
    from tab_refiner.api import MediaJobs

    p = create(client)
    store = client.app.state.projects
    asset = {"id": "test-asset", "status": "preparing", "offset_us": 0, "scale": 1.0}
    p = store.change(
        p["id"], p["revision"], str(uuid4()), {"kind": "import"}, lambda s: {**s, "assets": [asset]}, "Импорт"
    )
    p = command(client, p, "range", {"start_us": 250000, "end_us": 750000}).json()
    p = command(client, p, "asset_alignment", {"id": asset["id"], "offset_us": 125000, "scale": 1.02}).json()
    p = command(client, p, "note", {"id": p["events"][0]["id"], "patch": {"fret": 3}}).json()
    monkeypatch.setattr(
        "tab_refiner.api.prepare_media",
        lambda *args: {
            "duration_us": 1000000,
            "offset_us": 0,
            "scale": 1.0,
        },
    )
    jobs: MediaJobs = client.app.state.jobs
    job = {"id": "ready-job", "project_id": p["id"], "asset_id": asset["id"]}
    jobs.run(job, SOURCE, threading.Event())
    final = store.get(p["id"])
    assert job["status"] == "completed"
    assert final["range"] == {"start_us": 250000, "end_us": 750000}
    assert final["assets"][0]["offset_us"] == 125000
    assert final["assets"][0]["scale"] == 1.02
    assert final["score"]["events"][0]["fret"] == 3


def test_instrument_rejects_notes_outside_midi_range(client):
    p = create(client)
    response = command(client, p, "instrument", {"capo": 24, "tuning": [100] * 6, "fret_count": 36})
    assert response.status_code == 422
    assert client.get(f"/api/v1/projects/{p['id']}").json()["revision"] == p["revision"]
