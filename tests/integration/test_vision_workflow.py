import json
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from scripts.vision_fixture import create_fixture
from tab_refiner.api import Command, apply_command, create_app
from tab_refiner.gp import ROOT, import_gp
from tab_refiner.media import Cancelled, prepare_media
from tab_refiner.project import Projects
from tab_refiner.vision import (
    TrackingConfig,
    export_vision_reports,
    load_tracking,
    run_tracking,
    save_calibration,
    vision_fingerprint,
)


@pytest.fixture
def video_project(tmp_path):
    store = Projects(tmp_path / "projects")
    gp = (ROOT / "tests/fixtures/stage0/reference.gp").read_bytes()
    state = store.create(import_gp(gp), gp, "Geometry test", "reference.gp")
    asset_id = str(uuid4())
    folder = store.directory(state["id"]) / "assets" / asset_id
    folder.mkdir()
    source = folder / "source.mp4"
    truth = create_fixture(source)
    meta = prepare_media(source, folder, Event(), lambda *args: None)
    asset = {**meta, "id": asset_id, "source_file": "source.mp4", "name": "board.mp4", "status": "ready"}
    state = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "import"},
        lambda s: {**s, "assets": [asset], "range": {"start_us": 0, "end_us": 3500000}},
        "Import",
    )
    for payload in truth["calibrations"]:
        payload["asset_id"] = asset_id
        state = store.change(
            state["id"],
            state["revision"],
            str(uuid4()),
            {"kind": "calibration", "payload": payload},
            lambda s, p=payload: save_calibration(s, p),
            "Calibration",
        )
    return store, state, asset, truth


def run(store, state, asset, cancel=None, start=0, end=3500000):
    return run_tracking(
        store,
        state,
        asset["id"],
        TrackingConfig(),
        start,
        end,
        str(uuid4()),
        cancel or Event(),
        lambda *args: None,
    )


def test_tracking_cache_loss_recovery_time_and_non_mutating_result(video_project, monkeypatch):
    store, state, asset, _truth = video_project
    result = run(store, state, asset)
    assert store.get(state["id"])["revision"] == state["revision"]
    assert all(
        not f["valid"] and f["visual_weight"] == 0 and f["matrix"] is None
        for f in result["frames"]
        if 1500000 <= f["source_pts_us"] < 2000000
    )
    assert any(f["valid"] for f in result["frames"] if f["source_pts_us"] > 2000000)
    assert all(f["time_us"] == f["source_pts_us"] for f in result["frames"])
    assert run(store, state, asset)["cache_hit"]
    asset.update(scale=0.5, offset_us=100000)
    state["assets"][0].update(scale=0.5, offset_us=100000)
    transformed = run(store, state, asset, end=1850000)
    assert all(f["time_us"] == round(f["source_pts_us"] * 0.5 + 100000) for f in transformed["frames"])
    assert not transformed["cache_hit"]
    directory = store.directory(state["id"])
    assert not load_tracking(directory, transformed["id"], state)["stale"]
    monkeypatch.setattr("tab_refiner.vision.ALGORITHM", "future-geometry-validation")
    assert load_tracking(directory, transformed["id"], state)["stale"]
    assert not run(store, state, asset, end=1850000)["cache_hit"]


def test_tracking_counts_preroll_progress_and_exclusive_end(video_project):
    store, state, asset, _ = video_project
    with pytest.raises(ValueError, match="не пересекает видео"):
        run(store, state, asset, start=4000000, end=5000000)
    progress = []
    result = run_tracking(
        store,
        state,
        asset["id"],
        TrackingConfig(),
        1125000,
        2000000,
        str(uuid4()),
        Event(),
        lambda *args: progress.append(args),
    )
    summary = result["summary"]
    assert summary["source_frames"] == 70
    assert summary["source_frames_in_range"] == 17
    assert result["processed_frames"] > summary["frames"]
    assert all(1125000 <= f["time_us"] < 2000000 for f in result["frames"])
    assert result["frames"][-1]["source_pts_us"] == 1950000
    measured = sum(f["valid_until_us"] - f["time_us"] for f in result["frames"] if f["valid"])
    assert summary["valid_duration_us"] == measured
    assert summary["time_coverage"] == measured / 875000
    events = [p for p in progress if p[0] == "tracking"]
    assert events[0][2] == 0
    assert events[-1][2] == events[-1][3] == result["processed_frames"]
    assert [p[2] for p in events] == sorted(p[2] for p in events)
    progress.clear()
    cached = run_tracking(
        store,
        state,
        asset["id"],
        TrackingConfig(),
        1125000,
        2000000,
        str(uuid4()),
        Event(),
        lambda *args: progress.append(args),
    )
    assert cached["cache_hit"] and cached["summary"] == summary
    assert any(p[0] == "cache" for p in progress)


def test_tracking_does_not_bridge_gaps_or_extend_before_first_pts(video_project):
    store, state, asset, _ = video_project
    asset.update(frames_us=[0, 1000000, 2000000, 3450000], offset_us=13600)
    state["assets"][0].update(asset)
    result = run(store, state, asset, end=4000000)
    first = result["frames"][0]
    assert first["valid"] and first["time_us"] == 13600
    assert first["valid_until_us"] == 163600
    lost = result["frames"][1]
    assert not lost["valid"] and lost["matrix"] is None and lost["visual_weight"] == 0
    assert result["frames"][2]["valid"]  # recovery only at the exact second key
    assert all(f["valid_until_us"] - f["time_us"] <= 150000 for f in result["frames"])
    assert result["summary"]["valid_duration_us"] == 300000
    assert result["summary"]["time_coverage"] == 0.075


def test_calibration_history_invalid_pts_and_stale_export(video_project):
    store, state, asset, _ = video_project
    result = run(store, state, asset)
    directory = store.directory(state["id"])
    bad = dict(state["vision"]["calibrations"][0])
    bad["source_pts_us"] = 123456
    with pytest.raises(ValueError, match="PTS"):
        save_calibration(json.loads(json.dumps(state)), bad)
    bad = dict(state["vision"]["calibrations"][0])
    bad["string_count"] = 4
    with pytest.raises(ValueError):
        save_calibration(json.loads(json.dumps(state)), bad)
    before = vision_fingerprint(state, asset["id"])
    note_id = next(iter(state["event_ids"].values()))
    cmd = Command(
        expected_revision=state["revision"],
        idempotency_key=str(uuid4()),
        kind="note",
        payload={"id": note_id, "patch": {"fret": 3}},
    )
    changed = store.change(
        state["id"],
        state["revision"],
        cmd.idempotency_key,
        cmd.model_dump(),
        lambda s: apply_command(s, cmd),
        "Note",
    )
    assert vision_fingerprint(changed, asset["id"]) == before
    assert not load_tracking(directory, result["id"], changed)["stale"]
    changed = store.change(
        state["id"],
        changed["revision"],
        str(uuid4()),
        {"kind": "remove"},
        lambda s: save_calibration(s, {"remove_id": s["vision"]["calibrations"][0]["id"]}),
        "Remove",
    )
    assert load_tracking(directory, result["id"], changed)["stale"]
    restored = store.change(
        state["id"], changed["revision"], str(uuid4()), {"kind": "undo"}, lambda s: s, "Undo"
    )
    assert not load_tracking(directory, result["id"], restored)["stale"]
    assert Projects(store.root).get(state["id"])["vision"] == restored["vision"]
    restored["assets"] = []
    assert export_vision_reports(directory, restored)[0]["stale"]


def test_changed_source_and_cancel_do_not_write_results(video_project):
    store, state, asset, _ = video_project
    event = Event()
    event.set()
    with pytest.raises(Cancelled):
        run(store, state, asset, event)
    source = store.directory(state["id"]) / "assets" / asset["id"] / asset["source_file"]
    previous = run(store, state, asset)
    directory = store.directory(state["id"])
    source.write_bytes(source.read_bytes() + b"changed")
    assert load_tracking(directory, previous["id"], state)["stale"]
    with pytest.raises(ValueError, match="изменилось"):
        run(store, state, asset)
    assert len(list((store.directory(state["id"]) / "vision-tracks").glob("*.json"))) == 1


def test_tracking_api_retry_and_cli_reports(video_project, capsys, tmp_path):
    import time

    from tab_refiner.cli import main

    store, state, asset, _ = video_project
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        client.headers.update(
            {"Authorization": f"Bearer {app.state.token}", "Origin": "http://127.0.0.1:8765"}
        )
        body = {
            "asset_id": asset["id"],
            "expected_revision": state["revision"],
            "idempotency_key": str(uuid4()),
        }
        response = client.post(f"/api/v1/projects/{state['id']}/vision/track", json=body)
        assert response.status_code == 200, response.text
        job = response.json()
        assert (
            client.post(f"/api/v1/projects/{state['id']}/vision/track", json=body).json()["id"] == job["id"]
        )
        assert (
            client.post(
                f"/api/v1/projects/{state['id']}/vision/track", json={**body, "end_us": 1000000}
            ).status_code
            == 409
        )
        for _ in range(300):
            finished = next(j for j in store.jobs(state["id"]) if j["id"] == job["id"])
            if finished["status"] not in ("queued", "running"):
                break
            time.sleep(0.05)
        assert finished["status"] == "completed", finished
        assert not finished["cache_hit"] and finished["completed_units"] == finished["total_units"]
        cached_job = client.post(
            f"/api/v1/projects/{state['id']}/vision/track",
            json={**body, "idempotency_key": str(uuid4())},
        ).json()
        for _ in range(300):
            cached_job = next(j for j in store.jobs(state["id"]) if j["id"] == cached_job["id"])
            if cached_job["status"] not in ("queued", "running"):
                break
            time.sleep(0.05)
        assert cached_job["status"] == "completed" and cached_job["cache_hit"]
        assert "использован кэш" in cached_job["message"]
        assert cached_job["completed_units"] == cached_job["total_units"] == 1
        assert (
            client.get(f"/api/v1/projects/{state['id']}/vision/tracks/{job['id']}").json()["summary"][
                "lost_frames"
            ]
            > 0
        )
        exported = client.post(f"/api/v1/projects/{state['id']}/export/json?revision={state['revision']}")
        assert {r["id"] for r in exported.json()["tracking_reports"]} == {job["id"], cached_job["id"]}
    directory = store.directory(state["id"])
    assert main(["track", str(directory), "--asset", asset["id"], "--range", "0:3.5"]) == 0
    tracked = json.loads(capsys.readouterr().out)
    assert main(["inspect", str(directory), "--tracking", tracked["tracking_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["cache_hit"]
    c = state["vision"]["calibrations"][0]
    c["mirrored"] = True
    payload = tmp_path / "key.json"
    payload.write_text(json.dumps(c))
    assert main(["calibrate", str(directory), "--input", str(payload)]) == 0
    assert store.get(state["id"])["vision"]["calibrations"][0]["mirrored"]


def test_cancel_running_tracking_and_recover_interrupted_job(video_project, monkeypatch):
    import threading
    import time

    import tab_refiner.vision as module

    store, state, asset, _ = video_project
    started = threading.Event()

    def wait_for_cancel(*args):
        cancel = args[-2]
        started.set()
        assert cancel.wait(2), "Cancellation was not delivered within two seconds"
        module.check_cancel(cancel)

    monkeypatch.setattr(module, "run_tracking", wait_for_cancel)
    monkeypatch.setattr(
        "tab_refiner.worker.execute", lambda fn, args, cancel, progress: fn(*args, cancel, progress)
    )
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        client.headers.update(
            {"Authorization": f"Bearer {app.state.token}", "Origin": "http://127.0.0.1:8765"}
        )
        job = client.post(
            f"/api/v1/projects/{state['id']}/vision/track",
            json={
                "asset_id": asset["id"],
                "expected_revision": state["revision"],
                "idempotency_key": str(uuid4()),
            },
        ).json()
        assert started.wait(3)
        assert client.post(f"/api/v1/projects/{state['id']}/jobs/{job['id']}/cancel").status_code == 200
        for _ in range(100):
            finished = next(j for j in store.jobs(state["id"]) if j["id"] == job["id"])
            if finished["status"] == "cancelled":
                break
            time.sleep(0.01)
        assert finished["status"] == "cancelled"
        assert store.get(state["id"])["vision"] == state["vision"]
    store.put_job(state["id"], {**job, "status": "running"})
    store.recover_jobs()
    recovered = next(j for j in store.jobs(state["id"]) if j["id"] == job["id"])
    assert recovered["status"] == "interrupted" and "Повторите запуск" in recovered["message"]
