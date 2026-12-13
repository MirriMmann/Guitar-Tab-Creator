import json
import shutil
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tab_refiner.analysis import load_analysis, review_proposal, run_analysis
from tab_refiner.api import Command, apply_command, create_app
from tab_refiner.audio import AudioConfig
from tab_refiner.cli import main
from tab_refiner.fusion import AnalysisConfig, motion_experiment, save_hand_range
from tab_refiner.project import Conflict
from tab_refiner.vision import TrackingConfig, run_tracking

pytest_plugins = ["test_analysis", "test_vision_workflow"]


@pytest.fixture
def fusion_project(audio_project, video_project):
    store, state, audio = audio_project
    vs, vstate, video, _ = video_project
    shutil.copytree(
        vs.directory(vstate["id"]) / "assets" / video["id"],
        store.directory(state["id"]) / "assets" / video["id"],
    )
    state = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "fixture"},
        lambda s: {**s, "assets": [audio, video], "vision": vstate["vision"]},
        "Fixture",
    )
    state = change(
        store,
        state,
        "hand_range",
        {
            "asset_id": video["id"],
            "track": 0,
            "start_pts_us": 0,
            "end_pts_us": video["duration_us"],
            "min_fret": 0,
            "max_fret": 12,
        },
    )
    track = run_tracking(
        store, state, video["id"], TrackingConfig(), 0, 3000000, str(uuid4()), Event(), lambda *a: None
    )
    return store, state, audio, video, track


def change(store, state, kind, payload):
    command = Command(
        expected_revision=state["revision"], idempotency_key=str(uuid4()), kind=kind, payload=payload
    )
    return store.change(
        state["id"],
        state["revision"],
        command.idempotency_key,
        command.model_dump(),
        lambda s: apply_command(s, command),
        kind,
    )


def analyze(store, state, audio, tracking=None):
    return run_analysis(
        store,
        state,
        audio["id"],
        AnalysisConfig(fusion="manual", tracking_id=tracking["id"]) if tracking else AudioConfig(),
        0,
        3000000,
        str(uuid4()),
        Event(),
        lambda *a: None,
    )


def test_paired_analysis_reuses_audio_preserves_pitch_gates_and_lost_weight(fusion_project):
    store, state, audio, video, track = fusion_project
    baseline = analyze(store, state, audio)
    fused = analyze(store, state, audio, track)
    assert fused["features"]["cache_hit"]
    assert fused["features"]["cache_key"] == baseline["features"]["cache_key"]
    assert fused["matches"] == baseline["matches"]
    assert fused["audio_draft_baseline"]["alignment"] == baseline["alignment"]
    assert store.get(state["id"])["revision"] == state["revision"]
    assert fused["fusion"]["paths"] and fused["fusion"]["visual_segments"] > 0
    assert fused["fusion"]["video_asset_id"] == video["id"]
    assert all(
        s["visual"]["weight"] == 0 for s in fused["fusion"]["segments"] if 1500000 <= s["onset_us"] < 2000000
    )
    bp = [p for p in baseline["proposals"] if p["kind"] == "pitch"]
    fp = [p for p in fused["proposals"] if p["kind"] == "pitch"]
    assert [(p["target_midi"], p["pitch_status"], p["actionable"]) for p in fp] == [
        (p["target_midi"], p["pitch_status"], p["actionable"]) for p in bp
    ]
    # Manual evidence invalidates fusion only; undo restores the exact inputs.
    mark = state["vision"]["hand_ranges"][0]
    updated = change(store, state, "hand_range", {**mark, "min_fret": 2})
    directory = store.directory(state["id"])
    assert load_analysis(directory, fused["id"], updated)["stale"]
    assert not load_analysis(directory, baseline["id"], updated)["stale"]
    payload = {
        "analysis_id": fused["id"],
        "proposal_id": fp[0]["id"],
        "decision": "accept",
        "choice": fp[0]["alternatives"][0],
    }
    with pytest.raises(Conflict, match="изменились"):
        review_proposal(updated, directory, payload)
    restored = change(store, updated, "undo", {})
    assert not load_analysis(directory, fused["id"], restored)["stale"]
    accepted = store.change(
        state["id"],
        restored["revision"],
        str(uuid4()),
        {"kind": "review"},
        lambda s: review_proposal(s, directory, payload),
        "Review",
    )
    assert not load_analysis(directory, fused["id"], accepted)["stale"]
    assert accepted["score"]["events"][0]["base_midi"] == 64
    source = directory / "assets" / video["id"] / video["source_file"]
    with source.open("ab") as out:
        out.write(b"changed")
    assert load_analysis(directory, fused["id"], accepted)["stale"]


def test_api_cli_ranges_and_motion_experiment_keep_score_unchanged(fusion_project, tmp_path):
    store, state, audio, _video, track = fusion_project
    directory = store.directory(state["id"])
    motion = motion_experiment(directory, state, track["id"], Event())
    assert motion["frames"] and not motion["promoted"]
    assert all(f["weight"] == 0 for f in motion["frames"])
    output = tmp_path / "motion.json"
    assert main(["hand-motion", str(directory), "--tracking", track["id"], "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf8"))["promoted"] is False
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        headers = {"Authorization": f"Bearer {app.state.token}", "Origin": "http://127.0.0.1:8765"}
        bad = client.post(
            f"/api/v1/projects/{state['id']}/analyze",
            headers=headers,
            json={
                "asset_id": audio["id"],
                "expected_revision": state["revision"],
                "idempotency_key": str(uuid4()),
                "config": {"fusion": "manual"},
            },
        )
        assert bad.status_code == 422
        mark = state["vision"]["hand_ranges"][0]
        response = client.post(
            f"/api/v1/projects/{state['id']}/commands",
            headers=headers,
            json={
                "expected_revision": state["revision"],
                "idempotency_key": str(uuid4()),
                "kind": "hand_range",
                "payload": {**mark, "min_fret": 1},
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["vision"]["hand_ranges"][0]["min_fret"] == 1
    assert store.get(state["id"])["score"] == state["score"]


def test_locked_range_and_instrument_errors_do_not_mutate_project(fusion_project):
    store, state, _audio, video, _track = fusion_project
    before = json.dumps(state, sort_keys=True)
    mark = state["vision"]["hand_ranges"][0]
    with pytest.raises(ValueError):
        change(store, state, "hand_range", {**mark, "end_pts_us": video["duration_us"] + 1})
    assert json.dumps(store.get(state["id"]), sort_keys=True) == before
    with pytest.raises(ValueError):
        save_hand_range(json.loads(before), {**mark, "track": 99})


def test_fingering_only_review_preserves_pitch_and_other_track(fusion_project):
    store, state, audio, _video, track = fusion_project
    mark = state["vision"]["hand_ranges"][0]
    state = change(store, state, "hand_range", {**mark, "min_fret": 10})
    fused = analyze(store, state, audio, track)
    proposal = next(p for p in fused["proposals"] if p["kind"] == "fingering" and p["actionable"])
    assert proposal["target_midi"] == proposal["before"]["base_midi"]
    payload = {
        "analysis_id": fused["id"],
        "proposal_id": proposal["id"],
        "decision": "accept",
        "choice": proposal["alternatives"][0],
    }
    original = state["score"]["events"]
    accepted = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "review", "payload": payload},
        lambda s: review_proposal(s, store.directory(state["id"]), payload),
        "Fingering review",
    )
    assert [e["base_midi"] for e in accepted["score"]["events"]] == [e["base_midi"] for e in original]
    assert [e for e in accepted["score"]["events"] if e["track"] == 1] == [
        e for e in original if e["track"] == 1
    ]
    assert accepted["reviews"][proposal["id"]]["accepted_patch"] == {
        k: payload["choice"][k] for k in ("string", "fret")
    }
