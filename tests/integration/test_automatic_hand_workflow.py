import hashlib
import json
from copy import deepcopy
from threading import Event
from uuid import uuid4

import pytest

from scripts.automatic_hand_fixture import create
from tab_refiner.analysis import load_analysis, run_analysis
from tab_refiner.automatic_hand import analyze_hand
from tab_refiner.fusion import AnalysisConfig
from tab_refiner.media import Cancelled, prepare_media
from tab_refiner.vision import TrackingConfig, run_tracking, save_calibration

pytest_plugins = ["test_fusion_workflow"]


@pytest.fixture
def automatic_project(fusion_project):
    store, state, audio, video, _ = fusion_project
    source = store.directory(state["id"]) / "assets" / video["id"] / video["source_file"]
    truth = create(source)
    metadata = prepare_media(source, source.parent, Event(), lambda *a: None)
    video = {
        **metadata,
        "id": video["id"],
        "source_file": "source.mp4",
        "name": "colour.mp4",
        "status": "ready",
    }

    def attach(s):
        s["assets"] = [audio, video]
        s["vision"] = {"calibrations": []}
        for c in truth["calibrations"]:
            c["asset_id"] = video["id"]
            save_calibration(s, c)
        return s

    state = store.change(state["id"], state["revision"], str(uuid4()), {"kind": "fixture"}, attach, "Fixture")
    tracking = run_tracking(
        store, state, video["id"], TrackingConfig(), 0, 3000000, str(uuid4()), Event(), lambda *a: None
    )
    return store, state, audio, video, tracking


def test_colour_decode_cache_loss_recovery_cancellation_and_source_integrity(automatic_project):
    store, state, _audio, video, tracking = automatic_project
    folder = store.directory(state["id"])
    report = analyze_hand(folder, state, tracking, Event(), lambda *a: None)
    assert not report["cache_hit"]
    assert report["summary"]["visible_frames"] > 0
    assert report["summary"]["contact_confirmed_frames"] == 0
    assert all(f["weight"] == 0 for f in report["frames"] if 1500000 <= f["source_pts_us"] < 2100000)
    assert any(f["weight"] > 0 for f in report["frames"] if f["source_pts_us"] >= 2200000)
    assert analyze_hand(folder, state, tracking, Event(), lambda *a: None)["cache_hit"]
    cache = next((folder / "assets" / video["id"] / "auto-hand-cache").glob("*.json"))
    corrupted = json.loads(cache.read_text(encoding="utf8"))
    corrupted["frames"][0]["weight"] = 1.0
    cache.write_text(json.dumps(corrupted), encoding="utf8")
    assert not analyze_hand(folder, state, tracking, Event(), lambda *a: None)["cache_hit"]
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        analyze_hand(folder, state, tracking, cancel, lambda *a: None)
    source = folder / "assets" / video["id"] / video["source_file"]
    original = source.read_bytes()
    source.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="изменилось"):
        analyze_hand(folder, state, tracking, Event(), lambda *a: None)
    source.write_bytes(original)
    assert hashlib.sha256(original).hexdigest() == video["source_sha256"]
    assert store.get(state["id"])["revision"] == state["revision"]


def test_auto_preserves_audio_gates_all_measured_choices_and_manual_state(automatic_project):
    store, state, audio, video, tracking = automatic_project
    before = deepcopy(state)

    def run(config):
        return run_analysis(
            store, state, audio["id"], config, 0, 3000000, str(uuid4()), Event(), lambda *a: None
        )

    baseline = run(AnalysisConfig())
    fused = run(AnalysisConfig(fusion="auto", tracking_id=tracking["id"]))
    assert fused["features"]["cache_key"] == baseline["features"]["cache_key"]
    assert fused["features"]["cache_hit"]
    assert fused["matches"] == baseline["matches"]
    assert fused["fusion"]["mode"] == "auto" and fused["fusion"]["visual_segments"] > 0
    assert store.get(state["id"]) == before
    bp = {p["event_id"]: p for p in baseline["proposals"] if p["kind"] == "pitch"}
    for p in fused["proposals"]:
        if p["kind"] == "pitch":
            original = bp[p["event_id"]]
            for k in ("target_midi", "pitch_status", "actionable", "manual_reviewable", "pitch_hypotheses"):
                assert p.get(k) == original.get(k)
            assert sorted(p["alternatives"], key=lambda c: (c["midi"], c["string"])) == sorted(
                original["alternatives"], key=lambda c: (c["midi"], c["string"])
            )
        elif p["kind"] == "fingering":
            assert not p["actionable"]
            assert all(c["requires_pitch_confirmation"] for c in p["alternatives"])
    changed = deepcopy(state)
    changed["vision"]["hand_ranges"] = [{"not_used_by_auto": True}]
    assert not load_analysis(store.directory(state["id"]), fused["id"], changed)["stale"]
    changed["vision"]["calibrations"] = []
    assert load_analysis(store.directory(state["id"]), fused["id"], changed)["stale"]
    cache = store.directory(state["id"]) / "assets" / video["id"] / "auto-hand-cache"
    assert list(cache.glob("*.json"))
    assert json.loads(next(cache.glob("*.json")).read_text(encoding="utf8"))["algorithm"].startswith(
        "visible-hand"
    )


def test_auto_reuses_tracking_and_preserves_audio_when_calibration_is_missing(automatic_project, monkeypatch):
    store, state, audio, video, tracking = automatic_project
    result = run_analysis(
        store,
        state,
        audio["id"],
        AnalysisConfig(fusion="auto", video_asset_id=video["id"]),
        0,
        3000000,
        str(uuid4()),
        Event(),
        lambda *a: None,
    )
    assert result["video_status"]["status"] == "reused"
    assert result["fusion"]["tracking_id"] == tracking["id"]
    missing = deepcopy(state)
    missing["vision"]["calibrations"] = []
    result = run_analysis(
        store,
        missing,
        audio["id"],
        AnalysisConfig(fusion="auto", video_asset_id=video["id"]),
        0,
        3000000,
        str(uuid4()),
        Event(),
        lambda *a: None,
    )
    assert result["video_status"]["status"] == "needs_calibration"
    assert result["transcription"]["notes"] and "fusion" not in result
    changed = deepcopy(state)
    changed["vision"]["calibrations"][0]["id"] = str(uuid4())
    result = run_analysis(
        store,
        changed,
        audio["id"],
        AnalysisConfig(fusion="auto", video_asset_id=video["id"]),
        0,
        3000000,
        str(uuid4()),
        Event(),
        lambda *a: None,
    )
    assert result["video_status"]["status"] == "created"
    assert result["fusion"]["tracking_id"] != tracking["id"]

    invalid_id = str(uuid4())
    invalid = store.directory(state["id"]) / "vision-tracks" / f"{invalid_id}.json"
    invalid.write_text(json.dumps({k: v for k, v in tracking.items() if k != "range"}), encoding="utf8")
    result = run_analysis(
        store,
        state,
        audio["id"],
        AnalysisConfig(fusion="auto", video_asset_id=video["id"], tracking_id=invalid_id),
        0,
        3_000_000,
        str(uuid4()),
        Event(),
        lambda *a: None,
    )
    assert result["video_status"]["status"] == "reused"
    assert result["fusion"]["tracking_id"] == tracking["id"]

    def failed_hand(*args):
        raise ValueError("video decoding failed")

    monkeypatch.setattr("tab_refiner.analysis.analyze_hand", failed_hand)
    result = run_analysis(
        store,
        state,
        audio["id"],
        AnalysisConfig(fusion="auto", video_asset_id=video["id"]),
        0,
        3_000_000,
        str(uuid4()),
        Event(),
        lambda *a: None,
    )
    assert result["video_status"]["status"] == "tracking_unavailable"
    assert result["transcription"]["notes"] and "fusion" not in result
