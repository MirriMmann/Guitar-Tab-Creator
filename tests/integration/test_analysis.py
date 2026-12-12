import json
import subprocess
import threading
import wave
from copy import deepcopy
from uuid import uuid4

import numpy as np
import pytest

from tab_refiner.analysis import fingerprint, load_analysis, review_proposal, run_analysis
from tab_refiner.api import Command, apply_command
from tab_refiner.audio import AudioConfig, analyze_asset
from tab_refiner.domain import events_with_time
from tab_refiner.gp import NODE, ROOT, call_worker, import_gp
from tab_refiner.media import prepare_media
from tab_refiner.project import Conflict, Projects


@pytest.fixture
def audio_project(tmp_path):
    gp_path = tmp_path / "draft.gp"
    subprocess.run([NODE, str(ROOT / "scripts/create-audio-fixture.mjs"), str(gp_path)], check=True)
    store = Projects(tmp_path / "projects")
    state = store.create(import_gp(gp_path.read_bytes()), gp_path.read_bytes(), "Audio test", "draft.gp")
    asset_id = str(uuid4())
    folder = store.directory(state["id"]) / "assets" / asset_id
    folder.mkdir()
    samples = np.zeros(44100 * 3, dtype=np.float32)
    for i, midi in enumerate((64, 67, 69, 71)):
        t = np.arange(round(0.42 * 44100)) / 44100
        envelope = np.minimum(t / 0.005, 1) * np.minimum((0.42 - t) / 0.02, 1)
        tone = np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t) * envelope * 0.5
        start = round((0.3 + i * 0.5) * 44100)
        samples[start : start + len(tone)] += tone
    source = folder / "source.wav"
    with wave.open(str(source), "wb") as output:
        output.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        output.writeframes((samples * 32767).astype("<i2").tobytes())
    metadata = prepare_media(source, folder, threading.Event(), lambda *args: None)
    asset = {**metadata, "id": asset_id, "name": "test.wav", "source_file": "source.wav", "status": "ready"}
    state = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "import"},
        lambda s: {**s, "assets": [asset]},
        "Импорт",
    )
    return store, state, asset


def analyze(store, state, asset):
    return run_analysis(
        store,
        state,
        asset["id"],
        AudioConfig(),
        0,
        3000000,
        str(uuid4()),
        threading.Event(),
        lambda *args: None,
    )


def accept(store, state, result, proposal, key=None):
    payload = {
        "analysis_id": result["id"],
        "proposal_id": proposal["id"],
        "decision": "accept",
        "choice": proposal["alternatives"][0] if proposal["alternatives"] else None,
    }
    return store.change(
        state["id"],
        state["revision"],
        key or str(uuid4()),
        {"kind": "review", "payload": payload},
        lambda s: review_proposal(s, store.directory(s["id"]), payload),
        "Предложение",
    )


def test_analysis_is_non_mutating_and_review_roundtrip_preserves_other_track(audio_project):
    store, state, asset = audio_project
    original_fingerprint = fingerprint(state)
    result = analyze(store, state, asset)
    assert fingerprint(store.get(state["id"])) == original_fingerprint
    pitches = [p for p in result["proposals"] if p["kind"] == "pitch"]
    assert len(pitches) == 1
    assert pitches[0]["target_midi"] == 64
    assert pitches[0]["fingering_status"] == "unconfirmed"
    assert len(pitches[0]["alternatives"]) > 1
    other = [e for e in state["score"]["events"] if e["track"] == 1]
    accepted = accept(store, state, result, pitches[0])
    assert accepted["score"]["events"][0]["base_midi"] == 64
    assert [e for e in accepted["score"]["events"] if e["track"] == 1] == other
    assert not load_analysis(store.directory(state["id"]), result["id"], accepted)["stale"]
    timing = next(p for p in result["proposals"] if p["kind"] == "timing")
    accepted = accept(store, accepted, result, timing)
    assert events_with_time(accepted)[0]["onset_us"] == timing["target_onset_us"]
    exported = call_worker("export", score_json=accepted["score"]["score_json"])
    assert exported["data"]
    restored = store.change(
        state["id"], accepted["revision"], str(uuid4()), {"kind": "undo"}, lambda s: s, "undo"
    )
    assert timing["id"] not in restored["reviews"]
    assert pitches[0]["id"] in restored["reviews"]
    reopened = Projects(store.root).get(state["id"])
    assert reopened["reviews"] == restored["reviews"]


def test_uncertain_pitch_requires_explicit_confirmation_and_preserves_full_score(audio_project, monkeypatch):
    import tab_refiner.analysis as module

    store, state, asset = audio_project
    note = events_with_time(state)[0]
    command = Command(
        expected_revision=state["revision"],
        idempotency_key=str(uuid4()),
        kind="note",
        payload={"id": note["id"], "patch": {"fret": 14}},
    )
    state = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "note"},
        lambda s: apply_command(s, command),
        "Wrong octave fixture",
    )
    other = [e for e in state["score"]["events"] if e["track"] == 1]
    original_analyze = module.analyze_asset

    def competing_harmonic(*args, **kwargs):
        features = deepcopy(original_analyze(*args, **kwargs))
        first = features["observations"][0]
        # Controlled conflicting estimator; this tests review gates, not DSP accuracy.
        for frame in features["frames"]:
            if first["onset_us"] <= frame["time_us"] < first["offset_us"]:
                frame["harmonic_midi"] = 88
        return features

    monkeypatch.setattr(module, "analyze_asset", competing_harmonic)
    result = analyze(store, state, asset)
    proposal = next(p for p in result["proposals"] if p["kind"] == "pitch")
    assert not proposal["actionable"] and proposal["manual_reviewable"]
    assert proposal["pitch_status"] == "insufficient"
    choice = next(c for c in proposal["alternatives"] if c["string"] == 1 and c["fret"] == 0)
    payload = {
        "analysis_id": result["id"],
        "proposal_id": proposal["id"],
        "decision": "accept",
        "choice": choice,
    }

    def review(payload):
        return store.change(
            state["id"],
            state["revision"],
            str(uuid4()),
            payload,
            lambda s: review_proposal(s, store.directory(s["id"]), payload),
            "Manual octave review",
        )

    with pytest.raises(ValueError, match="явно подтвердите"):
        review(payload)
    with pytest.raises(ValueError, match="Высота не соответствует"):
        review({**payload, "choice": {**choice, "midi": 65, "confirm_pitch": True}})
    assert store.get(state["id"])["revision"] == state["revision"]
    accepted = review({**payload, "choice": {**choice, "confirm_pitch": True}})
    assert accepted["score"]["events"][0]["base_midi"] == 64
    assert [e for e in accepted["score"]["events"] if e["track"] == 1] == other
    assert accepted["timing"] == state["timing"] and accepted["locks"] == state["locks"]
    assert accepted["reviews"][proposal["id"]]["accepted_midi"] == 64
    assert accepted["reviews"][proposal["id"]]["pitch_confirmed_manually"]
    reopened = Projects(store.root).get(state["id"])
    assert reopened["reviews"] == accepted["reviews"]
    exported = call_worker("export", score_json=reopened["score"]["score_json"])
    assert exported["data"]
    restored = store.change(
        state["id"], accepted["revision"], str(uuid4()), {"kind": "undo"}, lambda s: s, "Undo octave review"
    )
    assert restored["score"] == state["score"] and proposal["id"] not in restored.get("reviews", {})


def test_manual_changes_make_result_stale_and_reanalysis_reuses_features(audio_project, monkeypatch):
    store, state, asset = audio_project
    result = analyze(store, state, asset)
    event_id = events_with_time(state)[0]["id"]
    cmd = Command(
        expected_revision=state["revision"],
        idempotency_key=str(uuid4()),
        kind="note",
        payload={"id": event_id, "patch": {"fret": 4}},
    )
    changed = store.change(
        state["id"],
        state["revision"],
        cmd.idempotency_key,
        {"kind": "note"},
        lambda s: apply_command(s, cmd),
        "Ручная правка",
    )
    assert load_analysis(store.directory(state["id"]), result["id"], changed)["stale"]
    with pytest.raises(Conflict, match="изменились"):
        accept(store, changed, result, next(p for p in result["proposals"] if p["kind"] == "pitch"))
    rerun = analyze(store, changed, asset)
    assert rerun["features"]["cache_hit"]
    assert store.get(state["id"])["score"]["events"][0]["fret"] == 4
    monkeypatch.setattr("tab_refiner.analysis.ALIGNMENT_VERSION", "future-alignment")
    assert load_analysis(store.directory(state["id"]), rerun["id"], changed)["stale"]


def test_first_attack_anchor_is_explicit_preserves_gp_and_requires_new_alignment(audio_project):
    store, state, asset = audio_project
    last = events_with_time(state)[3]["id"]
    state = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "manual"},
        lambda s: {
            **s,
            "timing": {last: {"onset_us": 1900000, "offset_us": 2200000}},
            "locks": {last: ["time"]},
        },
        "Manual timing",
    )
    original_score, original_timing = state["score"], state["timing"]
    result = analyze(store, state, asset)
    sync = next(p for p in result["proposals"] if p["kind"] == "sync_anchor")
    assert state["anchors"] == [] and sync["actionable"]
    accepted = accept(store, state, result, sync)
    assert accepted["anchors"] == [{"beat": {"num": 0, "den": 1}, "time_us": sync["target_onset_us"]}]
    assert accepted["score"] == original_score and accepted["timing"] == original_timing
    assert accepted["locks"] == state["locks"]
    directory = store.directory(state["id"])
    assert load_analysis(directory, result["id"], accepted)["stale"]
    with pytest.raises(Conflict, match="изменились"):
        accept(store, accepted, result, next(p for p in result["proposals"] if p["kind"] == "pitch"))
    rerun = analyze(store, accepted, asset)
    assert rerun["features"]["cache_hit"] and not load_analysis(directory, rerun["id"], accepted)["stale"]
    assert not any(p["kind"] == "sync_anchor" for p in rerun["proposals"])
    restored = store.change(
        state["id"], accepted["revision"], str(uuid4()), {"kind": "undo"}, lambda s: s, "Undo anchor"
    )
    assert restored["anchors"] == [] and restored["timing"] == original_timing
    assert not load_analysis(directory, result["id"], restored)["stale"]
    assert Projects(store.root).get(state["id"])["anchors"] == []


def test_pitch_locks_survive_reanalysis_and_prevent_proposals(audio_project):
    store, state, asset = audio_project
    event_id = events_with_time(state)[0]["id"]
    state = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "lock"},
        lambda s: {**s, "locks": {event_id: ["pitch"]}},
        "Закрепить",
    )
    result = analyze(store, state, asset)
    pitch = next(p for p in result["proposals"] if p["kind"] == "pitch")
    assert pitch["blocked_by_locks"] and not pitch["actionable"]
    assert not pitch["alternatives"]
    with pytest.raises(ValueError, match="Недостаточно"):
        accept(store, state, result, pitch)


def test_accept_requires_explicit_fingering_and_reject_can_be_undone(audio_project):
    store, state, asset = audio_project
    result = analyze(store, state, asset)
    pitch = next(p for p in result["proposals"] if p["kind"] == "pitch")
    payload = {"analysis_id": result["id"], "proposal_id": pitch["id"], "decision": "accept"}
    with pytest.raises(ValueError, match="Подтвердите"):
        review_proposal(json.loads(json.dumps(state)), store.directory(state["id"]), payload)
    payload["decision"] = "reject"
    state = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "review", "payload": payload},
        lambda s: review_proposal(s, store.directory(s["id"]), payload),
        "Отклонить",
    )
    assert state["reviews"][pitch["id"]]["status"] == "rejected"
    assert state["score"]["events"][0]["base_midi"] == 66


def test_changed_source_is_not_silently_served_from_cache(audio_project):
    store, state, asset = audio_project
    analyze(store, state, asset)
    source = store.directory(state["id"]) / "assets" / asset["id"] / asset["source_file"]
    with source.open("ab") as output:
        output.write(b"changed")
    with pytest.raises(ValueError, match="изменился"):
        analyze_asset(source, asset, AudioConfig(), 0, 3000000, threading.Event(), lambda *args: None)


def test_api_analysis_job_retries_and_stale_result_preserve_manual_work(audio_project, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    from tab_refiner.api import create_app

    store, state, asset = audio_project
    started, release = threading.Event(), threading.Event()
    from tab_refiner import analysis as module

    real_run = module.run_analysis

    def delayed(*args):
        started.set()
        assert release.wait(10)
        return real_run(*args)

    monkeypatch.setattr(module, "run_analysis", delayed)
    monkeypatch.setattr(module, "execute", lambda fn, args, cancel, progress: fn(*args, cancel, progress))
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        client.headers.update(
            {"Authorization": f"Bearer {app.state.token}", "Origin": "http://127.0.0.1:8765"}
        )
        body = {
            "asset_id": asset["id"],
            "expected_revision": state["revision"],
            "idempotency_key": str(uuid4()),
            "start_us": 0,
            "end_us": 3000000,
        }
        job = client.post(f"/api/v1/projects/{state['id']}/analyze", json=body).json()
        assert started.wait(5)
        retry = client.post(f"/api/v1/projects/{state['id']}/analyze", json=body).json()
        assert retry["id"] == job["id"]
        assert (
            client.post(
                f"/api/v1/projects/{state['id']}/analyze", json={**body, "end_us": 2000000}
            ).status_code
            == 409
        )
        changed = store.change(
            state["id"],
            state["revision"],
            str(uuid4()),
            {"kind": "edit"},
            lambda s: {**s, "locks": {events_with_time(s)[0]["id"]: ["pitch"]}},
            "Manual",
        )
        release.set()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            finished = next(j for j in store.jobs(state["id"]) if j["id"] == job["id"])
            if finished["status"] not in ("running", "queued"):
                break
            time.sleep(0.05)
        assert finished["status"] == "completed", finished
        assert finished["stale"]
        result = client.get(f"/api/v1/projects/{state['id']}/analyses/{job['id']}").json()
        assert result["stale"]
        assert store.get(state["id"])["locks"] == changed["locks"]


def test_four_string_bass_edit_instrument_and_export_preserve_numbering(tmp_path):
    target = tmp_path / "bass.gp"
    subprocess.run([NODE, str(ROOT / "scripts/create-audio-fixture.mjs"), str(target), "--bass"], check=True)
    data = target.read_bytes()
    score = import_gp(data)
    assert score["tracks"][0]["editable"]
    assert score["tracks"][0]["string_count"] == 4
    assert score["events"][0]["string"] == 1
    assert score["events"][0]["base_midi"] == 45
    assert score["events"][4]["string"] == 4
    assert score["events"][4]["base_midi"] == 28
    store = Projects(tmp_path / "projects")
    state = store.create(score, data, "Bass", target.name)
    note_id = events_with_time(state)[0]["id"]
    bad = Command(
        expected_revision=0,
        idempotency_key=str(uuid4()),
        kind="note",
        payload={"id": note_id, "patch": {"string": 5}},
    )
    with pytest.raises(ValueError, match="нет такой струны"):
        apply_command(json.loads(json.dumps(state)), bad)
    cmd = Command(
        expected_revision=0,
        idempotency_key=str(uuid4()),
        kind="note",
        payload={"id": note_id, "patch": {"string": 4, "fret": 0}},
    )
    changed = apply_command(state, cmd)
    assert changed["score"]["events"][0]["base_midi"] == 28
    assert changed["score"]["events"][0]["string"] == 4
    import base64

    exported = call_worker("export", score_json=changed["score"]["score_json"])
    imported = import_gp(base64.b64decode(exported["data"]))
    assert imported["events"][0]["base_midi"] == 28
    assert imported["events"][0]["string"] == 4
    assert imported["events"][4:] == score["events"][4:]
    instrument = Command(
        expected_revision=0,
        idempotency_key=str(uuid4()),
        kind="instrument",
        payload={"capo": 0, "tuning": [43, 38, 33, 26], "fret_count": 24},
    )
    changed = apply_command(changed, instrument)
    assert changed["score"]["events"][0]["base_midi"] == 26


def test_cli_analysis_review_and_json_export(audio_project, capsys, tmp_path):
    from tab_refiner.cli import main

    store, state, asset = audio_project
    directory = store.directory(state["id"])
    assert main(["analyze", str(directory), "--range=-1:2"]) == 1
    capsys.readouterr()
    assert main(["analyze", str(directory), "--asset", asset["id"], "--range", "0:3"]) == 0
    result_id = json.loads(capsys.readouterr().out)["analysis_id"]
    result = load_analysis(directory, result_id, store.get(state["id"]))
    pitch = next(p for p in result["proposals"] if p["kind"] == "pitch")
    assert (
        main(
            [
                "review",
                str(directory),
                "--analysis",
                result_id,
                "--proposal",
                pitch["id"],
                "--choice",
                json.dumps(pitch["alternatives"][0]),
            ]
        )
        == 0
    )
    output = tmp_path / "report.json"
    assert main(["export", str(directory), "--format", "json", "--output", str(output)]) == 0
    exported = json.loads(output.read_text(encoding="utf8"))
    assert exported["events"][0]["base_midi"] == 64
    assert exported["reviews"][pitch["id"]]["status"] == "accepted"
    assert exported["analyses"][0]["id"] == result_id


@pytest.mark.parametrize(
    "tuning,explicit,expected",
    [
        ([64, 59, 55, 50, 45, 40], None, 65),
        ([64, 59, 55, 50, 43, 34], None, 46.616),
        ([48, 43, 38, 33, 28, 23], None, 25),
        ([43, 38, 33, 28], 55, 55),
    ],
)
def test_frequency_floor_follows_tuning_and_respects_override(
    tmp_path, monkeypatch, tuning, explicit, expected
):
    import tab_refiner.analysis as module

    def capture(source, asset, config, *args):
        assert config.fmin == pytest.approx(expected, abs=0.01)
        raise RuntimeError("captured configuration")

    monkeypatch.setattr(module, "analyze_asset", capture)
    state = {
        "id": str(uuid4()),
        "selected_track": 0,
        "score": {"tracks": [{"index": 0, "tuning": tuning}], "events": []},
        "assets": [{"id": "asset", "has_audio": True, "status": "ready", "source_file": "test.wav"}],
    }
    store = Projects(tmp_path / "projects")
    config = AudioConfig() if explicit is None else AudioConfig(fmin=explicit)
    monkeypatch.setattr(store, "directory", lambda project_id: tmp_path)
    with pytest.raises(RuntimeError, match="captured configuration"):
        run_analysis(
            store, state, "asset", config, 0, 1000000, str(uuid4()), threading.Event(), lambda *a: None
        )


def test_optional_performance_view_is_bound_to_exact_server_snapshot(audio_project):
    from fastapi.testclient import TestClient

    from tab_refiner.api import create_app

    store, state, asset = audio_project
    result = analyze(store, state, asset)
    url = f"/api/v1/projects/{state['id']}/analyses/{result['id']}"
    before = json.dumps(store.get(state["id"]), sort_keys=True)
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        headers = {"Authorization": f"Bearer {app.state.token}", "Origin": "http://127.0.0.1:8765"}
        original = client.get(url, headers=headers).json()
        assert "performance_view" not in original
        response = client.get(url, headers=headers, params={"performance": "true"})
        assert response.status_code == 200, response.text
        view = response.json().pop("performance_view")
        assert view["status"] == "available"
        model = view["model"]
        pitch = next(p for p in original["proposals"] if p["kind"] == "pitch")
        assert pitch["id"] in model["evidence"][pitch["event_id"]]["proposal_ids"]
        assert model["project_revision"] == state["revision"]
        assert model["write_authority"] is False
        assert json.dumps(store.get(state["id"]), sort_keys=True) == before
        accepted = accept(store, state, result, pitch)
        changed = client.get(url, headers=headers, params={"performance": "true"}).json()
        assert changed["stale"] is False
        assert changed["performance_view"] == {"status": "revision_changed", "model": None}
        assert any(p["id"] == pitch["id"] and p["status"] == "accepted" for p in changed["proposals"])
        assert store.get(state["id"])["revision"] == accepted["revision"]
