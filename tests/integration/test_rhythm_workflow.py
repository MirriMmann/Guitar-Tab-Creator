import base64
import json
import os
import subprocess
import sys
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tab_refiner.analysis import load_analysis, run_analysis
from tab_refiner.api import Command, apply_command, create_app
from tab_refiner.audio import AudioConfig
from tab_refiner.domain import events_with_time
from tab_refiner.gp import call_worker, import_gp
from tab_refiner.project import Conflict, Projects
from tab_refiner.rhythm import RhythmRequest, apply_plan, current_grid, load_plan, make_plan, save_grid

pytest_plugins = ["test_analysis"]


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


def test_preview_apply_export_undo_and_original_ids(audio_project):
    store, state, asset = audio_project
    directory = store.directory(state["id"])
    state = change(store, state, "rhythm_grid", {"bpm": 120.0, "origin_us": 300000})
    analysis = run_analysis(
        store, state, asset["id"], AudioConfig(), 0, 3000000, str(uuid4()), Event(), lambda *a: None
    )
    plan = make_plan(state, directory, RhythmRequest(analysis_id=analysis["id"]))
    assert len(plan["variants"]) == 3 and all(v["actionable"] for v in plan["variants"])
    assert store.get(state["id"])["revision"] == state["revision"]
    before = events_with_time(state)
    restored_other = [e for e in state["score"]["events"] if e["track"] == 1]
    accepted = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "rhythm_apply"},
        lambda s: apply_plan(s, directory, {"plan_id": plan["id"], "variant": 0}),
        "Rhythm",
    )
    assert not accepted["score"]["diagnostics"]
    assert [e for e in accepted["score"]["events"] if e["track"] == 1] == restored_other
    assert [e["id"] for e in events_with_time(accepted)] == [e["id"] for e in before]
    exported = call_worker("export", score_json=accepted["score"]["score_json"])
    checked = import_gp(base64.b64decode(exported["data"]))
    assert not checked["diagnostics"]
    assert accepted["rhythm_edits"][0]["source_events"][0]["onset_us"] == analysis["matches"][0]["onset_us"]
    assert load_analysis(directory, analysis["id"], accepted)["stale"]
    with pytest.raises(Conflict, match="устарел"):
        apply_plan(accepted, directory, {"plan_id": plan["id"], "variant": 0})
    undone = change(store, accepted, "undo", {})
    assert undone["score"] == state["score"]
    assert not load_plan(directory, plan["id"], undone)["stale"]
    assert Projects(store.root).get(state["id"])["revision"] == undone["revision"]


def test_cross_bar_ties_retain_sources_and_other_notes(audio_project):
    store, state, _asset = audio_project
    selected = [e for e in events_with_time(state) if e["track"] == 0]
    for i, event in enumerate(selected):
        state = change(
            store,
            state,
            "note",
            {"id": event["id"], "patch": {"onset_us": i * 2500000, "offset_us": (i + 1) * 2500000}},
        )
    state = change(store, state, "rhythm_grid", {"bpm": 120.0, "origin_us": 0})
    plan = make_plan(state, store.directory(state["id"]), RhythmRequest(source="manual"))
    accepted = apply_plan(
        json.loads(json.dumps(state)), store.directory(state["id"]), {"plan_id": plan["id"], "variant": 0}
    )
    notes = [e for e in events_with_time(accepted) if e["track"] == 0]
    assert len(notes) > 4 and any(e["tie"] for e in notes)
    assert all(e["source_address"] in {n["address"] for n in selected} for e in notes)
    assert not accepted["score"]["diagnostics"]
    assert call_worker("export", score_json=accepted["score"]["score_json"])["data"]
    assert call_worker("midi", score_json=accepted["score"]["score_json"])["data"]


def test_invalid_clock_locks_and_stale_plan_never_apply(audio_project):
    store, state, _asset = audio_project
    event = events_with_time(state)[0]
    locked = change(store, state, "note", {"id": event["id"], "patch": {"locked_fields": ["time"]}})
    with pytest.raises(ValueError, match="закреплено"):
        make_plan(locked, store.directory(state["id"]), RhythmRequest(source="manual"))
    assert current_grid(state).bpm == 120
    with pytest.raises(ValueError):
        save_grid(json.loads(json.dumps(state)), {"bpm": float("nan")})


def test_hard_anchor_survives_and_blocks_only_unrepresentable_alternative(audio_project):
    store, state, _ = audio_project
    state["anchors"] = [{"beat": {"num": 1, "den": 4}, "time_us": 125000}]
    # Give the second note a hard sixteenth position. The eighth grid cannot
    # represent it, but the two finer alternatives must remain available.
    raw = json.loads(state["score"]["score_json"])
    raw["tracks"][0]["staves"][0]["bars"][0]["voices"][0]["beats"][0]["duration"] = 16
    state["score"] = call_worker("describe", score_json=json.dumps(raw))
    plan = make_plan(state, store.directory(state["id"]), RhythmRequest(source="manual"))
    assert [v["actionable"] for v in plan["variants"]] == [True, True, False]
    assert plan["variants"][0]["events"][1]["start_tick"] == 1
    applied = apply_plan(state, store.directory(state["id"]), {"plan_id": plan["id"], "variant": 0})
    assert {"beat": {"num": 1, "den": 4}, "time_us": 125000} in applied["anchors"]
    assert not applied["score"]["diagnostics"]  # Underfilled input bar is repaired.


def test_inconsistent_anchor_and_silent_effect_loss_are_rejected(audio_project):
    store, state, _ = audio_project
    state["anchors"] = [{"beat": {"num": 1, "den": 1}, "time_us": 600000}]
    with pytest.raises(ValueError, match="противоречит"):
        make_plan(state, store.directory(state["id"]), RhythmRequest(source="manual"))
    state["anchors"] = []
    raw = json.loads(state["score"]["score_json"])
    notes = raw["tracks"][0]["staves"][0]["bars"][0]["voices"][0]["beats"]
    notes[1]["notes"][0].update(notes[0]["notes"][0], istiedestination=True, ispalmmute=True)
    state["score"] = call_worker("describe", score_json=json.dumps(raw))
    plan = make_plan(state, store.directory(state["id"]), RhythmRequest(source="manual"))
    assert all(not v["actionable"] for v in plan["variants"])
    assert all("отличающиеся поля" in v["blocked_reason"] for v in plan["variants"])


def test_rhythm_api_preview_conflict_export_and_cli_resume(audio_project, tmp_path):
    store, state, _ = audio_project
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        client.headers.update(
            {"Authorization": f"Bearer {app.state.token}", "Origin": "http://127.0.0.1:8765"}
        )
        url = f"/api/v1/projects/{state['id']}"
        preview = client.post(url + "/rhythm/preview", json={"source": "manual"})
        assert preview.status_code == 200, preview.text
        plan = preview.json()
        assert client.get(url + "/rhythm/plans").json()[-1]["id"] == plan["id"]
        payload = {
            "kind": "rhythm_apply",
            "payload": {"plan_id": plan["id"], "variant": 0},
            "expected_revision": state["revision"],
            "idempotency_key": str(uuid4()),
        }
        result = client.post(url + "/commands", json=payload)
        assert result.status_code == 200, result.text
        assert (
            client.post(url + "/commands", json={**payload, "idempotency_key": str(uuid4())}).status_code
            == 409
        )
        exported = client.post(url + f"/export/json?revision={result.json()['revision']}").json()
        assert exported["rhythm_edits"][0]["plan_id"] == plan["id"]

    def run(*args):
        result = subprocess.run(
            [sys.executable, "-m", "tab_refiner.cli", *map(str, args)],
            capture_output=True,
            text=True,
            encoding="utf8",
            env={**os.environ, "PYTHONUTF8": "1"},
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    directory = store.directory(state["id"])
    run("undo", directory)
    config = tmp_path / "grid.json"
    config.write_text('{"bpm":120,"origin_us":0}', encoding="utf8")
    run("rhythm-grid", directory, "--input", config)
    summary = json.loads(run("rhythm-preview", directory, "--manual"))
    plan = json.loads(run("inspect", directory, "--rhythm-plan", summary["plan_id"]))
    assert plan["variants"][0]["actionable"]
    run("rhythm-apply", directory, "--plan", plan["id"], "--variant", 0)
    assert json.loads(run("inspect", directory, "--rhythm-plan", plan["id"]))["stale"]


@pytest.mark.parametrize("long", [False, True])
def test_rubato_export_matches_clock_and_ignores_points_after_score(audio_project, long):
    store, state, _ = audio_project
    grid = {
        "bpm": 120.0,
        "origin_us": 300000,
        "beat_times": [
            {"beat": {"num": 0, "den": 1}, "time_us": 300000},
            {"beat": {"num": 4, "den": 1}, "time_us": 2300000},
            {"beat": {"num": 8, "den": 1}, "time_us": 5300000},
        ],
    }
    state = save_grid(state, grid)
    from tab_refiner.rhythm import clock_time

    clock = current_grid(state)
    for i, event in enumerate(events_with_time(state)):
        if event["track"] == 0:
            beat = i * (4 if long else 1)
            state["timing"][event["id"]] = {
                "onset_us": clock_time(beat, clock),
                "offset_us": clock_time(beat + (4 if long else 1), clock),
            }
    plan = make_plan(state, store.directory(state["id"]), RhythmRequest(source="manual"))
    assert plan["variants"][0]["actionable"], plan["variants"][0]["blocked_reason"]
    applied = apply_plan(state, store.directory(state["id"]), {"plan_id": plan["id"], "variant": 0})
    exported = call_worker("export", score_json=applied["score"]["score_json"])
    tempos = import_gp(base64.b64decode(exported["data"]))["tempo"]
    assert tempos == (
        [{"beat": 0, "bpm": 120}, {"beat": 4, "bpm": 80}] if long else [{"beat": 0, "bpm": 120}]
    )
    assert not applied["score"]["diagnostics"]


@pytest.mark.parametrize("cross_bar", [False, True])
def test_existing_serialized_ties_fold_and_relink_without_losing_other_track(audio_project, cross_bar):
    store, state, _ = audio_project
    raw = json.loads(state["score"]["score_json"])
    beats = raw["tracks"][0]["staves"][0]["bars"][0]["voices"][0]["beats"]
    continuation_id = beats[2]["notes"][0]["id"]
    beats[2]["notes"][0] = {**beats[1]["notes"][0], "id": continuation_id, "istiedestination": True}
    state["score"] = call_worker("describe", score_json=json.dumps(raw))
    canonical = json.loads(state["score"]["score_json"])
    serialized = canonical["tracks"][0]["staves"][0]["bars"][0]["voices"][0]["beats"]
    assert serialized[1]["notes"][0]["tiedestinationnoteid"] == serialized[2]["notes"][0]["id"]
    assert serialized[2]["notes"][0]["tieoriginnoteid"] == serialized[1]["notes"][0]["id"]
    other_bar = canonical["tracks"][1]["staves"][0]["bars"][0]
    original_other = [e for e in state["score"]["events"] if e["track"] == 1]
    selected = [e for e in events_with_time(state) if e["track"] == 0]
    if cross_bar:
        times = [(0, 500000), (1750000, 2500000), (2500000, 3250000), (3500000, 4000000)]
        for event, (start, end) in zip(selected, times):
            state["timing"][event["id"]] = {"onset_us": start, "offset_us": end}
    plan = make_plan(state, store.directory(state["id"]), RhythmRequest(source="manual"))
    assert all(v["actionable"] for v in plan["variants"]), [v["blocked_reason"] for v in plan["variants"]]
    applied = apply_plan(state, store.directory(state["id"]), {"plan_id": plan["id"], "variant": 0})
    assert not applied["score"]["diagnostics"]
    assert [e for e in applied["score"]["events"] if e["track"] == 1] == original_other
    assert json.loads(applied["score"]["score_json"])["tracks"][1]["staves"][0]["bars"][0] == other_bar
    notes = [e for e in applied["score"]["events"] if e["track"] == 0]
    assert len([e for e in notes if not e["tie_origin"]]) == 3
    if cross_bar:
        tied = [e for e in notes if e["tie_origin"]]
        assert tied and all(e["fret"] == selected[1]["fret"] for e in tied)
        assert all(e["tie_origin"] == notes[notes.index(e) - 1]["address"] for e in tied)
    else:
        assert len(notes) == 3 and not any(e["tie_origin"] or e["tie_destination"] for e in notes)
    data = call_worker("export", score_json=applied["score"]["score_json"])
    reimported = import_gp(base64.b64decode(data["data"]))
    assert not reimported["diagnostics"]
    keys = ("track", "bar", "string", "fret", "base_midi", "tie_origin", "tie_destination", "duration_beats")
    assert [{k: e[k] for k in keys} for e in reimported["events"]] == [
        {k: e[k] for k in keys} for e in applied["score"]["events"]
    ]


def test_previous_rhythm_algorithm_requires_new_preview(audio_project):
    store, state, _ = audio_project
    directory = store.directory(state["id"])
    plan = make_plan(state, directory, RhythmRequest(source="manual"))
    path = directory / "rhythm-plans" / (plan["id"] + ".json")
    plan["algorithm"] = "rhythm-grid-previous"
    path.write_text(json.dumps(plan), encoding="utf8")
    assert load_plan(directory, plan["id"], state)["stale"]
    with pytest.raises(Conflict, match="устарел"):
        apply_plan(state, directory, {"plan_id": plan["id"], "variant": 0})


def test_global_tempo_change_cannot_move_another_tracks_locked_time(audio_project):
    store, state, _ = audio_project
    other = next(e for e in events_with_time(state) if e["track"] == 1)
    state = change(store, state, "track", {"track": 1})
    state = change(store, state, "note", {"id": other["id"], "patch": {"locked_fields": ["time"]}})
    state = change(store, state, "track", {"track": 0})
    state = save_grid(state, {"bpm": 90.0, "origin_us": 0})
    plan = make_plan(state, store.directory(state["id"]), RhythmRequest(source="manual"))
    assert all(
        not v["actionable"] and "закреплённое время другой дорожки" in v["blocked_reason"]
        for v in plan["variants"]
    )
    state = save_grid(state, {"bpm": 120.0, "meter": "3/4", "origin_us": 0})
    with pytest.raises(ValueError, match="Размер и затакт общие"):
        make_plan(state, store.directory(state["id"]), RhythmRequest(source="manual"))


def test_automatic_rhythm_uses_measured_pulse_with_a_manual_anchor(audio_project):
    store, state, _ = audio_project
    anchor = {"beat": {"num": 0, "den": 1}, "time_us": 1_200_000}
    state = change(store, state, "sync", {"anchors": [anchor]})
    selected = [e for e in events_with_time(state) if e["track"] == state["selected_track"]]
    for i, event in enumerate(selected):
        start = 1_200_000 + i * 312_500
        state["timing"][event["id"]] = {"onset_us": start, "offset_us": start + 250_000}
    directory = store.directory(state["id"])
    plan = make_plan(state, directory, RhythmRequest(source="manual", auto_grid=True))
    assert plan["grid"]["bpm"] == 96 and plan["grid"]["origin_us"] == anchor["time_us"]
    assert plan["variants"][0]["actionable"]
    applied = apply_plan(state, directory, {"plan_id": plan["id"], "variant": 0})
    assert anchor in applied["anchors"] and applied["manual_sync_override"]
    assert [e["onset_us"] for e in events_with_time(applied) if e["track"] == 0 and not e["tie"]] == [
        1_200_000 + i * 312_500 for i in range(len(selected))
    ]
