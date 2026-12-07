import json
from threading import Event
from uuid import uuid4

from test_rhythm_workflow import change

from scripts.expressive_fixture import create
from tab_refiner.analysis import load_analysis, review_proposal, run_analysis
from tab_refiner.domain import events_with_time
from tab_refiner.fusion import AnalysisConfig
from tab_refiner.gp import call_worker
from tab_refiner.media import prepare_media

pytest_plugins = ["test_analysis"]


def test_actual_pcm_bend_review_exact_curve_locks_and_undo(audio_project):
    store, state, asset = audio_project
    directory = store.directory(state["id"])
    folder = directory / "assets" / asset["id"]
    truth = create(folder / "expressive.wav")
    meta = prepare_media(folder / "expressive.wav", folder, Event(), lambda *a: None)
    new_asset = {**asset, **meta, "source_file": "expressive.wav"}
    state = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "fixture"},
        lambda s: {**s, "assets": [new_asset]},
        "Fixture",
    )
    notes = [e for e in events_with_time(state) if e["track"] == 0]
    for i, (note, target) in enumerate(zip(notes, truth)):
        patch = {"onset_us": target["onset_us"], "offset_us": target["offset_us"]}
        if i == 0:
            patch["fret"] = 0
        state = change(store, state, "note", {"id": note["id"], "patch": patch})
    result = run_analysis(
        store,
        state,
        asset["id"],
        AnalysisConfig(techniques=True),
        0,
        4000000,
        str(uuid4()),
        Event(),
        lambda *a: None,
    )
    proposals = [p for p in result["proposals"] if p["kind"] == "technique"]
    assert len(proposals) == 1 and proposals[0]["technique"] == "bend"
    proposal = proposals[0]
    assert abs(proposal["measurement"]["depth_cents"] - 200) < 25
    assert len(proposal["measurement"]["curve"]) > 60
    payload = {
        "analysis_id": result["id"],
        "proposal_id": proposal["id"],
        "decision": "accept",
        "choice": "notation",
    }
    accepted = store.change(
        state["id"],
        state["revision"],
        str(uuid4()),
        {"kind": "review"},
        lambda s: review_proposal(s, directory, payload),
        "Technique",
    )
    assert accepted["technique_measurements"][notes[0]["id"]]["measurement"] == proposal["measurement"]
    assert accepted["score"]["events"][0]["base_midi"] == 64
    assert accepted["score"]["events"][0]["bend_points"][-1]["cents"] == 200
    assert call_worker("export", score_json=accepted["score"]["score_json"])["data"]
    assert not load_analysis(directory, result["id"], accepted)["stale"]
    undone = change(store, accepted, "undo", {})
    assert undone["score"] == state["score"] and not undone.get("technique_measurements")
    locked = change(store, undone, "note", {"id": notes[0]["id"], "patch": {"locked_fields": ["technique"]}})
    repeated = run_analysis(
        store,
        locked,
        asset["id"],
        AnalysisConfig(techniques=True),
        0,
        4000000,
        str(uuid4()),
        Event(),
        lambda *a: None,
    )
    assert repeated["features"]["cache_hit"]
    assert all(not p["actionable"] for p in repeated["proposals"] if p["kind"] == "technique")
    assert json.dumps(locked["score"]) == json.dumps(undone["score"])
