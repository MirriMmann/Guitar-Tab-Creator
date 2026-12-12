from copy import deepcopy

import pytest

from tab_refiner.performance_model import build_performance_model


def note(event_id, track=0, tie=None):
    return {
        "id": event_id,
        "track": track,
        "address": event_id,
        "beat_position": {"num": 0, "den": 1},
        "duration_beats": {"num": 1, "den": 1},
        "base_midi": 64,
        "string": 1,
        "fret": 0,
        "onset_us": 0,
        "offset_us": 500000,
        "locked_fields": ["pitch"],
        "tie_origin": tie,
    }


def fixture():
    project = {
        "id": "p",
        "revision": 7,
        "selected_track": 0,
        "assets": [{"id": "audio"}],
        "events": [note("a"), note("b", tie="a"), note("c"), note("d"), note("e"), note("other", 1)],
    }
    analysis = {
        "id": "run",
        "project_id": "p",
        "input_revision": 7,
        "stale": False,
        "asset_id": "audio",
        "range": {"start_us": 0, "end_us": 2000000},
        "features": {"observations": [{"id": i} for i in ("o1", "o2", "o3")]},
        "matches": [
            {"event_id": "a", "observation_ids": ["o1", "o2"]},
            {"event_id": "c", "observation_ids": ["o2"]},
        ],
        "proposals": [
            {
                "id": "p1",
                "kind": "pitch",
                "event_id": "a",
                "member_ids": ["a", "b"],
                "observation_ids": ["o1"],
                "actionable": False,
                "status": "pending",
            },
            {
                "id": "p2",
                "kind": "unmatched",
                "event_id": "d",
                "member_ids": ["d"],
                "observation_ids": [],
                "actionable": False,
                "status": "pending",
            },
            {
                "id": "p3",
                "kind": "extra_audio",
                "event_id": None,
                "member_ids": [],
                "observation_ids": ["o3"],
                "actionable": False,
                "status": "pending",
            },
        ],
        "fusion": {"segments": [{"event_id": "a"}]},
        "technique_report": {"measurements": [{"event_id": "a"}]},
    }
    return project, analysis


def test_links_preserve_distinctions_and_inputs():
    p, a = fixture()
    before = deepcopy((p, a))
    result = build_performance_model(p, a)
    assert result["schema"] == "performance-model.v1"
    assert result["analysis_id"] == "run"
    assert result["project_revision"] == 7
    assert result["write_authority"] is False
    assert [n["event_id"] for n in result["notes"]] == ["a", "b", "c", "d", "e"]
    assert [n["evidence_root"] for n in result["notes"]] == ["a", "a", "c", "d", "e"]
    assert result["notes"][1]["draft"]["locked_fields"] == ["pitch"]
    evidence = result["evidence"]
    assert evidence["a"]["alignment"] == "matched"
    assert evidence["a"]["observation_ids"] == ["o1", "o2"]
    assert evidence["a"]["proposal_ids"] == ["p1"]
    assert evidence["a"]["fusion_event_id"] == "a"
    assert evidence["a"]["technique_event_id"] == "a"
    assert evidence["d"]["alignment"] == "unmatched"
    assert evidence["e"]["alignment"] == "not_assessed"
    assert result["shared_observation_ids"] == ["o2"]
    assert result["unlinked_observation_ids"] == ["o3"]
    assert result["unlinked_proposal_ids"] == ["p3"]
    assert (p, a) == before
    assert build_performance_model(p, a) == result
    result["notes"][0]["draft"]["locked_fields"].clear()
    assert p["events"][0]["locked_fields"] == ["pitch"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("stale", True),
        ("stale", None),
        ("stale", 0),
        ("project_id", "foreign"),
        ("input_revision", 6),
        ("input_revision", True),
        ("asset_id", "foreign"),
    ],
)
def test_snapshot_mismatch_rejected(field, value):
    p, a = fixture()
    a[field] = value
    with pytest.raises(ValueError):
        build_performance_model(p, a)


def test_reference_integrity():
    p, a = fixture()
    a["matches"][0]["observation_ids"] = ["foreign"]
    with pytest.raises(ValueError):
        build_performance_model(p, a)
    p, a = fixture()
    a["matches"].append(deepcopy(a["matches"][0]))
    with pytest.raises(ValueError):
        build_performance_model(p, a)
    p, a = fixture()
    a["matches"][0]["event_id"] = "other"
    with pytest.raises(ValueError):
        build_performance_model(p, a)
    p, a = fixture()
    a["proposals"][0]["member_ids"] = ["a", "c"]
    with pytest.raises(ValueError):
        build_performance_model(p, a)
    p, a = fixture()
    a["proposals"].append(deepcopy(a["proposals"][0]))
    with pytest.raises(ValueError):
        build_performance_model(p, a)


def test_tie_cycle_and_dangling_link_rejected():
    p, a = fixture()
    p["events"][0]["tie_origin"] = "b"
    with pytest.raises(ValueError):
        build_performance_model(p, a)
    p, a = fixture()
    p["events"][1]["tie_origin"] = "other"
    with pytest.raises(ValueError):
        build_performance_model(p, a)
