from copy import deepcopy
from threading import Event

import numpy as np
import pytest

from tab_refiner.fusion import (
    AnalysisConfig,
    candidate_states,
    foreground_range,
    range_evidence,
    rectify_neck,
    save_hand_range,
    search_paths,
)
from tab_refiner.media import Cancelled


def example(capo=0):
    state = {
        "selected_track": 0,
        "fret_count": 24,
        "score": {"tracks": [{"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": capo}]},
        "assets": [
            {
                "id": "video",
                "status": "ready",
                "has_video": True,
                "duration_us": 1000000,
                "offset_us": 100000,
                "scale": 0.5,
            }
        ],
    }
    group = {"base_midi": 72, "string": 1, "fret": 8 - capo, "locked_fields": []}
    group["members"] = [group.copy()]
    observation = {"midi": 72.0, "periodicity": 0.99, "alternatives": [{"midi": 71.0}]}
    return state, group, observation


def tracking():
    return {
        "asset_id": "video",
        "calibrations": [{"id": "key", "frets": [{"fret": f, "role": "fit"} for f in (0, 24)]}],
        "frames": [
            {
                "time_us": t,
                "valid_until_us": t + 100000,
                "valid": True,
                "matrix": np.eye(3).tolist(),
                "calibration_id": "key",
            }
            for t in range(100000, 600000, 100000)
        ],
    }


def mark(state, lo=12, hi=16):
    return save_hand_range(
        state,
        {
            "asset_id": "video",
            "track": 0,
            "start_pts_us": 0,
            "end_pts_us": 1000000,
            "min_fret": lo,
            "max_fret": hi,
        },
    )


def test_hand_ranges_validate_bounds_overlaps_and_source_identity():
    state, _, _ = example()
    mark(state)
    with pytest.raises(ValueError, match="перекрываться"):
        mark(state)
    bad = deepcopy(state["vision"]["hand_ranges"][0])
    bad["max_fret"] = 30
    with pytest.raises(ValueError):
        save_hand_range(state, bad)
    with pytest.raises(ValueError):
        AnalysisConfig(fusion="manual")
    save_hand_range(state, {"remove_id": state["vision"]["hand_ranges"][0]["id"]})
    assert not state["vision"]["hand_ranges"]


def test_pts_time_transform_and_continuous_geometry_are_required():
    state, _, _ = example()
    mark(state)
    t = tracking()
    assert range_evidence(state, t, 150000, 590000)["weight"] == 1
    assert range_evidence(state, t, 0, 200000)["weight"] == 0
    assert range_evidence(state, t, 550000, 650000)["weight"] == 0
    t["frames"][2].update(valid=False, matrix=None)
    assert range_evidence(state, t, 150000, 450000)["weight"] == 0
    t = tracking()
    t["calibrations"][0]["frets"][-1]["fret"] = 10
    assert range_evidence(state, t, 150000, 450000)["weight"] == 0


def test_multiple_marks_inside_one_note_are_unknown():
    state, _, _ = example()
    save_hand_range(
        state,
        {
            "asset_id": "video",
            "track": 0,
            "start_pts_us": 0,
            "end_pts_us": 500000,
            "min_fret": 2,
            "max_fret": 5,
        },
    )
    save_hand_range(
        state,
        {
            "asset_id": "video",
            "track": 0,
            "start_pts_us": 500000,
            "end_pts_us": 1000000,
            "min_fret": 12,
            "max_fret": 15,
        },
    )
    assert range_evidence(state, tracking(), 200000, 450000)["weight"] == 0


def test_physical_capo_open_strings_and_tied_member_locks():
    state, group, obs = example(capo=2)
    visual = {"weight": 1.0, "min_fret": 12, "max_fret": 16}
    choices = candidate_states(state, group, obs, visual)
    assert next(c for c in choices if c.get("string") == 2 and c.get("midi") == 72)["physical_fret"] == 13
    group["members"].append({**group["members"][0], "locked_fields": ["string", "fret"]})
    choices = candidate_states(state, group, obs, visual)
    assert all(c["kind"] != "note" or (c["string"], c["fret"]) == (1, 6) for c in choices)
    obs["midi"] = 66.0
    group["members"] = [{**group["members"][0], "locked_fields": []}]
    choices = candidate_states(state, group, obs, visual)
    assert (
        next(c for c in choices if c.get("string") == 1 and c.get("midi") == 66)["components"]["visual"] == 0
    )


def test_beam_preserves_alternatives_unknown_and_soft_large_jumps():
    state, group, obs = example()
    candidates = candidate_states(state, group, obs, {"weight": 1.0, "min_fret": 12, "max_fret": 16})
    segments = [{"onset_us": t, "candidates": candidates} for t in (0, 500000, 1000000)]
    paths = search_paths(segments, Event())
    assert len(paths) == 3 and all(len(p["steps"]) == 3 for p in paths)
    best = candidates[paths[0]["steps"][0]["candidate_index"]]
    assert (best["string"], best["fret"]) == (2, 13)
    assert {c["kind"] for c in candidates} == {"note", "unknown", "noise"}
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        search_paths(segments, cancel)


def test_motion_is_experimental_unknown_at_rest_and_not_contact():
    rng = np.random.default_rng(438)
    background = rng.integers(20, 130, (96, 512), dtype=np.uint8)
    assert foreground_range(background, background, 0, 24)["status"] == "unknown"
    current = background.copy()
    current[10:85, 220:300] = 220
    motion = foreground_range(background, current, 0, 24)
    assert motion["status"] == "experimental_motion" and motion["weight"] == 0
    assert motion["min_fret"] < motion["max_fret"]
    assert foreground_range(background, np.zeros_like(background), 0, 24)["weight"] == 0
    image = rectify_neck(background, np.eye(3), 0, 12)
    assert image.shape == (96, 512)


@pytest.mark.parametrize("tuning", [[43, 38, 33, 28], [43, 38, 33, 28, 23], [64, 59, 55, 50, 45, 40]])
def test_candidates_cover_every_instrument_string_and_physical_fret_limit(tuning):
    state, group, observation = example(capo=2)
    state["score"]["tracks"][0]["tuning"] = tuning
    observation["midi"] = min(tuning) + 7
    group.update(base_midi=min(tuning) + 7, string=len(tuning), fret=5)
    group["members"] = [group.copy()]
    candidates = candidate_states(state, group, observation, {"weight": 0.0})
    heard = [c for c in candidates if c["kind"] == "note" and c["midi"] == round(observation["midi"])]
    assert any(c["string"] == len(tuning) and c["fret"] == 5 for c in heard)
    assert all(1 <= c["string"] <= len(tuning) and c["fret"] + 2 <= 24 for c in heard)


def test_bounded_candidates_keep_at_least_one_pair_from_each_pitch_source():
    state, group, obs = example()
    group.update(base_midi=64, fret=0)
    group["members"] = [group.copy()]
    obs.update(midi=65.0, alternatives=[63, 62, 61])
    candidates = candidate_states(state, group, obs, {"weight": 0.0})
    assert len(candidates) <= 24
    assert {c["midi"] for c in candidates if c["kind"] == "note"} == {61, 62, 63, 64, 65}
