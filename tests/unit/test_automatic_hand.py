from copy import deepcopy

import numpy as np
import pytest

from tab_refiner.automatic_hand import TemporalHand, automatic_range_evidence, detect_hand
from tab_refiner.fusion import AnalysisConfig, candidate_states, context_fingerprint


def image(left=280, right=340, colour=(100, 145, 200)):
    value = np.full((96, 512, 3), (30, 35, 40), np.uint8)
    value[8:88, left:right] = colour
    return value


def frame(index, **kwargs):
    return {
        "source_pts_us": index * 66667,
        "time_us": index * 66667,
        "valid_until_us": (index + 1) * 66667,
        "calibration_id": "key",
        "valid": True,
        "matrix": np.eye(3).tolist(),
        **kwargs,
    }


@pytest.mark.parametrize("strings", [4, 5, 6])
@pytest.mark.parametrize("colour", [(100, 145, 200), (35, 60, 100)])
def test_static_visible_region_and_occlusion_are_not_contact(strings, colour):
    estimate = detect_hand(image(colour=colour), 0, 12, np.linspace(0, 1, strings))
    assert estimate["status"] == "candidate" and estimate["weight"] == 0
    temporal = TemporalHand()
    assert temporal.update(estimate, frame(0))["weight"] == 0
    assert temporal.update(estimate, frame(1))["weight"] == 0
    result = temporal.update(estimate, frame(2))
    assert result["weight"] == 0.5 and 7 <= result["max_fret"] <= 12
    assert result["contact"]["status"] == "unknown"
    assert all(1 <= s <= strings for s in result["contact"]["occluded_strings"])


@pytest.mark.parametrize("kind", ["gray", "none", "wood", "edge", "two", "tiny"])
def test_ambiguous_or_unobserved_regions_abstain(kind):
    value = image()
    if kind == "gray":
        value = value[:, :, 0]
    if kind == "none":
        value[:] = (30, 35, 40)
    if kind == "wood":
        value[:] = (74, 110, 133)
    if kind == "edge":
        value = image(0, 60)
    if kind == "two":
        value[8:88, 120:180] = (100, 145, 200)
    if kind == "tiny":
        value = image(280, 283)
    assert detect_hand(value, 0, 12, np.linspace(0, 1, 6))["weight"] == 0
    assert detect_hand(value, 0, 12, np.linspace(0, 1, 6))["status"] == "unknown"


@pytest.mark.parametrize("change", ["loss", "gap", "key", "position", "unknown"])
def test_temporal_evidence_never_bridges_loss_or_position_change(change):
    estimate = detect_hand(image(), 0, 12, np.linspace(0, 1, 6))
    temporal = TemporalHand()
    for i in range(3):
        result = temporal.update(estimate, frame(i))
    assert result["weight"] > 0
    f, e = frame(3), deepcopy(estimate)
    if change == "loss":
        f.update(valid=False, matrix=None)
    if change == "gap":
        f.update(source_pts_us=500000, time_us=500000)
    if change == "key":
        f["calibration_id"] = "new"
    if change == "position":
        e.update(min_fret=0, max_fret=3)
    if change == "unknown":
        e["status"] = "unknown"
    assert temporal.update(e, f)["weight"] == 0


def test_note_window_requires_complete_stable_evidence_and_uses_master_time():
    temporal = TemporalHand()
    e = detect_hand(image(), 0, 12, np.linspace(0, 1, 6))
    frames = []
    for i in range(8):
        f = frame(i, time_us=100000 + i * 33333, valid_until_us=100000 + (i + 1) * 33333)
        frames.append(
            {
                **temporal.update(e, f),
                **{k: f[k] for k in ("source_pts_us", "time_us", "valid_until_us", "calibration_id")},
            }
        )
    report = {"frames": frames}
    assert automatic_range_evidence(report, 0, 200000)["weight"] == 0
    assert automatic_range_evidence(report, 100000, 200000)["weight"] == 0
    assert automatic_range_evidence(report, 170000, 320000)["weight"] == 0.5
    assert automatic_range_evidence(report, 170000, 500000)["weight"] == 0
    frames[4]["status"] = "unknown"
    assert automatic_range_evidence(report, 170000, 320000)["weight"] == 0


def test_automatic_mode_requires_tracking_and_ignores_manual_ranges_for_staleness():
    with pytest.raises(ValueError):
        AnalysisConfig(fusion="auto")
    state = {"vision": {"hand_ranges": [], "calibrations": []}}
    auto = context_fingerprint(state, "track", "auto")
    manual = context_fingerprint(state, "track", "manual")
    state["vision"]["hand_ranges"].append({"min_fret": 12})
    assert context_fingerprint(state, "track", "auto") == auto
    assert context_fingerprint(state, "track", "manual") != manual


def test_open_capo_and_each_tied_member_keep_physical_constraints():
    state = {
        "selected_track": 0,
        "fret_count": 24,
        "score": {"tracks": [{"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": 2}]},
    }
    member = {"base_midi": 66, "string": 1, "fret": 0, "locked_fields": []}
    group = {**member, "members": [member]}
    visual = {"weight": 0.5, "min_fret": 12, "max_fret": 16}
    candidates = candidate_states(state, group, {"midi": 66, "periodicity": 0.99, "alternatives": []}, visual)
    opened = next(c for c in candidates if c.get("string") == 1 and c.get("fret") == 0)
    assert opened["components"]["visual"] == 0 and opened["physical_fret"] == 2
    group["members"].append({**member, "string": 2, "fret": 5, "locked_fields": ["string", "fret"]})
    candidates = candidate_states(state, group, {"midi": 66, "periodicity": 0.99, "alternatives": []}, visual)
    assert all(c.get("string") == 2 and c.get("fret") == 5 for c in candidates if c["kind"] == "note")


def test_neighbouring_visible_fingers_form_one_broad_range():
    value = image()
    value[:, 298:308] = (30, 35, 40)
    result = detect_hand(value, 0, 12, np.linspace(0, 1, 6))
    assert result["status"] == "candidate"
    assert result["contact"]["status"] == "unknown"
