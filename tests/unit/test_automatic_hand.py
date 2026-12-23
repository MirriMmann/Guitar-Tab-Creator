from copy import deepcopy

import numpy as np
import pytest

from tab_refiner.automatic_hand import (
    TemporalHand,
    automatic_range_evidence,
    detect_edge_hand,
    detect_hand,
    unknown,
)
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


def test_automatic_mode_creates_tracking_and_ignores_manual_ranges_for_staleness():
    assert AnalysisConfig(fusion="auto").tracking_id is None
    with pytest.raises(ValueError):
        AnalysisConfig(fusion="manual")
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


def maple_neck():
    from tab_refiner.automatic_hand import NECK_MARGIN

    neck = np.full((192, 512, 3), (66, 70, 65), np.uint8)
    top = round(NECK_MARGIN / (1 + 2 * NECK_MARGIN) * 191)
    bottom = 192 - top
    neck[top:bottom] = (151, 177, 195)
    neck[top:bottom:16] = (92, 108, 117)
    neck[top:bottom, ::48] = (125, 129, 136)
    return neck, top, bottom


@pytest.mark.parametrize("from_below", [False, True])
def test_darker_stationary_fingers_cross_light_neck_edge(from_below):
    neck, top, _ = maple_neck()
    neck[top - 24 : top + 65, 255:279] = (110, 122, 151)
    neck[top - 24 : top + 57, 286:308] = (112, 128, 157)
    if from_below:
        neck = np.ascontiguousarray(neck[::-1])
    estimate = detect_edge_hand(neck, 3, 19, np.linspace(0, 1, 4))
    assert estimate["status"] == "candidate"
    assert estimate["min_fret"] <= 10 <= estimate["max_fret"]
    assert estimate["contact"]["status"] == "unknown"


@pytest.mark.parametrize("distractor", ["outside", "stain", "wood", "broad"])
def test_skin_colour_without_a_bounded_crossing_stays_unknown(distractor):
    neck, top, bottom = maple_neck()
    if distractor == "outside":
        neck[: top - 1, 255:310] = (110, 122, 151)
    if distractor == "stain":
        neck[top + 12 : bottom - 12, 255:310] = (110, 122, 151)
    if distractor == "broad":
        neck[:, 80:420] = (110, 122, 151)
    estimate = detect_edge_hand(neck, 3, 19, np.linspace(0, 1, 4))
    assert estimate["status"] == "unknown"
    assert estimate["weight"] == 0


@pytest.mark.parametrize("interruption", ["one_missing_hand", "two_missing_hand", "geometry", "new_position"])
def test_recovery_requires_fresh_visible_samples_and_never_fills_loss(interruption):
    estimate = detect_hand(image(), 0, 12, np.linspace(0, 1, 6))
    temporal = TemporalHand()
    for i in range(3):
        visible = temporal.update(estimate, frame(i))
    assert visible["weight"] == 0.5
    geometry = {"valid": False, "matrix": None} if interruption == "geometry" else {}
    missed = temporal.update(unknown("occluded"), frame(3, **geometry))
    assert missed["weight"] == 0
    index = 4
    if interruption == "two_missing_hand":
        assert temporal.update(unknown("occluded"), frame(index))["weight"] == 0
        index += 1
    if interruption == "new_position":
        estimate = {**estimate, "min_fret": 0, "max_fret": 3}
    assert temporal.update(estimate, frame(index))["weight"] == 0
    recovered = temporal.update(estimate, frame(index + 1))
    if interruption == "one_missing_hand":
        assert recovered["weight"] == 0.5
    else:
        assert recovered["weight"] == 0
        assert temporal.update(estimate, frame(index + 2))["weight"] == 0.5


def test_camera_motion_in_tracked_plane_keeps_physical_fret_range():
    import cv2

    from tab_refiner.automatic_hand import NECK_MARGIN, observe_hand
    from tab_refiner.vision import fret_x

    neck, top, _ = maple_neck()
    neck[top - 24 : top + 65, 255:279] = (110, 122, 151)
    neck[top - 24 : top + 57, 286:308] = (112, 128, 157)
    lo, hi = 3, 19
    sx = 511 / (fret_x(hi) - fret_x(lo))
    sy = 191 / (1 + 2 * NECK_MARGIN)
    plane_to_neck = np.array([[sx, 0, -sx * fret_x(lo)], [0, sy, sy * NECK_MARGIN], [0, 0, 1]])
    calibration = {
        "frets": [{"fret": f, "role": "fit"} for f in (lo, hi)],
        "string_positions": np.linspace(0, 1, 4).tolist(),
    }
    normalize = np.diag([1 / 720, 1 / 400, 1])
    ranges = []
    for angle, translation in [(0, (90, 70)), (9, (125, 105)), (-8, (67, 72))]:
        affine = cv2.getRotationMatrix2D((256, 96), angle, 0.9)
        affine[:, 2] += translation
        camera = cv2.warpAffine(neck, affine, (720, 400))
        matrix = normalize @ np.vstack([affine, [0, 0, 1]]) @ plane_to_neck
        result = observe_hand(camera, {"matrix": matrix.tolist()}, calibration)
        assert result["status"] == "candidate"
        ranges.append((result["min_fret"], result["max_fret"]))
    assert ranges == [ranges[0]] * 3
