import numpy as np
import pytest

from benchmarks.mediapipe_geometry import FINGERS, NeckProjection, TemporalLandmarks, contact, unknown
from benchmarks.mediapipe_metrics import fixed_pitch_path
from benchmarks.mediapipe_runtime import model_bytes, normalise_landmarks
from tab_refiner.vision import fret_x, plane_point, project_points


def geometry(mirror=False, error=2.0, exclusions=()):
    matrix = np.asarray([[0.9, -0.08, 0.13], [0.18, 0.16, 0.24], [0.1, 0.05, 1.0]])
    if mirror:
        matrix = np.asarray([[-1, 0, 1], [0, 1, 0], [0, 0, 1]]) @ matrix
    frame = {
        "valid": True,
        "matrix": matrix.tolist(),
        "calibration_id": "key",
        "plane_taper": 0.7,
        "geometry_error_px": error,
    }
    calibration = {
        "id": "key",
        "frets": [{"fret": 0, "role": "fit"}, {"fret": 24, "role": "fit"}],
        "string_positions": [0, 0.14, 0.33, 0.55, 0.78, 1],
        "exclusions": list(exclusions),
        "mirrored": mirror,
        "handedness": "right",
    }
    return frame, calibration, NeckProjection(frame, calibration, 1920, 1080)


@pytest.mark.parametrize("mirror", [False, True])
def test_projection_respects_taper_nonuniform_strings_and_mirroring(mirror):
    frame, calibration, neck = geometry(mirror)
    x = float((fret_x(7) + fret_x(8)) / 2)
    point = project_points(frame["matrix"], [[x, calibration["string_positions"][2] * (1 + 0.7 * x)]])[0]
    pairs = neck.tip_pairs(point, "index")
    assert {(p["string"], p["physical_fret"]) for p in pairs} == {(3, 8)}
    at_line = np.asarray(project_points(frame["matrix"], [plane_point(7, 0.33, 0.7)])[0])
    assert neck.fret_cells(at_line) == [7, 8]
    left, top, right, bottom = neck.roi()
    assert 0 <= left < right <= 1920 and 0 <= top < bottom <= 1080


def test_fret_cell_survives_uncertainty_across_strings():
    frame, _, neck = geometry(error=25.0)
    x = float((fret_x(3) + fret_x(4)) / 2)
    point = project_points(frame["matrix"], [[x, 0.33 * (1 + 0.7 * x)]])[0]
    assert neck.tip_pairs(point, "index") == []
    assert {c["physical_fret"] for c in neck.tip_frets(point, "index")} == {4}


def test_geometry_uncertainty_and_exclusions_suppress_specific_string():
    frame, _, neck = geometry(error=100.0)
    x = float((fret_x(7) + fret_x(8)) / 2)
    point = project_points(frame["matrix"], [[x, 0.33 * (1 + 0.7 * x)]])[0]
    assert neck.tip_pairs(point, "index") == []
    frame, _, neck = geometry(exclusions=({"left": 0, "top": 0, "right": 1, "bottom": 1},))
    assert neck.tip_pairs(point, "index") == []


@pytest.mark.parametrize("mirror", [False, True])
def test_roi_coordinates_and_role_selection(mirror):
    frame, _, neck = geometry(mirror)
    mapped, inside = normalise_landmarks([[0.25, 0.75]] * 20 + [[1.1, 0.5]], (100, 200, 500, 600), 1000, 800)
    np.testing.assert_allclose(mapped[0], [0.2, 0.625])
    assert all(inside[:20]) and not inside[-1]
    x = float((fret_x(7) + fret_x(8)) / 2)
    coords = np.tile([x, -0.4 * (1 + 0.7 * x)], (21, 1))
    for index, (_, tip, joint) in enumerate(FINGERS):
        coords[tip] = coords[joint] = [x, neck.strings[index] * (1 + 0.7 * x)]
    hand = {
        "points": project_points(frame["matrix"], coords).tolist(),
        "in_input": [True] * 21,
        "label": "Right" if mirror else "Left",
        "label_score": 0.98,
    }
    other = {
        "points": [[0.95, 0.95]] * 21,
        "in_input": [True] * 21,
        "label": "Left" if mirror else "Right",
        "label_score": 0.98,
    }
    estimate = neck.role([other, hand])
    assert (
        estimate["status"] == "candidate"
        and estimate["fretting_hand"] == 1
        and estimate["handedness"] == "Left"
    )
    assert {(p["string"], p["physical_fret"]) for p in estimate["tip_candidates"]} >= {(3, 8)}
    assert neck.role([hand, hand])["status"] == "unknown"
    assert neck.role([])["weight"] == 0


def test_temporal_evidence_resets_on_missing_hand_and_geometry():
    raw = {
        "status": "candidate",
        "min_fret": 7,
        "max_fret": 9,
        "handedness": "Left",
        "handedness_score": 0.95,
        "tip_candidates": [{"finger": "index", "string": 3, "physical_fret": 8}],
        "fret_candidates": [{"finger": "index", "physical_fret": 8}],
    }
    temporal = TemporalLandmarks()

    def frame(i, valid=True, key="key"):
        return {
            "valid": valid,
            "matrix": np.eye(3).tolist() if valid else None,
            "source_pts_us": i * 66667,
            "time_us": i * 66667,
            "valid_until_us": (i + 1) * 66667,
            "calibration_id": key,
        }

    assert temporal.update(raw, frame(0))["status"] == "unknown"
    stable = temporal.update(raw, frame(1))
    assert stable["contact"]["candidates"] == [{"string": 3, "physical_fret": 8}]
    assert stable["stable_frets"] == raw["fret_candidates"]
    assert temporal.update(unknown("hidden"), frame(2))["status"] == "unknown"
    assert temporal.update(raw, frame(3))["weight"] == 0
    assert temporal.update(raw, frame(4))["weight"] == 0.5
    assert temporal.update(raw, frame(5, False))["contact"]["status"] == "unknown"
    assert temporal.update(raw, frame(6))["weight"] == 0
    assert temporal.update(raw, frame(7, key="new"))["weight"] == 0
    different_finger = {
        **raw,
        "tip_candidates": [{"finger": "ring", "string": 3, "physical_fret": 8}],
        "fret_candidates": [{"finger": "ring", "physical_fret": 8}],
    }
    changed = temporal.update(different_finger, frame(8, key="new"))
    assert changed["contact"]["status"] == "unknown"
    assert changed["stable_frets"] == []


def test_same_pitch_tip_pool_preserves_open_strings_and_all_playable_options():
    state = {
        "selected_track": 0,
        "fret_count": 24,
        "score": {"tracks": [{"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": 0}]},
    }
    phrase = {"notes": [{"observation_id": "note", "midi": 64, "onset_us": 10_000, "offset_us": 200_000}]}
    features = {"observations": [{"id": "note", "periodicity": 0.99}]}
    report = {
        "frames": [
            {
                "time_us": i * 60_000,
                "valid_until_us": (i + 1) * 60_000,
                "calibration_id": "key",
                "status": "visible_range",
                "weight": 0.5,
                "reason": "range",
                "min_fret": 4,
                "max_fret": 8,
                "contact": contact({(2, 5), (3, 7)}),
            }
            for i in range(4)
        ]
    }
    path = fixed_pitch_path(state, phrase, features, report, use_compatible_tips=True)["note"]
    assert path["compatible_pairs"] == [(2, 5)]
    assert (path["selected"]["string"], path["selected"]["fret"]) == (2, 5)
    assert any((item["string"], item["fret"]) == (1, 0) for item in path["candidates"])
    assert all(item["midi"] == 64 for item in path["candidates"])
    for frame in report["frames"]:
        frame["stable_frets"] = [{"finger": "index", "physical_fret": 5}]
    both = fixed_pitch_path(
        state, phrase, features, report, use_compatible_tips=True, use_compatible_frets=True
    )["note"]
    assert all(c["components"]["fret_proximity"] == 0 for c in both["candidates"])
    for frame in report["frames"]:
        frame["contact"] = contact()
    fret_only = fixed_pitch_path(
        state, phrase, features, report, use_compatible_frets=True, protect_open=False
    )["note"]
    assert fret_only["fret_compatible_pairs"] == [(2, 5)]
    assert fret_only["fret_evidence_time_us"] == 60_000
    assert (fret_only["selected"]["string"], fret_only["selected"]["fret"]) == (2, 5)
    assert all(c["components"]["contact"] == 0 for c in fret_only["candidates"])
    assert any((c["string"], c["fret"]) == (1, 0) for c in fret_only["candidates"])
    protected = fixed_pitch_path(
        state, phrase, features, report, use_compatible_frets=True, protect_open=True
    )["note"]
    assert protected["fret_compatible_pairs"] == [(2, 5)]
    assert all(c["components"]["fret_proximity"] == 0 for c in protected["candidates"])
    assert (protected["selected"]["string"], protected["selected"]["fret"]) == (1, 0)
    higher_phrase = {"notes": [{**phrase["notes"][0], "midi": 66}]}
    for frame in report["frames"]:
        frame["stable_frets"] = [{"finger": "index", "physical_fret": 7}]
    fretted = fixed_pitch_path(state, higher_phrase, features, report, use_compatible_frets=True)["note"]
    assert fretted["fret_compatible_pairs"] == [(2, 7)]
    assert fretted["selected"]["components"]["fret_proximity"] < 0
    report["frames"][1].update(status="unknown", weight=0.0)
    broken = fixed_pitch_path(state, phrase, features, report, use_compatible_frets=True)["note"]
    assert broken["raw_frets"] == [] and broken["fret_evidence_time_us"] is None
    missing = fixed_pitch_path(state, phrase, features, None, use_compatible_tips=True)["note"]
    assert missing["raw_pairs"] == [] and all(c["components"]["contact"] == 0 for c in missing["candidates"])


def test_rejects_unverified_model(tmp_path):
    path = tmp_path / "unknown.task"
    path.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="pinned official model"):
        model_bytes(path)
