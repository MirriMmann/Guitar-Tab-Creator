import json
from contextlib import nullcontext
from fractions import Fraction
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.vision_fixture import board_frame, calibration
from tab_refiner.media import Cancelled
from tab_refiner.video_frames import iter_indexed_frames
from tab_refiner.vision import (
    BoardTracker,
    Calibration,
    TrackingConfig,
    check_cancel,
    feature_mask,
    fit_geometry,
    grid,
    iter_video,
    plane_point,
    project_points,
    sample_video_pts,
)


@pytest.mark.parametrize("frame_period", [1000000 / 60, 1001000000 / 60000])
def test_fixed_sampling_clock_keeps_rate_and_keys_without_drift(frame_period):
    pts = [13600 + round(i * frame_period) for i in range(600)]
    asset = {"frames_us": pts}
    selected = sample_video_pts(asset, 0, pts[-1], TrackingConfig(), set())
    assert 149 <= len(selected) <= 152  # about 150, never the old greedy ~120
    assert selected[0] == pts[0] and selected[-1] == pts[-1]
    for tick in range(150):
        due = (tick * 1000000 + 14) // 15
        if due <= pts[-1]:
            assert next(p for p in pts if p >= due) in selected
    forced = pts[2]
    assert forced not in selected
    assert sample_video_pts(asset, 0, pts[-1], TrackingConfig(), {forced}) == sorted({*selected, forced})


def test_sampling_vfr_boundaries_duplicates_and_empty_range():
    asset = {"frames_us": [13000, 30000, 30000, 87000, 210000, 800000, 900000]}
    assert sample_video_pts(asset, 31000, 800000, TrackingConfig(), {210000}) == [87000, 210000, 800000]
    assert sample_video_pts(asset, 31000, 86000, TrackingConfig(), set()) == []


def test_sampling_matches_timestamp_rounding_and_emits_each_index_once(monkeypatch):
    # Decimal probe timestamps and rational decoder PTS differ by 1 us at ties.
    frame = SimpleNamespace(pts=625, time_base=Fraction(1, 2000000), width=4, height=4)
    frame.reformat = lambda **kwargs: frame
    frame.to_ndarray = lambda: np.zeros((4, 4), np.uint8)
    container = SimpleNamespace(
        streams=SimpleNamespace(video=[SimpleNamespace(time_base=Fraction(1, 2000000))]),
        seek=lambda *args, **kwargs: None,
        decode=lambda stream: iter([frame, frame]),
    )
    monkeypatch.setattr("tab_refiner.video_frames.USE_ISOLATED_DECODER", False)
    monkeypatch.setattr("tab_refiner.video_frames.open_local_media", lambda source: nullcontext(container))
    records = list(
        iter_video(
            "unused", {"source_start_us": 0, "frames_us": [313]}, 313, 313, TrackingConfig(), {313}, Event()
        )
    )
    assert [pts for pts, _ in records] == [313]


def test_indexed_decoder_keeps_original_resolution_for_model_roi(monkeypatch):
    resized = []
    frame = SimpleNamespace(pts=313, time_base=Fraction(1, 1000000), width=1920, height=1080)
    frame.reformat = lambda **kwargs: resized.append(kwargs) or frame
    frame.to_ndarray = lambda: np.zeros((1, 1, 3), np.uint8)
    container = SimpleNamespace(
        streams=SimpleNamespace(video=[SimpleNamespace(time_base=frame.time_base)]),
        seek=lambda *args, **kwargs: None,
        decode=lambda stream: iter([frame]),
    )
    monkeypatch.setattr("tab_refiner.video_frames.USE_ISOLATED_DECODER", False)
    monkeypatch.setattr("tab_refiner.video_frames.open_local_media", lambda source: nullcontext(container))
    assert [pts for pts, _ in iter_indexed_frames("unused", 0, 313, 313, [313], Event())] == [313]
    assert resized == [{"width": 1920, "height": 1080, "format": "rgb24"}]
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        list(iter_indexed_frames("unused", 0, 313, 313, [313], cancel))


def test_projective_frets_controls_and_nonuniform_strings():
    _, matrix = board_frame(0)
    c = Calibration.model_validate(calibration(matrix))
    geometry = fit_geometry(c, 720, 400, 24)
    assert geometry["valid"] and not geometry["control_checked"]
    actual = np.asarray(geometry["grid"]["frets"][6]["points"])
    expected = project_points(matrix, [[1 - 2 ** (-6 / 12), 0], [1 - 2 ** (-6 / 12), 1]])
    assert np.max(abs(actual - expected)) < 1e-6
    assert not np.allclose(
        actual,
        (np.asarray(geometry["grid"]["frets"][0]["points"]) + geometry["grid"]["frets"][-1]["points"]) / 2,
    )
    payload = c.model_dump()
    point = calibration(matrix)["frets"][0]
    point = {
        **point,
        "fret": 6,
        "role": "check",
        "first": dict(zip(("x", "y"), expected[0])),
        "last": dict(zip(("x", "y"), expected[1])),
    }
    payload["frets"].append(point)
    c = Calibration.model_validate(payload)
    assert max(fit_geometry(c, 720, 400, 24)["check_errors_px"]) < 0.001
    payload["frets"][-1]["first"]["x"] += 0.05
    assert not fit_geometry(Calibration.model_validate(payload), 720, 400, 24)["valid"]
    payload = c.model_dump()
    payload["string_positions"] = [0.0, 0.1, 0.3, 0.55, 0.8, 1.0]
    custom = Calibration.model_validate(payload)
    assert (
        np.max(
            abs(
                np.asarray(grid(matrix, custom, 24)["strings"][1]["points"])
                - project_points(matrix, [[0, 0.1], [0.5, 0.1]])
            )
        )
        < 1e-6
    )


def test_mirror_and_string_orientation_are_explicit():
    _, matrix = board_frame(0)
    mirror = np.array([[-1, 0, 1], [0, 1, 0], [0, 0, 1]])
    payload = calibration(mirror @ matrix, strings=4)
    payload["mirrored"] = True
    payload["handedness"] = "left"
    c = Calibration.model_validate(payload)
    fitted = fit_geometry(c, 720, 400, 24)
    assert fitted["valid"]
    assert np.allclose(
        fitted["grid"]["strings"][0]["points"], project_points(mirror @ matrix, [[0, 0], [0.5, 0]]), atol=1e-6
    )
    payload["frets"][1]["first"], payload["frets"][1]["last"] = (
        payload["frets"][1]["last"],
        payload["frets"][1]["first"],
    )
    with pytest.raises(ValueError):
        fit_geometry(Calibration.model_validate(payload), 720, 400, 24)


def test_third_fret_recovers_taper_without_using_independent_check():
    _, matrix = board_frame(0)
    taper = 1.2
    payload = calibration(matrix)
    payload["frets"] = []
    for f in (0, 5, 12, 8):
        a, b = project_points(matrix, [plane_point(f, 0, taper), plane_point(f, 1, taper)])
        payload["frets"].append(
            {
                "fret": f,
                "role": "check" if f == 8 else "fit",
                "first": {"x": float(a[0]), "y": float(a[1])},
                "last": {"x": float(b[0]), "y": float(b[1])},
            }
        )
    fitted = fit_geometry(Calibration.model_validate(payload), 720, 400, 24)
    assert fitted["valid"] and max(fitted["check_errors_px"]) < 0.01
    assert fitted["plane_taper"] == pytest.approx(taper, abs=0.001)


@pytest.mark.parametrize("strings,mirrored", [(6, False), (4, True)])
def test_sequential_frets_refine_one_continuous_perspective_grid(strings, mirrored):
    matrix = np.array([[0.95, 0.02, 0.05], [0.08, -0.15, 0.6], [0.35, 0.02, 1.0]])
    if mirrored:
        matrix = np.array([[-1, 0, 1], [0, 1, 0], [0, 0, 1]]) @ matrix
    taper = 1.2
    payload = calibration(matrix, strings=strings)
    payload["mirrored"] = mirrored

    def line(fret, role="fit"):
        ends = project_points(matrix, [plane_point(fret, p, taper) for p in (0, 1)])
        return {
            "fret": fret,
            "role": role,
            "first": dict(zip(("x", "y"), ends[0])),
            "last": dict(zip(("x", "y"), ends[1])),
        }

    payload["frets"] = [line(0), line(12), line(6, "check")]
    initial = fit_geometry(Calibration.model_validate(payload), 1920, 1080, 24)
    assert max(initial["check_errors_px"]) > 1
    # The user's physical sixth fret is unchanged; it now constrains the model.
    payload["frets"] = [line(fret) for fret in (0, 6, 12, 21)] + [line(9, "check")]
    fitted = fit_geometry(Calibration.model_validate(payload), 1920, 1080, 24)
    assert fitted["valid"]
    assert max(fitted["check_errors_px"]) < 0.01
    assert [f["fret"] for f in fitted["grid"]["frets"]] == list(range(22))
    for fret in fitted["grid"]["frets"]:
        expected = project_points(matrix, [plane_point(fret["fret"], p, taper) for p in (0, 1)])
        assert np.max(np.abs(np.array(fret["points"]) - expected) * [1920, 1080]) < 0.01
    payload["frets"].reverse()
    reordered = fit_geometry(Calibration.model_validate(payload), 1920, 1080, 24)
    assert np.allclose(reordered["matrix"], fitted["matrix"])
    # Independent checks must never pull the fitted grid towards their points.
    payload["frets"][0]["last"]["y"] += 0.03
    rejected = fit_geometry(Calibration.model_validate(payload), 1920, 1080, 24)
    assert not rejected["valid"]
    assert np.allclose(rejected["matrix"], fitted["matrix"])


def test_many_good_frets_cannot_hide_one_conflicting_endpoint():
    matrix = np.array([[0.95, 0.02, 0.05], [0.08, -0.15, 0.6], [0.35, 0.02, 1.0]])
    payload = calibration(matrix)
    payload["frets"] = []
    for fret in range(20):
        a, b = project_points(matrix, [plane_point(fret, p, 0.8) for p in (0, 1)])
        payload["frets"].append(
            {"fret": fret, "first": dict(zip(("x", "y"), a)), "last": dict(zip(("x", "y"), b))}
        )
    payload["frets"][9]["first"]["x"] += 0.025
    fitted = fit_geometry(Calibration.model_validate(payload), 1920, 1080, 24)
    assert fitted["fit_rms_px"] < 7.68
    assert not fitted["valid"]
    error = next(line for line in fitted["line_errors"] if line["fret"] == 9)
    assert error["errors_px"][0] > fitted["endpoint_limit_px"]
    assert json.loads(json.dumps(fitted))["valid"] is False


def test_tracking_accuracy_loss_is_latched_and_keyframe_recovers():
    image, matrix = board_frame(0)
    tracker = BoardTracker(TrackingConfig())
    assert tracker.reset(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 0, Calibration.model_validate(calibration(matrix)), 24
    )["valid"]
    errors = []
    for i in range(1, 30):
        image, truth = board_frame(i)
        result = tracker.update(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), i * 50000)
        assert result["valid"], result
        errors.append(
            np.max(
                np.linalg.norm(
                    (
                        project_points(result["matrix"], [[0, 0], [0.5, 1]])
                        - project_points(truth, [[0, 0], [0.5, 1]])
                    )
                    * [720, 400],
                    axis=1,
                )
            )
        )
    assert max(errors) < 3
    result = tracker.update(np.zeros((400, 720), np.uint8), 1500000)
    assert not result["valid"] and result["matrix"] is None
    image, matrix = board_frame(40)
    assert not tracker.update(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 2000000)["valid"]
    assert tracker.reset(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        2000000,
        Calibration.model_validate(calibration(matrix, 2000000)),
        24,
    )["valid"]


def test_degenerate_geometry_and_cancellation():
    payload = calibration(np.eye(3))
    for line in payload["frets"]:
        line["last"] = line["first"].copy()
    with pytest.raises(ValueError):
        fit_geometry(Calibration.model_validate(payload), 720, 400, 24)
    event = Event()
    event.set()
    with pytest.raises(Cancelled):
        check_cancel(event)


def test_manual_exclusion_follows_the_board_plane():
    _, matrix = board_frame(0)
    payload = calibration(matrix)
    payload["exclusions"] = [{"left": 0.3, "right": 0.5, "top": 0.33, "bottom": 0.48}]
    c = Calibration.model_validate(payload)
    geometry = fit_geometry(c, 720, 400, 24)
    mask = feature_mask((400, 720), matrix, c, geometry["corners"])
    assert mask[160, 260] == 0 and mask[160, 500] > 0
    shift = np.array([[1.0, 0, 0.05], [0, 1.0, 0], [0, 0, 1.0]])
    moved = feature_mask((400, 720), shift @ matrix, c, geometry["corners"])
    assert moved[160, 296] == 0 and moved[160, 536] > 0
