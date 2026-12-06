from threading import Event

import cv2
import numpy as np
import pytest

from scripts.vision_fixture import board_frame, calibration
from tab_refiner.media import Cancelled
from tab_refiner.vision import (
    BoardTracker,
    Calibration,
    TrackingConfig,
    check_cancel,
    feature_mask,
    fit_geometry,
    grid,
    plane_point,
    project_points,
)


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
