"""Absolute numbering, keyframe matching and rejection for steep views."""

import cv2
import numpy as np
import pytest

from scripts.vision_fixture import board_frame, calibration
from tab_refiner import neck_detection as neck
from tab_refiner.vision import BoardTracker, Calibration, TrackingConfig, project_points


def test_hidden_octave_needs_both_groups_of_strong_markers():
    dots = [(i, 5, 90) for i in (2, 4, 6, 12, 14, 16)]
    assert neck.inlay_start(dots, 19) == 3
    assert neck.inlay_start(dots[:-2], 19) is None
    assert neck.inlay_start(dots + [(7, 3, 80)], 19) is None
    assert neck.inlay_start(dots + [(7, 45, 47)], 19) == 3
    assert neck.inlay_start([(i, 5, 90) for i in (2, 4, 6, 8, 10)], 19) is None
    assert neck.inlay_start(dots, 23) is None


def perspective_peaks():
    # A run with fingers hiding the middle. The first three and distant
    # wires independently constrain perspective and fret numbering.
    frets = np.delete(np.arange(17), [3, 4, 5, 6])
    z = 1 - 2.0 ** (-frets / 12.0)
    x = np.rint(44 + 1440 * z / (1 + 2 * z)).astype(int)
    slope = 0.36 + (x - x[0]) * 0.001
    strength = np.full(len(x), 32.0)
    strength[0] = 54
    return frets, x, slope, strength


def test_oblique_projective_fit_and_missing_evidence():
    frets, x, slopes, energy = perspective_peaks()
    indices, numbers = neck.perspective_run(x, slopes, energy)
    assert len(indices) >= 10
    assert np.array_equal(frets[indices], numbers)
    assert neck.perspective_run(x, np.zeros_like(slopes), energy) is None
    assert neck.perspective_run(x, slopes, energy * 0.1) is None
    assert neck.perspective_run(x[:6], slopes[:6], energy[:6]) is None


@pytest.mark.parametrize("mirror", [False, True])
def test_nut_brightness_and_two_frame_consensus(monkeypatch, mirror):
    _, x, slope, strength = perspective_peaks()
    image = np.zeros((360, 640), np.uint8)
    edges = np.array([[120.0, 0.045], [163.0, -0.01]])
    to_source = np.eye(2, 3)
    direction = -1 if mirror else 1
    if mirror:
        x = 639 - x[::-1]
        slope = -slope[::-1]
        strength = strength[::-1]
        edges[:, 1] *= -1
    monkeypatch.setattr(neck, "string_band", lambda *args, **kwargs: (image, to_source, edges, 0.06))
    monkeypatch.setattr(neck, "wire_peaks", lambda *args, **kwargs: (x, slope, strength))
    assert neck.perspective_grid(image, 6) is None
    if mirror:
        image[:, 575:] = 195
    else:
        image[:, :65] = 195
    result = neck.perspective_grid(image, 6)
    assert result and result[2:] == (0, direction)
    assert neck.stable_grid([(0, image)], 6, neck.perspective_grid) is None
    assert neck.stable_grid([(0, image), (200000, image)], 6, neck.perspective_grid) is None
    pair = neck.stable_grid([(0, image), (33000, image)], 6, neck.perspective_grid)
    assert pair and pair["anchor"] == pair["number"]


def test_absolute_registration_discards_occlusion_and_rechecks_keyframe():
    tracker = BoardTracker(TrackingConfig(keyframe_relative=True))
    original, matrix = board_frame(0)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    key = Calibration.model_validate(calibration(matrix))
    assert tracker.reset(gray, 0, key, 24)["valid"]
    hidden = gray.copy()
    hidden[:, :400] = 0
    for t, image in [(50000, hidden), (100000, np.zeros_like(gray))]:
        rejected = tracker.update(image, t)
        assert not rejected["valid"] and rejected["matrix"] is None
    moved, truth = board_frame(18)
    recovered = tracker.update(cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY), 150000)
    assert recovered["valid"] and recovered["calibration_id"] == key.id
    probes = [[0, 0], [0.25, 0.5], [0.5, 1]]
    measured = project_points(recovered["matrix"], probes)
    assert np.max(np.abs(measured - project_points(truth, probes)) * [720, 400]) < 1
    assert tracker.previous is gray
    # A changed key fully replaces the former reference.
    next_key = Calibration.model_validate(calibration(truth, 200000))
    tracker.reset(cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY), 200000, next_key, 24)
    assert tracker.update(gray, 250000)["calibration_id"] == next_key.id


def test_later_primary_number_takes_priority_over_earlier_inlays(monkeypatch):
    image = np.zeros((360, 640), dtype=np.uint8)
    numbers = np.arange(12)
    x = 0.1 + 1.1 * (1.0 - 2.0 ** (-numbers / 12))
    points = np.array([[[u, 0.55], [u, 0.4]] for u in x])

    def sample(i):
        return numbers, points, i, 1

    def detect(frame, strings, axes=("primary",)):
        if axes == ("inlays",):
            return sample(3)
        return sample(4 if frame[0, 0] else None)

    monkeypatch.setattr(neck, "frame_grid", detect)
    first = [(0, image), (33000, image)]
    fallback = neck.propose(first, 6)
    assert fallback["number"] == fallback["anchor"] + 3
    confirmed = neck.propose(first + [(400000, image + 1), (433000, image + 1)], 6)
    assert confirmed["pts_us"] == 433000
    assert confirmed["number"] == confirmed["anchor"] + 4


def test_bright_ridge_requires_contrast_and_reports_real_offset():
    from benchmarks.camera_coverage import nut_offset

    image = np.full((100, 200), 20, dtype=np.uint8)
    matrix = [[1, 0, 0.5], [0, 0.5, 0.25], [0, 0, 1]]
    assert nut_offset(image, matrix) is None
    image[:, 102:105] = 200
    assert abs(nut_offset(image, matrix)) == pytest.approx(3)
    matrix[0][2] = 0.02
    assert nut_offset(image, matrix) is None


def test_reference_free_report_checks_source_and_preserves_pitch_boundaries(tmp_path):
    import hashlib
    import json

    from benchmarks.camera_coverage import summary

    source = tmp_path / "source.mp4"
    source.write_bytes(b"sample")
    note = {
        "observation_id": "obs-1",
        "onset_us": 50,
        "offset_us": 70,
        "midi": 65,
        "string": 1,
        "fret": 1,
        "review": None,
    }
    data = {
        "phrase": {"notes": [note], "excluded": []},
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    (tmp_path / "data.json").write_text(json.dumps(data), encoding="utf8")
    output = tmp_path / "output.json"
    changed = {**note, "string": 2, "fret": 6}

    def measure():
        output.write_text(
            json.dumps([{"status": "applied"}, {"notes": [changed], "excluded": []}]), encoding="utf8"
        )
        return summary(tmp_path)

    assert measure()["position_changes"] == 1
    changed["onset_us"] += 10
    assert measure()["position_changes"] == 0
    assert measure()["same_pitch_and_times"] == 0
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="another recording"):
        measure()
