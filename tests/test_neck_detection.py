from threading import Event

import cv2
import numpy as np
import pytest

from tab_refiner import neck_detection as neck
from tab_refiner.preview_vision import detect


def grid(start=3, direction=1, dy=0):
    numbers = np.arange(10)
    x = 0.1 + 0.8 * (1 - 2 ** (-numbers / 12))
    if direction < 0:
        x = 1 - x
    points = np.array([[[v, 0.6 + dy], [v, 0.4 + dy]] for v in x])
    return numbers, points, start, direction


def detect_pair(monkeypatch, *grids, step=33000):
    observations = iter(grids * 2)  # Replay the same detections on the fallback pass.
    monkeypatch.setattr(neck, "frame_grid", lambda *_: next(observations))
    image = np.zeros((540, 960), dtype=np.uint8)
    return neck.propose([(i * step, image) for i in range(len(grids))], 6)


def test_control_endpoints_and_mirrored_orientation(monkeypatch):
    left = grid(direction=-1)
    proposal = detect_pair(monkeypatch, left, left)
    cal, quality = neck.calibration_for(proposal, proposal["number"], "asset", 6, reverse=True)
    assert cal.mirrored
    assert cal.frets[0].first.y < cal.frets[0].last.y
    assert [line.fret for line in cal.frets] == list(range(3, 13))
    assert len(quality["check_errors_px"]) == 4
    assert max(quality["check_errors_px"]) < 0.01
    assert [line["fret"] for line in quality["grid"]["frets"]] == list(range(3, 13))


@pytest.mark.parametrize("second", [None, 4])
def test_one_number_required_if_markers_disagree(monkeypatch, second):
    proposal = detect_pair(monkeypatch, grid(), grid(second))
    assert proposal["number"] is None
    cal, _ = neck.calibration_for(proposal, proposal["anchor"] + 5, "asset", 4)
    assert cal.frets[0].fret == 5 and cal.frets[-1].fret == 14
    assert cal.string_count == 4


def test_motion_cut_and_occlusion_do_not_authorize_video(monkeypatch):
    assert detect_pair(monkeypatch, grid(), grid(dy=0.12)) is None
    assert detect_pair(monkeypatch, grid(), grid(), step=200000) is None
    assert detect_pair(monkeypatch, grid(), None) is None
    monkeypatch.undo()
    assert neck.frame_grid(np.zeros((300, 600), np.uint8), 4) is None
    assert detect(None, {"frames_us": [], "duration_us": 500000}, 6, 300000, Event()) is None


def test_equal_temperament_with_two_hidden_wires():
    labels = np.delete(np.arange(21), [9, 10])
    x = np.rint(30 + 850 * (1 - 2 ** (-labels / 12))).astype(int)
    indices, found = neck.lattice(x, np.zeros(len(x)))
    assert np.array_equal(found, labels[indices])
    assert len(indices) >= 18


def test_recovery_preserves_wire_numbers_and_keeps_untracked_gap(monkeypatch):
    from tab_refiner.preview_vision import inset_proposal, lost_before_music

    first = grid()
    proposal = detect_pair(monkeypatch, first, first)
    assert inset_proposal(proposal) is None
    proposal["points"][0][0][0] = 0.01
    retry = inset_proposal(proposal)
    cal, _ = neck.calibration_for(retry, retry["number"], "asset", 6)
    assert cal.frets[0].fret == 4
    assert cal.frets[-1].fret == 12
    assert proposal["numbers"][0] == 0
    tracking = {"frames": [{"time_us": 0, "valid": True}, {"time_us": 50000, "valid": False}]}
    assert lost_before_music(tracking, 100000)
    tracking["frames"].append({"time_us": 120000, "valid": True})
    assert not lost_before_music(tracking, 100000)


def board(strings, angle, mirror):
    image = np.full((540, 960), 125, np.uint8)
    x = np.rint(70 + 1060 * (1 - 2.0 ** (-np.arange(25) / 12))).astype(int)
    cv2.rectangle(image, (70, 220), (875, 310), 27, -1)
    for y in np.linspace(226, 304, strings).astype(int):
        cv2.line(image, (70, y), (920, y), 135, 1, cv2.LINE_AA)
    for i, u in enumerate(x):
        cv2.line(image, (u, 220), (u, 310), 210, 2)
        if i in (3, 5, 7, 9, 12, 15, 17, 19, 21):
            for y in [240, 290] if i == 12 else [265]:
                cv2.circle(image, ((x[i - 1] + u) // 2, y), 4, 200, -1)
    for y in np.linspace(226, 304, strings).astype(int):
        cv2.line(image, (70, y), (930, y), 140, 2, cv2.LINE_AA)
    rotation = cv2.getRotationMatrix2D((480, 270), angle, 1.0)
    image = cv2.warpAffine(image, rotation, (960, 540))
    xy = np.array([[[u, 304.0], [u, 226.0]] for u in x])
    xy = cv2.transform(xy, rotation)
    if mirror:
        xy[:, :, 0] = 959 - xy[:, :, 0]
        image = cv2.flip(image, 1)
    return image, xy


@pytest.mark.parametrize("strings", [4, 6])
@pytest.mark.parametrize("angle", [0, 8, -12])
@pytest.mark.parametrize("mirrored", [True, False])
def test_rendered_board_endpoints(strings, angle, mirrored):
    image, truth = board(strings, angle, mirrored)
    proposal = neck.propose([(0, image), (16667, image)], strings)
    assert proposal and proposal["number"] is not None
    calibration, quality = neck.calibration_for(proposal, proposal["number"], "fixture", strings)
    assert calibration.mirrored is mirrored
    lines = quality["grid"]["frets"]
    assert lines[0]["fret"] == 0 and lines[-1]["fret"] >= 23
    for line in lines:
        measured = np.array(line["points"]) * [960, 540]
        errors = np.linalg.norm(measured - truth[line["fret"]], axis=1)
        assert max(errors) < 6.5
