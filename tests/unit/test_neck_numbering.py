"""Independent image probes for absolute fret numbering."""

import cv2
import numpy as np
import pytest

from tab_refiner import neck_detection as neck
from tab_refiner.vision import fret_x


def board(*, mirrored=False, nut=True, previous=False, origin=90):
    image = np.full((240, 640), 32, np.uint8)
    n = np.arange(20)
    x = origin + 610 * fret_x(n)
    wires = np.array([[[u, 150], [u, 110]] for u in x])
    for a, b in wires.round().astype(int):
        cv2.line(image, a, b, 128, 1)
    if nut:
        image[110:151, origin - 2 : origin + 3] = 211
    if previous:
        u = round(origin + 610 * float(fret_x(-1)))
        image[110:151, u - 1 : u + 2] = 182
    if mirrored:
        image = cv2.flip(image, 1)
        wires[:, :, 0] = image.shape[1] - 1 - wires[:, :, 0]
    return image, n, wires / image.shape[::-1]


@pytest.mark.parametrize("mirror", [True, False])
def test_nut_must_be_wide_and_terminal(mirror):
    image, n, p = board(mirrored=mirror)
    assert neck.visible_nut(image, n, p)
    assert neck.compact_nut(image, n[2:] - 2, p[2:], 2)
    assert not neck.compact_nut(image, n[2:] - 2, p[2:], 3)
    assert not neck.compact_nut(image, n[6:] - 6, p[6:], 6)
    assert not neck.visible_nut(image, n[1:] - 1, p[1:])
    assert not neck.visible_nut(image, n[:10], p[:10])
    for options in ({"nut": False}, {"previous": True}, {"origin": 30}):
        image, n, p = board(mirrored=mirror, **options)
        assert not neck.visible_nut(image, n, p)
        assert not neck.compact_nut(image, n[2:] - 2, p[2:], 2)


def test_hidden_or_dark_ends_cannot_confirm_a_nut():
    image, n, p = board()
    image[110:130, 87:94] = 32
    assert not neck.visible_nut(image, n, p)
    assert not neck.compact_nut(image, n, p, 0)


def test_narrow_grid_requires_double_inlay_and_surrounding_marks():
    dots = [(3, 1, 75), (5, 5, 57), (10, 83, 12), (13, 5, 100)]
    assert neck.compact_octave(dots, 16) == 2
    assert neck.compact_octave(dots[:-1], 16) is None
    assert neck.compact_octave(dots[1:], 16) is None
    assert neck.compact_octave(dots, 23) is None
    assert neck.compact_octave(dots + [(8, 74, 4)], 16) is None
    assert neck.compact_octave([(n, s, s) for n, _, s in dots], 16) is None


def test_two_distinct_frames_required_and_normal_number_takes_priority(monkeypatch):
    image, n, p = board()
    faint = board(nut=False)[0]

    def detect(frame, strings, axes=("primary",)):
        if axes != ("primary",):
            return None
        return n, p, 2 if frame[0, 0] == 0 else None, 1

    monkeypatch.setattr(neck, "frame_grid", detect)
    sample = [(0, image), (40000, image)]
    confirmed = neck.propose(sample, 6)
    assert confirmed["number"] == confirmed["anchor"]
    assert neck.propose([(0, image), (40000, faint)], 6)["number"] is None
    assert neck.propose([(0, image), (0, image)], 6) is None
    normal = image.copy()
    normal[0, 0] = 0
    preferred = neck.propose(sample + [(220000, normal), (260000, normal)], 6)
    assert preferred["number"] == preferred["anchor"] + 2
    assert preferred["pts_us"] == 260000


def small_neck(mirrored=False):
    im = np.full((280, 700), 38, np.uint8)
    origin = 160
    wires = origin + 455 * fret_x(np.arange(21))
    for y in np.linspace(88, 128, 6):
        cv2.line(im, (origin - 35, round(y)), (530, round(y)), 108, 1)
    for u in wires:
        cv2.line(im, (round(u), 86), (round(u), 130), 204, 1)
    for n in (3, 5, 7, 9, 12, 15, 17):
        x = round((wires[n] + wires[n - 1]) / 2)
        for y in [97, 119] if n == 12 else [108]:
            cv2.circle(im, (x, y), 3, 245, -1)
    im[86:131, origin - 2 : origin + 3] = 225
    if mirrored:
        im = cv2.flip(im, 1)
        wires = im.shape[1] - 1 - wires
    return im, wires


@pytest.mark.parametrize("mirror", [False, True])
def test_compact_grid_recovers_known_wires_at_original_resolution(mirror):
    image, truth = small_neck(mirror)

    def detect(im, n):
        return neck.frame_grid(im, n, ("compact",))

    result = neck.stable_grid([(0, image), (66000, image)], 6, detect)
    assert result is not None and result["number"] is not None
    assert result["mirrored"] == mirror
    assert len(result["numbers"]) >= 14
    offset = result["number"] - result["anchor"]
    for wire, points in zip(result["numbers"], result["points"], strict=True):
        observed = np.mean(points, axis=0)[0] * image.shape[1]
        assert observed == pytest.approx(truth[wire + offset], abs=1.25)
    assert neck.stable_grid([(0, image)], 6, detect) is None
    # Remove the independent terminal ridge while keeping all inlays.
    x = round(truth[0])
    image[:, x - 4 : x + 5] = 38
    assert detect(image, 6) is None


@pytest.mark.parametrize("mirror", [False, True])
def test_partial_band_is_rejected_before_asking_for_a_number(mirror):
    image, n, p = board(nut=False, mirrored=mirror)
    half = p.copy()
    half[:, 1] = (p[:, 0] + p[:, 1]) / 2
    assert not neck.truncated_band(image, p)
    assert neck.truncated_band(image, half)
    direction = -1 if mirror else 1
    frames = [(0, image), (50000, image)]
    assert neck.stable_grid(frames, 6, lambda *_: (n, half, None, direction)) is None
    full = neck.stable_grid(frames, 6, lambda *_: (n, p, None, direction))
    assert full and full["number"] is None
    # One extended line is not enough to reject the full-width solution.
    x = round(p[3, 0, 0] * image.shape[1])
    image[80:112, x] = 200
    assert not neck.truncated_band(image, p)
