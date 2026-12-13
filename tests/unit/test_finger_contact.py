"""Check observable fingertip geometry separately from played-note authority."""

import cv2
import numpy as np
import pytest

from tab_refiner.automatic_hand import NECK_MARGIN, TemporalHand, automatic_range_evidence, edge_skin_mask
from tab_refiner.finger_contact import contact_observation, fingertip_locations, source_resolution
from tab_refiner.vision import fret_x

POSITIONS = [0.08, 0.36, 0.64, 0.92]
LO, HI = 3, 19
EXPECTED_FRET = 10


def fixture(kind="contact", flip=False):
    top = round(NECK_MARGIN / (1 + 2 * NECK_MARGIN) * 191)
    bottom = 192 - top
    image = np.full((192, 512, 3), (65, 70, 64), np.uint8)
    image[top:bottom] = (154, 177, 195)
    row = round(top + POSITIONS[1] * (bottom - top - 1))
    for position in POSITIONS:
        string_row = round(top + position * (bottom - top - 1))
        cv2.line(image, (0, string_row), (511, string_row), (95, 105, 115), thickness=1)
    x = round((np.mean(fret_x([9, 10])) - fret_x(LO)) / (fret_x(HI) - fret_x(LO)) * 511)
    tip = row + 2
    if kind == "off_string":
        tip = row - 7
    if kind == "between_strings":
        tip = row + 9
    if kind == "fret_wire":
        x = round((fret_x(10) - fret_x(LO)) / (fret_x(HI) - fret_x(LO)) * 511)
    if kind == "absent_line":
        image[row, :] = image[row - 3, :]
    skin = (109, 121, 156)
    if kind == "palm":
        cv2.rectangle(image, (x - 42, top - 25), (x + 42, tip), skin, -1)
    else:
        base = top + 13 if kind == "stain" else top - 22
        cv2.rectangle(image, (x - 8, base), (x + 8, tip - 7), skin, -1)
        cv2.ellipse(image, (x, tip - 7), (8, 7), 0, 0, 360, skin, -1)
    if kind == "blur":
        image = cv2.GaussianBlur(image, (17, 17), 0)
    return np.ascontiguousarray(image[::-1] if flip else image)


@pytest.mark.parametrize("flip", [False, True])
def test_isolated_tip_intersects_a_resolved_string_in_one_fret_cell(flip):
    image = fixture(flip=flip)
    mask, top, bottom = edge_skin_mask(image)
    assert fingertip_locations(image, mask, top, bottom, POSITIONS, LO, HI) == {
        (3 if flip else 2, EXPECTED_FRET)
    }


@pytest.mark.parametrize(
    "kind", ["off_string", "between_strings", "fret_wire", "absent_line", "palm", "stain", "blur"]
)
def test_ambiguous_geometry_and_broad_occlusion_do_not_produce_tip(kind):
    image = fixture(kind)
    mask, top, bottom = edge_skin_mask(image)
    assert not fingertip_locations(image, mask, top, bottom, POSITIONS, LO, HI)


def test_interpolation_cannot_make_unresolved_camera_strings_distinct():
    matrix = [[1, 0, 0.1], [0, 0.15, 0.3], [0, 0, 1]]
    assert source_resolution((540, 960, 3), {"matrix": matrix}, 10, 0.36, 0.64)
    assert not source_resolution((65, 960, 3), {"matrix": matrix}, 10, 0.36, 0.64)
    assert not source_resolution((540, 240, 3), {"matrix": matrix}, 10, 0.36, 0.64)
    # In this skewed perspective the next string runs mostly along the
    # previous line. The apparent diagonal distance exaggerates its separation.
    skewed = [[1, 0.2, 0.1], [0, 0.014, 0.3], [0, 0, 1]]
    assert not source_resolution((540, 960, 3), {"matrix": skewed}, 10, 0.36, 0.64)


def estimate(pair=None):
    return {
        "status": "candidate",
        "min_fret": 8,
        "max_fret": 12,
        "contact": contact_observation([1, 2], {pair} if pair else ()),
    }


def frame(i, key="key"):
    at = i * 50_000
    return {
        "source_pts_us": at,
        "time_us": at,
        "valid_until_us": at + 50_000,
        "valid": True,
        "matrix": np.eye(3).tolist(),
        "calibration_id": key,
    }


def test_tip_needs_repetition_in_fresh_frames_and_is_displayed_inside_note():
    tracker = TemporalHand()
    records = []
    for i, candidate in enumerate([None, (2, 10), (2, 11), (2, 11), None]):
        info = frame(i)
        records.append({**info, **tracker.update(estimate(candidate), info)})
    assert records[2]["contact"]["status"] == "unknown"
    assert records[3]["contact"]["candidates"] == [{"string": 2, "physical_fret": 11}]
    assert records[4]["contact"]["status"] == "unknown"
    report = {"frames": records}
    assert automatic_range_evidence(report, 145_000, 230_000)["contact"]["time_us"] == 150_000
    assert automatic_range_evidence(report, 170_000, 230_000)["contact"]["status"] == "unknown"
    assert tracker.update(estimate((2, 11)), frame(5, "new"))["contact"]["status"] == "unknown"


def test_calibrated_camera_observation_and_cache_accept_only_possible_pairs():
    from copy import deepcopy

    from tab_refiner.automatic_hand import ALGORITHM, observe_hand, valid_cache

    image = fixture()
    # A neighboring broad finger supports the hand region, but only the
    # rounded tip near the visible line supplies a contact candidate.
    x = round((np.mean(fret_x([9, 10])) - fret_x(LO)) / (fret_x(HI) - fret_x(LO)) * 511)
    image[20:115, x - 44 : x - 22] = (109, 121, 156)
    sx = 511 / (fret_x(HI) - fret_x(LO))
    sy = 191 / (1 + 2 * NECK_MARGIN)
    matrix = np.array(
        [[sx / 512, 0, -sx * fret_x(LO) / 512], [0, sy / 192, sy * NECK_MARGIN / 192], [0, 0, 1]]
    )
    calibration = {
        "frets": [{"fret": number, "role": "fit"} for number in (LO, HI)],
        "string_positions": POSITIONS,
    }
    frames = [{**frame(i), "matrix": matrix.tolist()} for i in range(3)]
    tracker = TemporalHand()
    records = [{**info, **tracker.update(observe_hand(image, info, calibration), info)} for info in frames]
    report = {
        "algorithm": ALGORITHM,
        "cache_key": "cache",
        "frames": records,
        "warnings": [],
        "summary": {
            "frames": 3,
            "visible_frames": 1,
            "contact_possible_frames": 1,
            "contact_confirmed_frames": 0,
        },
    }
    assert records[2]["contact"]["candidates"] == [{"string": 2, "physical_fret": 10}]
    assert valid_cache(report, "cache", frames)
    for bad_value in (0, 37, True):
        corrupted = deepcopy(report)
        corrupted["frames"][2]["contact"]["candidates"][0]["physical_fret"] = bad_value
        assert not valid_cache(corrupted, "cache", frames)
    corrupted = deepcopy(report)
    corrupted["frames"][2]["contact"]["status"] = "confirmed"
    assert not valid_cache(corrupted, "cache", frames)
