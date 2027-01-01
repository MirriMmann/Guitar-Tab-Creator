from copy import deepcopy
from threading import Event

import numpy as np
import pytest

from benchmarks.attack_optics import lag_summary
from tab_refiner.attack_motion import departing_repeat, refine_path, trajectory
from tab_refiner.attack_sampling import ambiguous_attacks, extra_frames
from tab_refiner.fusion import search_paths


def frame(dt, fret=8.5):
    return {
        "dt": dt,
        "time_us": 200000 + dt,
        "valid_until_us": 300000 + dt,
        "source_pts_us": 100000 + dt,
        "calibration_id": "k",
        "valid": True,
        "hand": "Left",
        "tips": {
            "index": {
                "fret": fret,
                "joint_fret": fret - 0.3,
                "pos": 1.1,
                "joint": 0.2,
                "pairs": [[9, 2]],
                "gap": 12.0,
                "error": 2.0,
            }
        },
    }


def note(string, fret):
    return {
        "kind": "note",
        "midi": 68,
        "string": string,
        "fret": fret,
        "physical_fret": fret,
        "cost": 0.12,
        "components": {"draft": 0.12, "visual": 0.0, "contact": 0.0},
    }


def sample():
    return [frame(t) for t in (-65000, 0, 65000)]


def choose(streams, **changes):
    first = note(1, 4)
    segment = {"onset_us": 200000, "offset_us": 400000, "candidates": [first, note(2, 9)], **changes}
    return refine_path([segment], [first], streams, search_paths, Event())[0]


def test_motion_preserves_pitch_and_alternatives():
    first, other = note(1, 4), note(2, 9)
    options = [first, other, {**note(3, 9), "midi": 64}]
    segment = {"onset_us": 200000, "offset_us": 400000, "candidates": options}
    choice = refine_path([segment], [first], {"base": sample()}, search_paths, Event())[0]
    assert choice is other and choice["midi"] == 68
    assert choice["components"]["motion"] == -0.05
    assert len(options) == 3 and options[0] is first
    assert segment["motion"][0]["pts_us"] == [35000, 100000, 165000]


@pytest.mark.parametrize(
    "reason", ["lost", "key", "gap", "joint", "cross", "hand", "occlusion", "stale", "ambiguous"]
)
def test_rejects_unstable_observations(reason):
    frames = sample()
    mid = frames[1]
    if reason == "lost":
        mid["valid"] = False
    if reason == "key":
        mid["calibration_id"] = "different"
    if reason == "gap":
        frames[0]["valid_until_us"] = 150000
    if reason == "joint":
        mid["tips"]["index"]["joint"] = 2
    if reason == "cross":
        mid["tips"]["index"]["fret"] = 11
    if reason == "hand":
        mid["hand"] = "Right"
    if reason == "occlusion":
        mid["tips"] = {}
    if reason == "stale":
        for f in frames:
            f["time_us"] += 120000
    if reason == "ambiguous":
        for f in frames:
            f["tips"]["ring"] = {**f["tips"]["index"], "fret": 3.4, "pos": 0, "pairs": [[4, 1]]}
    streams = {"base": frames}
    if reason in ("lost", "key", "gap", "stale"):
        streams["dense"] = sample()
    assert choose(streams)["string"] == 1


def test_draft_chord_open_and_precise_contact_are_protected():
    streams = {"base": sample()}
    assert choose(streams, source_event_id="draft")["string"] == 1
    assert choose(streams, attack_group="chord")["string"] == 1
    for first in (note(1, 0), note(1, 4)):
        if first["fret"]:
            first["components"]["contact"] = -0.06
        row = {"onset_us": 200000, "offset_us": 400000, "candidates": [first, note(2, 9)]}
        assert refine_path([row], [first], streams, search_paths, Event())[0] is first


def test_release_requires_previous_exact_hold_and_same_direction():
    frames = [frame(-80000), frame(-30000, 9.2), frame(4000, 10.2)]
    target = note(2, 9)
    previous = [{**trajectory(sample(), target), "string": 2, "fret": 9}]
    assert departing_repeat(frames, target, None) is None
    assert departing_repeat(frames, target, previous)["release"]
    frames[-1]["tips"]["index"]["joint_fret"] = 7.5
    assert departing_repeat(frames, target, previous) is None


def test_ambiguous_attacks_excludes_chords_and_open_strings():
    state = {
        "selected_track": 0,
        "fret_count": 24,
        "score": {"tracks": [{"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": 1}]},
    }
    base = {"onset_us": 10, "offset_us": 20, "midi": 70}
    events = [base, base, {**base, "attack_group": 0, "onset_us": 11}, {**base, "midi": 65, "onset_us": 12}]
    assert ambiguous_attacks(state, events) == [(10, 20)]


def test_native_sampling_respects_source_clock_and_pose_bounds():
    frames = sample()
    for f in frames:
        f.update(matrix=[[1.0, 0, 0.1], [0, 0.12, 0.3], [0, 0, 1.0]], geometry_error_px=2.0)
    cal = {
        "id": "k",
        "string_positions": np.linspace(0, 1, 6).tolist(),
        "handedness": "right",
        "mirrored": False,
        "frets": [{"role": "fit", "fret": i} for i in (0, 18)],
    }
    item = {"frames": frames, "calibrations": [cal], "width": 1280, "height": 720}
    pts = list(range(35000, 166000, 13000))
    events = [(200000, None)] * 3
    extra = extra_frames(item, pts, events, limit=2)
    assert len(extra) == 2
    assert len({f["source_pts_us"] for f in extra}) == 2
    assert all(f["time_us"] == 100000 + f["source_pts_us"] and f["source_pts_us"] in pts for f in extra)
    for changes in ({"valid": False}, {"calibration_id": "other"}, {"matrix": np.eye(3).tolist()}):
        broken = deepcopy(item)
        broken["frames"][1].update(changes)
        assert not extra_frames(broken, pts, events)


def test_motion_lag_is_only_reported_as_consistent_for_repeated_peaks():
    assert not lag_summary([5000] * 5)["consistent"]
    assert not lag_summary([-50000, 50000] * 4)["consistent"]
    assert lag_summary([10000, 12000, 13000, 10000, 11000, 14000])["consistent"]


def test_revisit_only_unreviewed_recording_positions():
    first = note(1, 4)
    row = {
        "source_event_id": "event",
        "observation_id": "unreviewed",
        "onset_us": 200000,
        "offset_us": 400000,
        "candidates": [first, note(2, 9)],
    }
    args = ([row], [first], {"base": sample()}, search_paths, Event())
    assert refine_path(*args)[0] is first
    assert refine_path(*args, provisional={"unreviewed"})[0]["string"] == 2


def test_complementary_samples_require_continuous_geometry_and_exact_support():
    base = sample()
    base[1]["tips"] = {}
    dense = [frame(-20000), frame(20000), frame(90000)]
    dense[1]["tips"] = {}
    assert choose({"base": base, "dense": dense})["string"] == 2
    dense[0]["calibration_id"] = "next"
    assert choose({"base": base, "dense": dense})["string"] == 1


def test_synthetic_resonance_unison_and_muting_are_diagnostic_only():
    from benchmarks.atlas.optical import vibration_control

    pts = np.arange(60) * 1e6 / 60
    pulse = np.sin(2 * np.pi * 20 * pts * 1e-6)
    silence = np.zeros_like(pulse)

    def response(first, second):
        data = np.zeros((2, 60, 2))
        data[1, :, 0] = first
        data[1, :, 1] = second
        result = vibration_control([pts, pts], data, np.zeros_like(data), [True, False], [69])
        return result["matched"][1, :, 0]

    assert not response(silence, silence).any()
    assert response(pulse, silence)[0] > 0
    # A passive string or a unison may produce exactly the same alias.
    assert response(pulse, pulse * 0.25)[1] > 0
    assert response(pulse, pulse)[0] == response(pulse, pulse)[1]


def test_duplicate_onsets_do_not_inflate_offset_evidence():
    from benchmarks.attack_optics import controls

    pts = list(range(0, 220000, 16000))
    rows = {p: ([0, 0], [0, 0], [20 if p == 96000 else 1, 0], 8, "k") for p in pts}
    notes = [{"onset_us": 88000, "observation_id": i, "midi": 55} for i in range(6)]
    lag = controls(rows, pts, notes)["motion_lag"]
    assert lag["samples"] == 1 and not lag["consistent"]
