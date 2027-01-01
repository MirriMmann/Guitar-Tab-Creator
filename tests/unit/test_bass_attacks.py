"""Bass attack timing, tails, octave ambiguity and safety of provisional observations."""

from copy import deepcopy
from threading import Event

import numpy as np
import pytest

from tab_refiner.audio import RATE, Cancelled, midi_frequency
from tab_refiner.basic_pitch_onnx import frame_times
from tab_refiner.bass_attacks import bass_checks, harmonic_change, refine_bass
from tab_refiner.fusion import assemble_recording
from tab_refiner.model_audio import summarize_model

TRACK = {"index": 0, "capo": 0, "tuning": [43, 38, 33, 28]}


def tone(midi, duration=0.3):
    t = np.arange(round(duration * RATE)) / RATE
    return 0.03 * sum(np.sin(2 * np.pi * midi_frequency(midi) * h * t) for h in range(1, 10))


def test_period_window_adapts_and_cannot_read_the_next_transition():
    k = round(0.25 * RATE)
    for midi in (28, 43):
        x = np.r_[np.zeros(k), tone(midi)]
        f = midi_frequency(midi)
        m = harmonic_change(x, k, len(x), f)
        assert m["fresh"] and m["odd"] >= 3 and m["renewed"] >= 7
        assert m["window"] == round(RATE * min(0.13, 7 / f))
        stop = k + round(0.09 * RATE)
        first = harmonic_change(x, k, stop, f)
        x[stop:] = 1.0
        assert harmonic_change(x, k, stop, f) == first
        assert harmonic_change(x, k, k + round(0.015 * RATE), f) is None


def fixture(midi=38):
    k = round(RATE * 0.3)
    a = {
        "sample": k,
        "onset_us": 300000,
        "status": "rejected",
        "reason": "sustained_pitch",
        "energy_rise": 1.4,
        "treble_rise": 2.7,
        "novelty": 0.8,
        "midi": midi,
        "periodicity": 0.75,
    }
    o = {
        "id": "obs-0",
        "onset_us": 50000,
        "offset_us": 580000,
        "midi": midi,
        "periodicity": 0.99,
        "frames": 53,
        "alternatives": [midi],
        "attack_evidence": {"status": "supported"},
    }
    features = {
        "start_us": 0,
        "step_us": 10000,
        "frames": [],
        "observations": [o],
        "preprocess": {"fmin": 33.0, "a4": 440.0},
        "attack_candidates": [a],
    }
    times = frame_times(53)
    act = {key: np.zeros((len(times), 88)) for key in ("onset", "note")}
    act["onset"][np.argmin(np.abs(times - 0.30)), midi - 21] = 0.6
    act["note"][times >= 0.3, midi - 21] = 0.24
    return features, times, act


def model(x, f, act):
    r = summarize_model(x, act, {"default": [], "short": []}, f)
    return {**r, "status": "ready"}


@pytest.mark.parametrize("mute", ["silence", "mute", "continued", "click"])
def test_neural_peak_alone_does_not_make_a_repeat(mute):
    f, times, act = fixture()
    x = tone(38, 0.6)
    if mute == "silence":
        x[:] = 0
    elif mute == "mute":
        x[len(x) // 2 :] = 0
    elif mute == "click":
        x[len(x) // 2] += 1
    assert not bass_checks(x, times, act, f)


def test_quiet_repeat_recovered_once_without_mutating_cached_observations():
    f, _times, act = fixture()
    x = np.r_[tone(38) * 0.15, tone(38)]
    r = model(x, f, act)
    assert [c["rule"] for c in r["bass_checks"]] == ["repeat"]
    original = deepcopy(f)
    measured = refine_bass(f, r, TRACK, 24, "auto")
    assert f == original
    a, b = measured["observations"]
    assert a["offset_us"] == b["onset_us"] == 300000
    assert b["attack_evidence"]["status"] == "ambiguous"
    assert refine_bass(measured, r, TRACK, 24, "auto") == measured
    p = assemble_recording(TRACK, 24, 600000, Event(), features=f, evidence=r, recognition="auto")
    assert [n["midi"] for n in p["notes"]] == [38, 38]
    assert "model_weak" in p["notes"][1]["review"]["reasons"]


def test_no_octave_promotion_if_lower_voice_is_independently_active():
    f, times, act = fixture(28)
    q = f["attack_candidates"][0]
    q.update(status="ambiguous")
    f["observations"][0]["onset_us"] = q["onset_us"]
    for key in act:
        act[key][:, 40 - 21] = 0.75
    x = np.r_[np.zeros(round(0.3 * RATE)), tone(40)]
    assert not bass_checks(x, times, act, f)
    act["note"][:, 28 - 21] = 0.1
    (change,) = bass_checks(x, times, act, f)
    assert (change["midi"], change["rule"]) == (40, "octave")


def test_bass_checks_respect_mode_instrument_and_playable_range():
    f, _times, act = fixture(28)
    r = model(np.r_[tone(28) * 0.1, tone(28)], f, act)
    assert r["bass_checks"]
    assert refine_bass(f, r, TRACK, 24, "chords") is f
    assert refine_bass(f, None, TRACK, 24, "auto") is f
    for track in ({**TRACK, "capo": 2}, {**TRACK, "tuning": [64, 59, 55, 50, 45, 40]}):
        assert refine_bass(f, r, track, 24, "auto")["observations"] == f["observations"]


def test_cancel_and_scaled_clock():
    f, times, act = fixture()
    f["start_us"] = 100000
    f["attack_candidates"][0]["onset_us"] = 550000
    x = np.r_[tone(38) * 0.1, tone(38)]
    cancelled = Event()
    cancelled.set()
    with pytest.raises(Cancelled):
        bass_checks(x, times, act, f, cancel=cancelled)
    (c,) = bass_checks(x, times, act, f, time_scale=1.5)
    assert (c["onset_us"], c["offset_us"]) == (550000, 1000000)


def test_only_decaying_ambiguous_tail_is_suppressed():
    f, _, act = fixture()
    q = f["attack_candidates"][0]
    q.update(status="ambiguous")
    f["observations"].append({**f["observations"][0], "id": "obs-1", "onset_us": q["onset_us"]})
    act["onset"] *= 0.4
    report = model(np.r_[tone(38), tone(38) * 0.3], f, act)
    assert [c["rule"] for c in report["bass_checks"]] == ["tail"]
    out = refine_bass(f, report, TRACK, 24, "auto")
    assert len(out["observations"]) == 1
    assert len(f["observations"]) == 2
    q["status"] = "supported"
    assert not model(np.r_[tone(38), tone(38) * 0.3], f, act)["bass_checks"]


def test_two_independent_candidates_are_left_unresolved():
    f, _, act = fixture()
    q = f["attack_candidates"][0]
    q.update(reason="no_pitch_support", energy_rise=3.0, treble_rise=5.0)
    for key in act:
        act[key][:, 38 - 21] = 0.8
        act[key][:, 45 - 21] = 0.8
    x = np.r_[np.zeros(round(0.3 * RATE)), tone(38) + tone(45)]
    r = model(x, f, act)
    assert not r["bass_checks"]
