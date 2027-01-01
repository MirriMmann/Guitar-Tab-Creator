from threading import Event

import numpy as np
import pytest

from tab_refiner.audio import Cancelled
from tab_refiner.fusion import assemble_recording
from tab_refiner.model_audio import recover_spectral_attacks
from tab_refiner.spectral_attacks import RATE, mark_spectral_attacks

TRACK = {"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": 0}


def model(midi, t=200000):
    return {
        "model_id": f"{midi}-{t}",
        "midi": midi,
        "source_midi": midi,
        "onset_us": t,
        "offset_us": t + 220000,
        "activation": 0.7,
        "onset_activation": 0.8,
    }


def features():
    return {
        "start_us": 0,
        "observations": [],
        "frames": [{"rms": 0.1, "time_us": i * 10000, "midi": None, "periodicity": 0.0} for i in range(100)],
    }


def signal(*pitches, start=0.2):
    t = np.arange(RATE) / RATE
    return (t >= start) * sum(
        np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * k * t) / k for m in pitches for k in range(1, 7)
    )


def annotate(x, f, events):
    mark_spectral_attacks(x, f, events, 1, 1, Event())


def phrase(f, events, mode="auto", attacks=None):
    return assemble_recording(
        TRACK,
        24,
        1000000,
        Event(),
        features=f,
        evidence={"events": events, "attacks": attacks or [], "status": "ready"},
        recognition=mode,
    )


def test_fifth_survives_but_third_partial_and_repeat_on_sustain_do_not():
    f = features()
    events = [model(45), model(52), model(64), model(45, 600000)]
    annotate(signal(45, 52), f, events)
    assert "spectral_attack" not in events[-1]
    p = phrase(f, events)
    assert p["recognition"] == "polyphonic"
    assert {n["midi"] for n in p["notes"]} == {45, 52}
    assert len({n["string"] for n in p["notes"]}) == 2
    assert all(n["review"] for n in p["notes"])
    assert not phrase(f, events, "mono")["notes"]
    assert not f["observations"]


@pytest.mark.parametrize(
    "kind", ["clean", "silence", "sustain", "short", "weak", "single_peak", "missing_model"]
)
def test_no_addition_without_independent_evidence(kind):
    f = features()
    x = signal(45)
    events = [model(45), model(45, 600000)]
    if kind == "clean":
        for fr in f["frames"]:
            fr["midi"] = 45
    elif kind == "silence":
        x *= 0
    elif kind == "sustain":
        x = signal(45, start=0)
    elif kind == "short":
        events[0]["offset_us"] = 280000
    elif kind == "weak":
        events[0]["onset_activation"] = 0.15
    elif kind == "single_peak":
        x = np.sin(2 * np.pi * 110 * np.arange(RATE) / RATE) * (np.arange(RATE) >= 0.2 * RATE)
    else:
        events.clear()
    annotate(x, f, events)
    assert not any("spectral_attack" in e for e in events)
    assert not phrase(f, events)["notes"]


def test_review_requires_independent_pitch_coverage():
    f = features()
    events = [model(45), model(45, 600000)]
    annotate(signal(45), f, events)
    assert phrase(f, events)["notes"][0]["review"]
    for fr in f["frames"][23:39]:
        fr.update(midi=45.1, periodicity=0.92)
    assert phrase(f, events)["notes"][0]["review"] is None
    for fr in f["frames"][23:32]:
        fr["midi"] = 57
    assert phrase(f, events)["notes"][0]["review"]


def test_master_clock_and_transposition():
    f = features()
    f["start_us"] = 100000
    event = model(57, 500000)
    event.update(source_midi=45, offset_us=940000)
    mark_spectral_attacks(signal(45), f, [event, model(70)], 2, 2, Event())
    assert event["spectral_attack"]["renewed"] >= 3
    assert event["midi"] == 57


def test_upper_partial_no_longer_overrides_yin_or_duplicates_an_attack():
    f = features()
    o = {"id": "obs-5", "midi": 45, "onset_us": 200000, "periodicity": 0.9}
    f["observations"] = [o]
    events = [model(45), model(64)]
    annotate(signal(45), f, events)
    supports = {"obs-5": {**events[1], "association": "measured_alternative"}}
    assert not recover_spectral_attacks([o], {"events": events}, supports, [], TRACK, 24, "auto", f)
    assert supports["obs-5"]["association"] == "harmonic_conflict"
    assert "association" not in events[1]


def test_cancelled():
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        mark_spectral_attacks(signal(45), features(), [model(45), model(64)], 1, 1, cancel)


def test_weak_partial_demoted_only_with_verified_root_and_no_independent_evidence():
    from tab_refiner.model_audio import downweight_weak_voices

    root = model(45)
    weak = {"model_ids": [], "confidence": "weak_harmonic"}
    variants = [
        {"model_ids": [root["model_id"]], "confidence": "strong"},
        weak,
        {**weak, "repeated_support": True},
        {**weak, "model_ids": ["another"]},
    ]
    observations = [{"attack_group": "a", "model_evidence": v} for v in variants]
    observations.append({"attack_group": "b", "model_evidence": weak})
    downweight_weak_voices(observations, [[root]])
    assert [o["model_evidence"]["confidence"] for o in observations] == [
        "strong",
        "spectral",
        "weak_harmonic",
        "weak_harmonic",
        "weak_harmonic",
    ]
    assert weak["confidence"] == "weak_harmonic"


def test_inaudible_and_unplayable_events_do_not_fill_a_gap():
    f = features()
    events = [model(45), model(45, 600000)]
    annotate(np.zeros(RATE), f, events)
    assert not phrase(f, events)["notes"]
    annotate(signal(45), f, events)
    events[0]["midi"] = 36
    assert not phrase(f, events)["notes"]


def test_event_ids_stay_unique_and_later_review_points_survive():
    f = features()
    events = [model(45), model(45, 600000)]
    annotate(signal(45), f, events)
    pending = [{"id": "obs-8", "onset_us": 200000}, {"id": "obs-9", "onset_us": 600000}]
    added = recover_spectral_attacks([], {"events": events}, {}, pending, TRACK, 24, "auto", f)
    assert [a["id"] for a in added] == ["obs-10"]
    assert pending == [{"id": "obs-9", "onset_us": 600000}]
