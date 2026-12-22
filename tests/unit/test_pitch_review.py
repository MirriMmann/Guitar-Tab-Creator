from copy import deepcopy
from threading import Event

import numpy as np
import pytest

from tab_refiner.alignment import compare_draft
from tab_refiner.audio import AudioConfig, extract_features, midi_frequency
from tab_refiner.pitch_review import fingering_candidates, pitch_hypotheses, review_choices


def case():
    note = {
        "id": "n",
        "track": 0,
        "base_midi": 87,
        "string": 1,
        "fret": 24,
        "beat_position": {"num": 0, "den": 1},
        "onset_us": 0,
        "offset_us": 500000,
        "locked_fields": [],
        "bend_points": [],
        "slide_out": 0,
        "vibrato": 0,
    }
    group = {**note, "members": [note]}
    state = {
        "selected_track": 0,
        "fret_count": 24,
        "anchors": [],
        "score": {"tracks": [{"index": 0, "tuning": [63, 58, 54, 49, 44, 39], "capo": 0}], "diagnostics": []},
    }
    observation = {
        "id": "o",
        "onset_us": 0,
        "offset_us": 500000,
        "midi": 63.02,
        "periodicity": 0.99,
        "spread_cents": 2,
        "frames": 40,
        "alternatives": [63, 51],
    }
    frames = [
        {
            "time_us": i * 10000,
            "midi": 63.02,
            "harmonic_midi": 87,
            "candidates": [
                {"midi": 63.02, "periodicity": 0.99, "score": 0.99, "harmonic": 0.3},
                {"midi": 51.01, "periodicity": 0.98, "score": 0.86, "harmonic": 0.01},
            ],
        }
        for i in range(40)
    ]
    return state, group, observation, frames


def test_measured_fundamental_survives_strong_upper_partial_and_unknown_is_explicit():
    state, group, obs, frames = case()
    original = deepcopy(frames)
    hypotheses = pitch_hypotheses(obs, frames, group, state)
    assert [h["midi"] for h in hypotheses] == [63, 51, 87, None]
    fundamental = hypotheses[0]
    assert fundamental["manual_supported"] and fundamental["yin_coverage"] == 1
    assert fundamental["harmonic_peak_coverage"] == 0
    assert fundamental["fingerings"][0]["open_string"]
    assert not hypotheses[1]["manual_supported"]  # unsupported subharmonic
    choices = review_choices(hypotheses, uncertain=True, hard_blocked=False)
    assert choices and all(c["midi"] == 63 and c["requires_pitch_confirmation"] for c in choices)
    assert not review_choices(hypotheses, uncertain=True, hard_blocked=True)
    assert frames == original


def test_open_string_capo_and_tied_member_locks_are_explained():
    state, group, *_ = case()
    state["score"]["tracks"][0]["capo"] = 2
    choices = fingering_candidates(65, group, state)
    assert choices[0]["fret"] == 0 and choices[0]["physical_fret"] == 2
    group["members"].append({**group["members"][0], "string": 2, "locked_fields": ["string"]})
    choices = fingering_candidates(65, group, state)
    assert choices[0]["blocked_reasons"] == ["Закреплена струна 2"]
    group["members"][0]["locked_fields"] = ["fret", "pitch"]
    assert all(c["blocked_reasons"] for c in fingering_candidates(65, group, state))
    assert not fingering_candidates(120, group, state)


def test_octave_review_does_not_promote_confidence_or_remove_fret_lock(monkeypatch):
    from tab_refiner import alignment

    state, group, obs, frames = case()
    monkeypatch.setattr(alignment, "draft_groups", lambda *args: [group])

    def compare():
        return compare_draft(
            state, {"observations": [obs], "frames": frames}, AudioConfig(), 0, 500000, Event()
        )

    proposal = next(p for p in compare()["proposals"] if p["kind"] == "pitch")
    assert not proposal["actionable"] and proposal["manual_reviewable"]
    assert proposal["pitch_status"] == "insufficient"
    group["members"][0]["locked_fields"] = ["fret"]
    proposal = next(p for p in compare()["proposals"] if p["kind"] == "pitch")
    assert all(c["fret"] == 24 for c in proposal["alternatives"])
    open_string = proposal["pitch_hypotheses"][0]["fingerings"][0]
    assert open_string["fret"] == 0 and open_string["blocked_reasons"] == ["Закреплён лад 24"]
    group["members"][0]["locked_fields"] = ["string", "fret"]
    proposal = next(p for p in compare()["proposals"] if p["kind"] == "pitch")
    assert not proposal["manual_reviewable"] and not proposal["alternatives"]


@pytest.mark.parametrize("midi,expected", [(28, 52), (63, 87), (63, 120)])
def test_mix_draft_register_cannot_discard_measured_open_string(midi, expected):
    rate = 44100
    t = np.arange(rate) / rate
    samples = (0.3 * np.sin(2 * np.pi * float(midi_frequency(midi)) * t)).astype(np.float32)
    result = extract_features(samples, AudioConfig(profile="mix", fmin=25), expected_midis=[expected])
    heard = [f for f in result["frames"] if f["midi"] is not None and abs(f["midi"] - midi) < 0.5]
    assert len(heard) > 60
    assert any(abs(c["midi"] - midi) < 0.5 for c in heard[20]["candidates"] if c["midi"] is not None)


def test_loud_upper_partials_keep_fundamental_as_a_manual_candidate():
    t = np.arange(44100) / 44100
    phase = 2 * np.pi * float(midi_frequency(64)) * t
    samples = (
        0.12 * np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.5 * np.sin(3 * phase) + 0.55 * np.sin(4 * phase)
    ) * 0.3
    features = extract_features(samples.astype(np.float32), AudioConfig())
    obs = max(features["observations"], key=lambda o: o["frames"])
    assert obs["onset_us"] == 0
    assert obs["attack_evidence"]["kind"] == "clip_boundary"
    assert abs(obs["midi"] - 64) < 0.5
    state, group, *_ = case()
    state["score"]["tracks"][0]["tuning"] = [64, 59, 55, 50, 45, 40]
    frames = [f for f in features["frames"] if obs["onset_us"] <= f["time_us"] < obs["offset_us"]]
    hypotheses = pitch_hypotheses(obs, frames, group, state)
    assert hypotheses[0]["manual_supported"]
    assert hypotheses[0]["harmonic_peak_coverage"] < 0.5
    assert hypotheses[0]["fingerings"][0]["open_string"]
