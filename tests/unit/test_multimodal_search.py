"""Regression checks for opt-in multi-pitch evidence and simultaneous fingering."""

import json
from threading import Event

from tab_refiner.fusion import AnalysisConfig, candidate_states, recording_phrase
from tab_refiner.model_audio import attack_times, model_polyphonic, mono_associations
from tab_refiner.model_runtime import AUDIO_MODEL_SHA, MODEL_EVIDENCE_VERSION, cached_report
from tab_refiner.phrase_review import (
    PhraseChoice,
    PhraseDecision,
    apply_decision,
    chosen_notes,
    review_points,
    reviewed_notes,
)

TRACK = {"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": 0}
STATE = {
    "selected_track": 0,
    "fret_count": 24,
    "score": {"tracks": [TRACK], "events": []},
    "anchors": [],
}


def pitch(midi, activation=0.8, harmonic=False):
    return {
        "midi": midi,
        "confidence": "strong",
        "harmonic_overlap": harmonic,
        "note_activation": activation,
        "onset_activation": 0.8,
        "model_ids": [f"m-{midi}"],
        "onset_us": 100_000,
        "offset_us": 400_000,
    }


def report(pitches):
    return {
        "status": "ready",
        "events": [],
        "attacks": [
            {"id": "attack-0", "onset_us": 100_000, "pitches": pitches, "transient": {}, "classical_id": None}
        ],
    }


def test_polyphonic_detection_and_distinct_strings_for_double_stop():
    # Strong simultaneous independent pitches qualify; a harmonic pair on one
    # isolated transient does not establish a polyphonic recording.
    assert not model_polyphonic(report([pitch(64, 0.4), pitch(76, 0.4, True)]), TRACK, 24)
    model = report([pitch(76), pitch(71)])
    assert model_polyphonic(model, TRACK, 24)
    phrase = recording_phrase(
        STATE,
        {"observations": [], "frames": [], "attack_candidates": []},
        {"matches": [], "alignment": {"mode": "order"}},
        AnalysisConfig(local_models=True),
        Event(),
        0,
        500_000,
        model_audio=model,
    )
    assert phrase["recognition"] == "polyphonic"
    assert {(n["midi"], n["string"], n["fret"]) for n in phrase["notes"]} == {(76, 1, 12), (71, 2, 12)}
    assert len({n["onset_us"] for n in phrase["notes"]}) == 1
    assert all(n["review"] is None for n in phrase["notes"])


def test_fret_proximity_never_penalizes_available_open_pitch():
    visual = {
        "weight": 0.5,
        "detector": "mediapipe",
        "source": "automatic_visible_range",
        "window": "attack",
        "min_fret": 4,
        "max_fret": 8,
        "fret_proximity": {"physical_frets": [5]},
        "contact": {"status": "unknown", "candidates": []},
    }
    group = {"base_midi": 64, "string": None, "fret": 0, "members": []}
    options = candidate_states(STATE, group, {"midi": 64, "periodicity": 0.99}, visual, pitch_costs={64: 0.0})
    notes = [c for c in options if c["kind"] == "note"]
    assert any(c["string"] == 1 and c["fret"] == 0 for c in notes)
    assert all(c["components"]["fret_proximity"] == 0 for c in notes)
    visual["fret_proximity"]["physical_frets"] = [7]
    options = candidate_states(
        STATE, {**group, "base_midi": 66}, {"midi": 66, "periodicity": 0.99}, visual, pitch_costs={66: 0.0}
    )
    assert [(c["string"], c["fret"]) for c in options if c["components"].get("fret_proximity", 0) < 0] == [
        (2, 7)
    ]


def test_model_alternative_is_separate_from_measured_pitch_and_one_to_one():
    measured = {
        "id": "obs-0",
        "onset_us": 100_000,
        "offset_us": 400_000,
        "midi": 52.0,
        "periodicity": 0.75,
        "alternatives": [64],
        "attack_evidence": {"status": "ambiguous"},
    }
    features = {"observations": [measured], "attack_candidates": []}
    event = {"model_id": "m", "midi": 64, "onset_us": 110_000, "offset_us": 400_000, "onset_activation": 0.8}
    model = {"status": "ready", "events": [event], "attacks": []}
    matched, recovered, pending = mono_associations(features, model, TRACK, 24)
    assert matched["obs-0"]["association"] == "measured_alternative"
    assert not recovered and not pending
    assert measured["midi"] == 52.0 and measured["periodicity"] == 0.75
    group = {"base_midi": 52, "string": None, "fret": 0, "members": []}
    candidates = candidate_states(
        STATE, group, measured, {"weight": 0}, pitch_costs={52: 0.0, 64: 0.7}, model_pitch=matched["obs-0"]
    )
    alternative = next(c for c in candidates if c.get("midi") == 64 and c["fret"] == 0)
    assert alternative["components"]["audio"] == 0.7
    assert alternative["components"]["model_audio"] < 0


def test_review_can_recover_omitted_attack_with_original_clock():
    phrase = {
        "notes": [
            {
                "observation_id": "obs-0",
                "midi": 64,
                "string": 1,
                "fret": 0,
                "onset_us": 100_000,
                "offset_us": 200_000,
            }
        ],
        "excluded": [
            {
                "observation_id": "obs-1",
                "onset_us": 300_000,
                "offset_us": 500_000,
                "reason": "unknown",
                "alternatives": [{"midi": 59, "string": 2, "fret": 0}],
            }
        ],
    }
    points = review_points(phrase)
    assert points[0]["selected"] is None
    choice = PhraseChoice(observation_id="obs-1", midi=59, string=2, fret=0)
    result = reviewed_notes(phrase["notes"], points, [choice])
    assert len(result) == 2 and result[1]["onset_us"] == 300_000
    assert result[1]["offset_us"] == 500_000 and result[1]["string"] == 2


def test_omit_and_restore_spurious_selected_note():
    first = {
        "observation_id": "obs-0",
        "midi": 64,
        "string": 1,
        "fret": 0,
        "onset_us": 100_000,
        "offset_us": 300_000,
        "review": {"reasons": ["model_weak"], "alternatives": []},
    }
    second = {
        "observation_id": "obs-1",
        "midi": 59,
        "string": 2,
        "fret": 0,
        "onset_us": 100_000,
        "offset_us": 300_000,
    }
    phrase = {"notes": [first, second], "excluded": []}
    saved = apply_decision(phrase, None, PhraseDecision(observation_id="obs-0", omit=True))
    assert saved["omitted"] == ["obs-0"]
    assert chosen_notes(phrase, saved) == [second]
    restored = apply_decision(phrase, saved, PhraseDecision(observation_id="obs-0"))
    assert "omitted" not in restored and chosen_notes(phrase, restored) == [first, second]
    assert first["fret"] == 0


def test_close_supported_attacks_keep_individual_transient_groups():
    first = {"id": "obs-0", "onset_us": 100_000, "attack_evidence": {"status": "supported"}}
    second = {"id": "obs-1", "onset_us": 150_000, "attack_evidence": {"status": "supported"}}
    groups = attack_times({"observations": [first, second]})
    assert [g["observation"]["id"] for g in groups] == ["obs-0", "obs-1"]


def test_valid_audio_model_cache_has_events_and_attacks_without_video_frames(tmp_path):
    path = tmp_path / "audio.json"
    value = {
        "status": "ready",
        "cache_key": "sample",
        "algorithm": MODEL_EVIDENCE_VERSION,
        "model_sha256": AUDIO_MODEL_SHA,
        "events": [],
        "attacks": [],
    }
    path.write_text(json.dumps(value), encoding="utf8")
    assert cached_report(path, "sample", AUDIO_MODEL_SHA, ("events", "attacks"))["cache_hit"]
    value["attacks"] = {}
    path.write_text(json.dumps(value), encoding="utf8")
    assert cached_report(path, "sample", AUDIO_MODEL_SHA, ("events", "attacks")) is None


def test_measured_fundamental_can_displace_an_ambiguous_harmonic():
    measured = {
        "id": "obs-0",
        "midi": 79.0,
        "onset_us": 100_000,
        "offset_us": 300_000,
        "alternatives": [60],
        "attack_evidence": {"status": "ambiguous", "pitch_window_coverage": 0.4},
    }
    features = {"observations": [measured]}
    model = report([])
    model["events"] = [
        {
            "model_id": f"m-{midi}",
            "midi": midi,
            "onset_us": 105_000,
            "offset_us": 300_000,
            "onset_activation": 0.7,
            "activation": activation,
        }
        for midi, activation in [(60, 0.42), (79, 0.37)]
    ]
    matched, _, _ = mono_associations(features, model, TRACK, 24)
    assert matched["obs-0"]["association"] == "measured_alternative"
    assert matched["obs-0"]["midi"] == 60
    measured["alternatives"] = []
    matched, _, _ = mono_associations(features, model, TRACK, 24)
    assert matched["obs-0"]["midi"] == 79


def test_unconfirmed_fragment_needs_model_context_before_it_is_dropped():
    weak = {
        "id": "obs-0",
        "midi": 67.0,
        "onset_us": 100_000,
        "offset_us": 165_000,
        "alternatives": [],
        "periodicity": 0.72,
        "frames": 2,
        "attack_evidence": {"status": "ambiguous", "pitch_window_coverage": 0.3},
    }
    strong = {
        **weak,
        "id": "obs-1",
        "midi": 64.0,
        "onset_us": 220_000,
        "offset_us": 380_000,
        "periodicity": 0.95,
        "frames": 15,
        "attack_evidence": {"status": "supported"},
    }
    features = {"observations": [weak, strong], "frames": []}
    model = report([])
    model["events"] = [
        {"model_id": "m-64", "midi": 64, "onset_us": 220_000, "offset_us": 380_000, "onset_activation": 0.8}
    ]
    args = (
        STATE,
        features,
        {"matches": [], "alignment": {"mode": "order"}},
        AnalysisConfig(),
        Event(),
        0,
        500_000,
    )
    assert [n["midi"] for n in recording_phrase(*args)["notes"]] == [67, 64]
    filtered = recording_phrase(*args, model_audio=model)
    assert [n["midi"] for n in filtered["notes"]] == [64]
    assert filtered["excluded"] == [
        {"observation_id": "obs-0", "onset_us": 100_000, "reason": "unconfirmed_attack"}
    ]
