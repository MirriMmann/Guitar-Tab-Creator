"""Local simultaneous voices in a solo passage. All sounds are synthetic."""

from threading import Event

import numpy as np
import pytest

from tab_refiner.fusion import assemble_recording
from tab_refiner.joint_voices import RATE, TEMPLATES, measure, reason, refine_groups, residual
from tab_refiner.model_audio import single_attacks, summarize_model
from tab_refiner.phrase_review import review_points, reviewed_notes

TRACK = {"tuning": [43, 38, 33, 28], "index": 0, "capo": 0}
STATE = {"score": {"tracks": [TRACK], "events": []}, "selected_track": 0, "fret_count": 24, "anchors": []}


def attack(i, midi, t):
    return {
        "id": f"obs-{i}",
        "onset_us": t,
        "offset_us": t + 500000,
        "midi": midi,
        "periodicity": 0.99,
        "frames": 30,
        "alternatives": [],
        "attack_evidence": {
            "status": "supported",
            "periodicity": 0.99,
            "pitch_consensus": 0.99,
            "pitch_window_coverage": 1,
        },
    }


def example():
    # The lower fundamental has independently rising odd partials.
    t = np.arange(RATE * 2) / RATE
    f = 440 * 2 ** ((33 - 69) / 12)
    x = np.sin(2 * np.pi * 2 * f * t) * (t >= 1)
    x += 0.15 * sum(np.sin(2 * np.pi * h * f * t) for h in (1, 3, 5, 7)) * (t >= 1.11)
    features = {"start_us": 0, "frames": [], "observations": [attack(0, 43, 100000), attack(1, 45, 1000000)]}
    act = np.zeros((180, 88))
    act[86:143, 45 - 21] = 0.75
    act[96:143, 33 - 21] = 0.45
    events = [
        {"midi": m, "onset_us": s, "offset_us": 1600000, "activation": 0.6, "onset_activation": 0.7}
        for m, s in [(45, 1000000), (33, 1110000)]
    ]
    report = summarize_model(x, {"note": act, "onset": act}, {"default": events, "short": []}, features)
    return features, dict(report, status="ready")


def transcribe(f, e, mode="auto"):
    return assemble_recording(TRACK, 24, 2000000, Event(), features=f, evidence=e, recognition=mode)


def test_one_delayed_lower_voice_preserves_solo_and_is_reversible():
    f, e = example()
    phrase = transcribe(f, e)
    notes = phrase["notes"]
    assert [n["onset_us"] for n in notes] == [100000, 1000000, 1000000]
    assert [n["midi"] for n in notes] == [43, 45, 33]
    assert notes[-1]["string"] != notes[-2]["string"]
    assert notes[-1]["model_evidence"]["joint_support"] == "delayed_bass"
    assert len({n["observation_id"] for n in notes}) == 3
    assert "attack_group" not in notes[0]
    assert notes[-1]["attack_group"] == notes[-2]["attack_group"]
    assert reviewed_notes(notes, review_points(phrase), [], [notes[-1]["observation_id"]]) == notes[:-1]
    assert len(transcribe(f, e, "mono")["notes"]) == 2
    assert len(transcribe(f, None)["notes"]) == 2


@pytest.mark.parametrize(("field", "value"), [("growth", 0.9), ("odd", 1), ("late", 0), ("model_ids", [])])
def test_tail_or_unconfirmed_subharmonic_is_not_a_note(field, value):
    f, e = example()
    next(v for v in e["attacks"][1]["voices"] if v["midi"] == 33)[field] = value
    assert len(transcribe(f, e)["notes"]) == 2


def test_occupied_strings_and_locked_attack():
    f, e = example()
    solo = transcribe(f, e, "mono")
    notes = solo["notes"]
    notes[1]["source_event_id"] = "fixed"
    assert not refine_groups(notes, [], e, STATE, TRACK, {"fixed"}, Event())
    notes.extend({**notes[0], "string": s, "offset_us": 1500000} for s in (3, 4))
    assert not refine_groups(notes, [], e, STATE, TRACK, set(), Event())


def test_solo_next_to_chord_keeps_measured_pitch():
    f, e = example()
    e["attacks"][0]["pitches"] = [{"midi": m, "confidence": "strong"} for m in (43, 55)]
    assert "attack-0" in single_attacks(f, e, TRACK, 24)
    e["attacks"][0]["pitches"][1]["midi"] = 50
    assert "attack-0" not in single_attacks(f, e, TRACK, 24)


def test_joint_fit_improves_only_with_a_second_source():
    low, high = 12, 19
    x = TEMPLATES[:, low]
    assert abs(residual(x, [low]) - residual(x, [low, high])) < 1e-9
    pair = x + 0.3 * TEMPLATES[:, high]
    assert residual(pair, [low, high]) < 1e-10 < residual(pair, [low])


def test_do_not_cross_next_attack_or_shift_the_source_spectrum():
    t = np.arange(RATE) / RATE
    pcm = np.sin(2 * np.pi * 440 * t)
    times = t[::256]
    act = np.zeros((len(times), 88))
    act[:, 69 - 21] = 0.8

    def measured(end):
        return measure(
            pcm,
            times,
            act,
            act,
            0,
            end,
            [{"confidence": "strong", "source_midi": 69}],
            [],
            1,
            lambda x: 2 * x + 100,
        )

    assert not measured(0.2)
    (voice,) = measured(0.42)
    assert voice["midi"] == 70 and voice["offset_us"] == 840100
    assert min(voice["gain"]) > 0.1


def test_repeated_weak_note_needs_fresh_energy():
    _f, e = example()
    v = e["attacks"][1]["voices"][0]
    v.update(gain=[0, 0.05], model_ids=[], growth=2.0)
    assert reason(v, [v] * 3, {v["midi"]}, set(), {}) == "repeated_strum"
    v["growth"] = 1
    assert reason(v, [v] * 3, {v["midi"]}, set(), {}) is None


def test_independent_pair_requires_overlap_and_non_harmonic_interval():
    _, report = example()
    group = report["attacks"][1]
    low, high = group["voices"]
    events = {e["model_id"]: e for e in report["events"]}
    event = events[low["model_ids"][0]]
    event["onset_us"] = 1020000
    low.update(early=0.1, late=0.1, gain=[0.05, 0.08])
    assert reason(low, [high], set(), set(), events) is None
    low["midi"] = high["midi"] - 7
    assert reason(low, [high], set(), set(), events) == "independent_voice"
    event["offset_us"] = 1080000
    assert reason(low, [high], set(), set(), events) is None


def test_open_voice_requires_both_windows_and_three_other_voices():
    _, report = example()
    low, high = report["attacks"][1]["voices"]
    low.update(model_ids=[], early=0.17, late=0.15, gain=[0.03, 0.04])
    anchors = [high, {**high, "midi": 38}, {**high, "midi": 40}]
    assert reason(low, anchors, set(), {33}, {}) == "sustained_open"
    assert reason(low, anchors[:2], set(), {33}, {}) is None
    assert reason(low, anchors, set(), {34}, {}) is None
    low["gain"] = [0.0, 0.04]
    assert reason(low, anchors, set(), {33}, {}) is None


def test_solo_is_not_replaced_by_an_octave_when_another_attack_is_a_chord():
    f, e = example()
    for i, g in enumerate(e["attacks"]):
        g["voices"] = []
        g["pitches"] = [
            {
                "midi": m,
                "confidence": "strong",
                "harmonic_overlap": False,
                "model_ids": [str(m)],
                "onset_activation": 0.8,
                "note_activation": 0.7,
                "offset_us": g["onset_us"] + 500000,
            }
            for m in ((43, 55) if i == 0 else (38, 45))
        ]
    p = transcribe(f, e)
    assert [n["midi"] for n in p["notes"]] == [43, 38, 45]
    assert p["notes"][0]["observation_id"] == "obs-0"
    assert "attack_group" not in p["notes"][0]
    assert len({n["string"] for n in p["notes"][1:]}) == 2


def test_imported_mixed_gp_keeps_solo_route_and_respects_secondary_lock(monkeypatch):
    from tab_refiner.alignment import chord_comparison
    from tab_refiner.fusion import AnalysisConfig, recording_phrase

    f, e = example()
    draft = []
    for beat, midi, string, fret in ((0, 43, 1, 0), (1, 45, 2, 7), (1, 33, 3, 0)):
        draft.append(
            {
                "beat_position": {"num": beat, "den": 1},
                "base_midi": midi,
                "id": str(midi),
                "string": string,
                "fret": fret,
                "members": [
                    {"id": str(midi), "locked_fields": [], "string": string, "fret": fret, "base_midi": midi}
                ],
            }
        )
    monkeypatch.setattr("tab_refiner.alignment.draft_groups", lambda *a, **kw: draft)
    monkeypatch.setattr("tab_refiner.fusion.draft_groups", lambda *a, **kw: draft)
    config = AnalysisConfig(local_models=True)
    for locked in (False, True):
        draft[-1]["members"][0]["locked_fields"] = ["string"] if locked else []
        comparison = chord_comparison(STATE, f, e, config, 0, 2000000, Event())
        assert not comparison["all_chords"]
        assert comparison["measured_priors"] == {"obs-1": "45"}
        p = recording_phrase(STATE, f, comparison, config, Event(), 0, 2000000, model_audio=e)
        assert p["notes"][1]["source_event_id"] == "45"
        assert len(p["notes"]) == (2 if locked else 3)
