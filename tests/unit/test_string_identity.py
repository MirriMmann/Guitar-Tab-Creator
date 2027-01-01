import json
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
from scipy.io.wavfile import write

from benchmarks.atlas.string_tone import RATE, calibrated, measure
from benchmarks.string_calibration import load_profiles
from benchmarks.string_controls import probe
from benchmarks.string_identity import evaluate, extract, freeze, positions, rerank, variants

SETUP = {"tuning": [64, 59, 55, 50, 45, 40], "capo": 0, "technique": "pick", "instrument": "fixture"}
PAIR = [(1, 0), (2, 5)]


def sample(s=1, seed=0):
    return probe(64, s, PAIR[s - 1][1], seed)


def tone(s, seed=0):
    value, reason = measure(sample(s, seed), 64)
    assert reason is None
    return value


def note(i=0):
    return {
        "midi": 64,
        "string": 1,
        "fret": 0,
        "onset_us": i * 350000,
        "offset_us": i * 350000 + 340000,
        "observation_id": f"obs-{i}",
        "cost_components": {"audio": 0.0},
        "alternatives": [
            {"midi": 64, "string": 2, "fret": 5, "cost": 0.0},
            {"midi": 65, "string": 1, "fret": 1, "cost": -1.0},
        ],
    }


def test_stiffness_and_relative_power_independent_of_gain():
    a = tone(1)
    b, reason = measure(sample() * 0.2, 64)
    assert reason is None
    assert a.stiffness == pytest.approx(0.000022, rel=0.12)
    assert np.allclose(a.power, b.power)
    assert np.allclose(a.decay, b.decay)
    assert np.linalg.norm(a.decay) > 0


@pytest.mark.parametrize("bad", ["short", "clipped", "noise", "silent", "vibrato", "mix", "nonfinite"])
def test_reject_unreliable_tone(bad):
    x = sample()
    if bad == "short":
        x = x[:5000]
    elif bad == "clipped":
        x = np.clip(10 * x, -1, 1)
    elif bad == "noise":
        x = np.random.default_rng(4).normal(0, 0.05, len(x))
    elif bad == "silent":
        x *= 0
    elif bad == "vibrato":
        axis = np.arange(len(x))
        x = np.interp(axis + 40 * np.sin(2 * np.pi * 6 * axis / RATE), axis, x)
    elif bad == "mix":
        x += probe(69, 1, 5, 12)
    else:
        x[3500] = np.nan
    assert measure(x, 64)[0] is None


def test_chord_and_neighbouring_onset_boundaries():
    a = note()
    b = {**note(1), "onset_us": 100000, "attack_group": "a"}
    tones, reasons = extract(np.concatenate([sample(), sample()]), [a, b])
    assert tones == [None, None]
    assert reasons == {"short": 1, "group": 1}


def test_complete_profile_and_permutation():
    profile = {pos: tone(pos[0]) for pos in PAIR}
    x = tone(2, 4)
    good = calibrated(x, PAIR, profile)
    assert good[PAIR[1]] > good[PAIR[0]]
    assert max(good.values()) <= 0.05
    assert calibrated(x, PAIR, profile, True)[PAIR[0]] == good[PAIR[1]]
    assert not calibrated(x, PAIR, {PAIR[0]: tone(1)})
    assert not calibrated(x, PAIR, {(1, 1): tone(1), PAIR[1]: tone(2)})
    assert not calibrated(x, PAIR, {pos: x for pos in PAIR})


def test_incomplete_profile_preserves_entire_original():
    notes = [note(), note(1)]
    saved = deepcopy(notes)
    results, counts = variants(notes, [tone(2), tone(2, 5)], SETUP, {pos: tone(pos[0]) for pos in PAIR})
    assert counts["profile"] == 0
    assert results["profile"] == results["permuted"] == notes == saved


def test_capo_and_unavailable_positions():
    assert positions({**SETUP, "capo": 2}, 64)[0] == (2, 3)
    assert not positions(SETUP, 39)
    assert positions(SETUP, 88) == [(1, 24)]


def test_replay_preserves_clock_voices_and_contact():
    n = note()
    assert freeze([n], [{**n, "midi": 65}]) == [n]
    with pytest.raises(ValueError):
        freeze([n], [{**n, "offset_us": 10}])
    with pytest.raises(ValueError):
        freeze([n], [])
    assert rerank([n], [0], [{(2, 5): 0.04}])[0]["string"] == 2
    n["cost_components"]["contact"] = -0.02
    assert rerank([n], [0], [{(2, 5): 0.04}]) == [n]


def test_spoiled_count_does_not_cancel_a_fix():
    a, b = note(), note(1)
    other = [{**n, "string": 2, "fret": 5} for n in (a, b)]
    truth = [(0, [a]), (350000, [other[1]])]
    stats = evaluate({"base": [a, b], "test": other}, [(truth, "complete", 0, 700000)])["test"]
    assert stats["fixed"] == stats["spoiled"] == 1
    with pytest.raises(ValueError):
        evaluate({"base": [a], "bad": [{**a, "midi": 65}]}, [])


def manifest():
    return {
        "targets": {"sample": {"session": "target", "setup": SETUP}},
        "takes": [
            {
                "session": "separate",
                "setup": SETUP,
                "source": {"relative_path": "test.wav", "sha256": "0" * 64},
                "provenance": "player_confirmed",
                "notes": [{"string": 1, "fret": 0, "onset_us": 0, "end_us": 340000}],
            }
        ],
    }


@pytest.mark.parametrize("leak", ["source", "session", "gp", "prediction"])
def test_never_learn_from_evaluation_or_unconfirmed_labels(tmp_path, leak):
    data = manifest()
    take = data["takes"][0]
    if leak == "source":
        take["source"]["sha256"] = "a" * 64
    elif leak == "session":
        take["session"] = "target"
    else:
        take["provenance"] = leak
    with pytest.raises(ValueError):
        load_profiles(data, {"sample": {"video": {"sha256": "a" * 64}}}, tmp_path, tmp_path)


def test_repetitions_vote_only_for_measured_notes():
    a = note()
    b = {
        **note(1),
        "string": 2,
        "fret": 5,
        "alternatives": [{"midi": 64, "string": 1, "fret": 0, "cost": 0.0}],
    }
    runs, counts = variants([a, b], [tone(1), tone(1)], SETUP, None)
    assert counts["repeats"] == 1
    assert len({n["string"] for n in runs["repeats"]}) == 1
    missing, _ = variants([a, b], [None, tone(1)], SETUP, None)
    assert all(variant == [a, b] for variant in missing.values())


def test_load_separate_recording(tmp_path):
    source = tmp_path / "test.wav"
    write(source, RATE, sample().astype("float32"))
    data = manifest()
    take = data["takes"][0]
    take["source"]["sha256"] = sha256(source.read_bytes()).hexdigest()
    (tmp_path / "sample").mkdir()
    (tmp_path / "sample" / "data.json").write_text(json.dumps({"track": SETUP}), encoding="utf8")
    cases = {"sample": {"video": {"sha256": "a" * 64}}}
    assert (1, 0) in load_profiles(data, cases, tmp_path, tmp_path)["sample"]
    take["setup"] = {**SETUP, "technique": "finger"}
    assert not load_profiles(data, cases, tmp_path, tmp_path)
