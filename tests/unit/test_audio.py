import threading

import numpy as np
import pytest

from tab_refiner.audio import AudioConfig, extract_features, frequency_midi, midi_frequency, segment_frames
from tab_refiner.media import Cancelled


def melody(notes=(64, 67, 69, 71), spacing=0.5, distortion=0, background=False, seed=42):
    rng = np.random.default_rng(seed)
    rate = 44100
    samples = np.zeros(round((len(notes) * spacing + 0.6) * rate), dtype=np.float32)
    truth = []
    for i, midi in enumerate(notes):
        onset = 0.3 + i * spacing
        duration = spacing * 0.83
        t = np.arange(round(duration * rate)) / rate
        frequency = float(midi_frequency(midi))
        envelope = np.minimum(t / 0.008, 1) * np.minimum((duration - t) / 0.025, 1) * np.exp(-t * 0.8)
        tone = (
            sum(np.sin(2 * np.pi * frequency * h * t + rng.uniform(-0.2, 0.2)) / h**1.4 for h in range(1, 7))
            * envelope
            * 0.3
        )
        if distortion:
            tone = np.tanh(tone * distortion) / max(1, distortion / 3)
        start = round(onset * rate)
        samples[start : start + len(tone)] += tone
        truth.append(
            {"midi": midi, "onset_us": round(onset * 1e6), "offset_us": round((onset + duration) * 1e6)}
        )
    if background:
        t = np.arange(len(samples)) / rate
        samples += (0.10 * np.sin(2 * np.pi * 110 * t) + 0.06 * np.sin(2 * np.pi * 164.81 * t)).astype(
            np.float32
        )
        for start in range(0, len(samples), round(rate * 0.25)):
            count = min(2000, len(samples) - start)
            samples[start : start + count] += (
                rng.normal(size=count) * np.exp(-np.arange(count) / 200) * 0.15
            ).astype(np.float32)
    return samples, truth


def test_frequency_midi_cents_and_unknown_silence():
    assert float(frequency_midi(440)) == 69
    assert float(frequency_midi(880)) == 81
    assert float(frequency_midi(float(midi_frequency(69.25)))) == pytest.approx(69.25)
    silent = extract_features(np.zeros(44100, dtype=np.float32), AudioConfig())
    assert not silent["observations"]
    assert all(f["midi"] is None for f in silent["frames"])


@pytest.mark.parametrize("distortion", [0, 6])
def test_clean_and_distorted_melody_keep_octaves_and_attacks(distortion):
    samples, truth = melody(distortion=distortion)
    result = extract_features(samples, AudioConfig())
    observations = result["observations"]
    assert len(observations) == len(truth)
    for predicted, expected in zip(observations, truth):
        assert abs(predicted["midi"] - expected["midi"]) < 0.5
        assert abs(predicted["onset_us"] - expected["onset_us"]) <= 50000
    assert all(f["candidates"][-1]["midi"] is None for f in result["frames"])


def test_channel_cancellation_is_detected_without_destroying_pitch():
    samples, _ = melody(notes=(52,))
    result = extract_features(np.stack((samples, -samples), axis=1), AudioConfig())
    assert result["channel"]["sum_ratio"] < 0.01
    assert result["warnings"]
    assert round(result["observations"][0]["midi"]) == 52


def test_cancel_during_feature_extraction():
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        extract_features(np.zeros(44100, dtype=np.float32), AudioConfig(), cancel=cancel)


@pytest.mark.parametrize("source_midi,pitch_scale", [(69, 1), (57, 2)])
def test_half_speed_recording_preserved_or_shifted_pitch(source_midi, pitch_scale):
    samples, _ = melody(notes=(source_midi,))
    result = extract_features(
        samples, AudioConfig(), start_us=125000, time_scale=0.5, pitch_scale=pitch_scale
    )
    observation = result["observations"][0]
    assert abs(observation["midi"] - 69) < 0.5
    assert abs(observation["onset_us"] - 275000) < 30000
    assert result["step_us"] == pytest.approx(220 / 22050 * 0.5 * 1e6)


@pytest.mark.parametrize("midi", [23, 28, 33, 38, 43])
def test_low_bass_notes_retain_fundamental_and_octave(midi):
    samples, _ = melody(notes=(midi,), spacing=0.9)
    result = extract_features(samples, AudioConfig(fmin=25.0, fmax=800.0))
    assert len(result["observations"]) == 1
    assert abs(result["observations"][0]["midi"] - midi) < 0.5


@pytest.mark.parametrize("midi", [38, 63])
@pytest.mark.parametrize("third_partial", [0.0, 0.25])
def test_overtone_needs_odd_partial_to_prefer_lower_octave(midi, third_partial):
    t = np.arange(44100) / 44100
    f = float(midi_frequency(midi))
    samples = (np.sin(4 * np.pi * f * t) + third_partial * np.sin(6 * np.pi * f * t)) * 0.4
    samples *= np.clip((t - 0.18) / 0.008, 0, 1) * np.clip((0.8 - t) / 0.03, 0, 1)
    result = extract_features(samples.astype(np.float32), AudioConfig(fmin=30.0))
    assert len(result["observations"]) == 1
    note = result["observations"][0]
    assert note["midi"] == pytest.approx(midi if third_partial else midi + 12, abs=0.5)
    assert midi + 12 in note["alternatives"]


def test_attack_after_voiced_run_cannot_make_zero_duration():
    frames = [
        {"midi": 40 if i < 5 else None, "periodicity": 0.99, "rms": 0.1, "candidates": []} for i in range(13)
    ]
    flux = np.zeros(13)
    flux[5] = 1
    result = segment_frames(frames, flux, 0, 10_000)
    assert len(result) == 1
    assert result[0]["onset_us"] == 0
    assert result[0]["offset_us"] == 50_000


def test_delayed_bass_periodicity_uses_earlier_attack_once():
    frames = [
        {
            "midi": 40 if 20 <= i < 30 or 40 <= i < 50 else None,
            "periodicity": 0.98,
            "rms": 0.1,
            "candidates": [],
        }
        for i in range(55)
    ]
    novelty = np.zeros(110)
    novelty[12] = 1
    novelty[39] = 0.4
    novelty[59] = 0.9
    result = segment_frames(frames, np.zeros(55), 0, 10_000, novelty=novelty)
    assert [note["onset_us"] for note in result] == [60_000, 295_000]
    assert all(note["offset_us"] > note["onset_us"] for note in result)
    assert result[0]["offset_us"] <= result[1]["onset_us"]
