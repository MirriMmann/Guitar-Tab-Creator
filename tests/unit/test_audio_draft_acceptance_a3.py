"""Product-path feasibility metrics must count rejected recordings."""

import io
import wave

import numpy as np
import pytest

from benchmarks.audio_draft_acceptance_a3 import encode_pcm, summarize_delivery, track_bpm


def test_filename_tempo_is_explicit_and_bounded():
    assert track_bpm("00_BN1-129-Eb_solo") == 129
    assert track_bpm("05_SS2-100-C_solo") == 100
    for identity in ("00_BN1-Eb_solo", "00_BN1-999-Eb_solo", "00_BN1-129-Eb_comp"):
        with pytest.raises(ValueError):
            track_bpm(identity)


def test_pcm_is_canonical_and_not_mutated():
    samples = np.array([-1, 0, .5, 1], dtype=np.float32)
    before = samples.copy()
    with wave.open(io.BytesIO(encode_pcm(samples)), "rb") as source:
        assert (source.getnchannels(), source.getsampwidth(), source.getframerate()) == (1, 2, 44100)
        assert np.frombuffer(source.readframes(4), dtype="<i2").tolist() == [-32768, 0, 16384, 32767]
    assert np.array_equal(samples, before)


def test_failed_recording_remains_in_delivery_denominator():
    rows = [
        {"status": "exported", "references": 10, "predictions": 8, "matched": 7},
        {"status": "grid_refused", "references": 20, "predictions": 0, "matched": 0},
    ]
    result = summarize_delivery(rows)
    assert result["coverage"] == .5
    assert result["conditional_recall"] == .7
    assert result["delivered_recall"] == pytest.approx(7 / 30)
    assert result["delivered_f1"] == pytest.approx(14 / 38)
    assert result["status_counts"] == {"exported": 1, "grid_refused": 1}


def test_zero_exports_is_not_success():
    result = summarize_delivery([{"status": "grid_refused", "references": 10, "predictions": 0, "matched": 0}])
    assert result["coverage"] == 0
    assert result["precision"] is None
    assert result["conditional_recall"] is None
    assert result["delivered_recall"] == 0
    assert result["delivered_f1"] == 0
