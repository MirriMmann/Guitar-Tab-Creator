from threading import Event

import numpy as np
import pytest

from benchmarks import basic_pitch_onnx as bp
from benchmarks.basic_pitch_candidates import model_predictions, select_candidates
from benchmarks.multimodal_evaluation import PredictedClip, Prediction


@pytest.mark.parametrize("length", [1, bp.WINDOW_STRIDE - bp.PAD_SAMPLES, bp.WINDOW_STRIDE * 2 + 1])
def test_windows_reproduce_padding_and_overlap(length):
    samples = np.arange(length, dtype=np.float32)
    padded = np.pad(samples, (bp.PAD_SAMPLES, 0))
    actual = list(bp.audio_windows(samples))
    expected = []
    for first in range(0, len(padded), bp.WINDOW_STRIDE):
        window = padded[first : first + bp.WINDOW_SAMPLES]
        expected.append(np.pad(window, (0, bp.WINDOW_SAMPLES - len(window)))[None, :, None])
    assert len(actual) == len(expected)
    for received, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(received, reference)


class StubRuntime:
    class RunOptions:
        terminate = False


class StubSession:
    def __init__(self):
        self.calls = 0

    def run(self, names, inputs, options):
        assert names == [name for name, _ in bp.OUTPUTS.values()]
        assert inputs[bp.INPUT_NAME].shape == (1, bp.WINDOW_SAMPLES, 1)
        assert not options.terminate
        self.calls += 1
        return [
            np.full((1, bp.WINDOW_FRAMES, bins), self.calls, dtype=np.float32)
            for _, bins in bp.OUTPUTS.values()
        ]


def test_fixed_window_stream_trims_and_cancels(monkeypatch):
    monkeypatch.setattr(bp, "check_memory", lambda: 0)
    model = bp.BasicPitchOnnx.__new__(bp.BasicPitchOnnx)
    model.session, model.runtime = StubSession(), StubRuntime()
    pcm = np.zeros(bp.WINDOW_STRIDE * 2, dtype=np.float32)
    result = model.infer(pcm)
    assert model.session.calls == 2
    for key, (_, bins) in bp.OUTPUTS.items():
        assert result[key].shape == (len(pcm) * bp.FPS // bp.RATE, bins)
        assert np.all(result[key][: bp.KEPT_FRAMES] == 1)
        assert np.all(result[key][bp.KEPT_FRAMES :] == 2)

    cancel = Event()
    with pytest.raises(InterruptedError):
        model.infer(pcm, cancel, lambda _count: cancel.set())
    assert model.session.calls == 3
    with pytest.raises(InterruptedError):
        model.infer(pcm, cancel)
    assert model.session.calls == 3


def test_rejects_invalid_or_oversized_pcm_and_unverified_weights(tmp_path):
    for invalid in (
        np.zeros((8, 2), dtype=np.float32),
        np.zeros(8),
        np.array([np.nan], dtype=np.float32),
        np.broadcast_to(np.float32(0), (bp.MAX_SAMPLES + 1,)),
    ):
        with pytest.raises(ValueError):
            bp.validate_pcm(invalid)
    weights = tmp_path / "unknown.onnx"
    weights.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="pinned official artifact"):
        bp.model_bytes(weights)


def test_decoder_recovers_repeated_short_notes_without_nan_on_silence():
    frames = np.zeros((40, bp.NOTE_BINS), dtype=np.float32)
    onsets = np.zeros_like(frames)
    assert bp.decode_frames({"note": frames, "onset": onsets}) == []
    pitch_bin = 64 - bp.FIRST_MIDI
    frames[5:13, pitch_bin] = 0.8
    frames[14:24, pitch_bin] = 0.8
    onsets[[5, 14], pitch_bin] = 0.9
    activations = {"note": frames, "onset": onsets}
    notes = bp.note_candidates(activations, 470_000, bp.PROFILES["short"])
    assert [(note["start_frame"], note["end_frame"], note["midi"]) for note in notes] == [
        (5, 13, 64),
        (14, 24, 64),
    ]
    assert all("periodicity" not in note for note in notes)
    np.testing.assert_array_equal(frames[5:13, pitch_bin], np.full(8, 0.8, dtype=np.float32))
    assert np.all(np.diff(bp.frame_times(bp.WINDOW_FRAMES * 3)) > 0)
    cancel = Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        bp.decode_frames(activations, cancel=cancel)


def test_model_selection_preserves_supported_notes_and_requires_independent_transients():
    baseline = PredictedClip(
        id="recording",
        source_sha256="0" * 64,
        events=[
            Prediction(id="obs-0", onset_us=100_000, offset_us=240_000, midi=64, string=1, fret=0),
            Prediction(
                id="obs-1", onset_us=400_000, offset_us=550_000, midi=67, string=1, fret=3, candidates=[69]
            ),
        ],
    )
    observations = [
        {
            "id": "obs-0",
            "midi": 64,
            "periodicity": 0.99,
            "alternatives": [76],
            "attack_evidence": {"status": "supported"},
        },
        {
            "id": "obs-1",
            "midi": 67,
            "periodicity": 0.81,
            "alternatives": [69],
            "attack_evidence": {"status": "ambiguous"},
        },
    ]
    attacks = [
        {
            "onset_us": onset,
            "midi": pitch,
            "status": "rejected",
            "reason": reason,
            "periodicity": 0.9,
            "pitch_consensus": 0.75,
            "pitch_window_coverage": 0.8,
        }
        for onset, pitch, reason in ((650_000, 40, "sustained_pitch"), (900_000, 45, "weak_change"))
    ]
    model_events = [
        {"onset_us": onset, "offset_us": onset + 200_000, "midi": midi, "onset_activation": 0.8}
        for onset, midi in ((100_000, 76), (405_000, 69), (650_000, 40), (905_000, 45), (1_200_000, 110))
    ]
    pool, selected, receipt, decisions = select_candidates(
        baseline, observations, attacks, model_predictions(baseline, model_events), model_events, 40, 88
    )
    assert selected.events[0] == baseline.events[0]
    assert [(n.onset_us, n.midi, n.string) for n in selected.events] == [
        (100_000, 64, 1),
        (400_000, 69, None),
        (900_000, 45, None),
    ]
    assert len(pool.events) == 6
    assert (
        receipt["ambiguous_replacements"]
        == receipt["recovered_attacks"]
        == receipt["outside_instrument"]
        == 1
    )
    assert observations[0]["periodicity"] == 0.99
    assert [decision["status"] for decision in decisions] == [
        "unconfirmed",
        "measured_alternative",
        "unconfirmed",
        "corroborated_transient",
        "outside_instrument",
    ]
    assert all(not note.strong_fields for note in selected.events)
