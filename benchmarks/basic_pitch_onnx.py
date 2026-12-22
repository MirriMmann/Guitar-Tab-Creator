"""Bounded CPU adapter for the official Basic Pitch 0.4.0 ONNX graph.

Window and event-decoding logic adapted from Basic Pitch, Copyright 2022
Spotify AB, Apache-2.0 (upstream NOTICE in basic-pitch-NOTICE.txt).
Adapted for bounded PCM, separate audio evidence, cancellation, and CPU-only
inference without the training framework or MIDI rendering dependencies.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread

import numpy as np
from scipy.signal import argrelmax

from benchmarks.process_memory import peak_memory

UPSTREAM_COMMIT = "9991303bba609a3b93089d13ec80d1d495083596"
MODEL_SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
MODEL_PATH = "basic_pitch/saved_models/icassp_2022/nmp.onnx"
MODEL_BYTES = 230_444
ORT_VERSION = "1.23.2"
RATE = 22_050
FFT_HOP = 256
FPS = RATE // FFT_HOP
WINDOW_SAMPLES = RATE * 2 - FFT_HOP
WINDOW_FRAMES = FPS * 2
OVERLAP_FRAMES = 30
TRIM = OVERLAP_FRAMES // 2
PAD_SAMPLES = TRIM * FFT_HOP
WINDOW_STRIDE = WINDOW_SAMPLES - OVERLAP_FRAMES * FFT_HOP
KEPT_FRAMES = WINDOW_FRAMES - OVERLAP_FRAMES
FIRST_MIDI = 21
NOTE_BINS = 88
MAX_SAMPLES = RATE * 120
MEMORY_BUDGET_BYTES = 512 * 1024**2
INPUT_NAME = "serving_default_input_2:0"
OUTPUTS = {
    "note": ("StatefulPartitionedCall:1", NOTE_BINS),
    "onset": ("StatefulPartitionedCall:2", NOTE_BINS),
    "contour": ("StatefulPartitionedCall:0", NOTE_BINS * 3),
}


@dataclass(frozen=True)
class DecoderSettings:
    min_frames: int = 11
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3
    energy_tolerance: int = 11


PROFILES = {"default": DecoderSettings(), "short": DecoderSettings(min_frames=5)}


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Basic Pitch analysis cancelled")


def check_memory():
    peak = peak_memory()
    if peak > MEMORY_BUDGET_BYTES:
        raise MemoryError("Basic Pitch process exceeded the 512 MiB working-set budget")
    return peak


def model_bytes(path: Path):
    with path.open("rb") as stream:
        data = stream.read(MODEL_BYTES + 1)
    if len(data) != MODEL_BYTES or hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("Basic Pitch ONNX model differs from the pinned official artifact")
    return data


def validate_pcm(samples):
    if samples.ndim != 1 or samples.dtype != np.float32 or not 0 < samples.size <= MAX_SAMPLES:
        raise ValueError("Basic Pitch requires mono float32 PCM at 22050 Hz, up to 120 seconds")
    if not np.isfinite(samples).all():
        raise ValueError("Invalid PCM samples")


def audio_windows(samples):
    """One fixed-size window at a time, with the upstream half-overlap padding."""
    validate_pcm(samples)
    for padded_start in range(0, len(samples) + PAD_SAMPLES, WINDOW_STRIDE):
        source_start = padded_start - PAD_SAMPLES
        first = max(0, source_start)
        last = min(len(samples), source_start + WINDOW_SAMPLES)
        window = np.zeros((1, WINDOW_SAMPLES, 1), dtype=np.float32)
        window[0, first - source_start : last - source_start, 0] = samples[first:last]
        yield window


class BasicPitchOnnx:
    def __init__(self, model: Path):
        data = model_bytes(model)
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("Install the separate Basic Pitch CPU benchmark environment") from error
        if ort.__version__ != ORT_VERSION:
            raise ValueError(f"Expected ONNX Runtime {ORT_VERSION}, got {ort.__version__}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
        self.runtime = ort
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Unexpected ONNX execution provider")
        if [i.name for i in self.session.get_inputs()] != [INPUT_NAME] or {
            o.name for o in self.session.get_outputs()
        } != {name for name, _ in OUTPUTS.values()}:
            raise ValueError("Unexpected Basic Pitch graph interface")
        check_memory()

    def infer(self, samples, cancel=None, progress=None):
        check_cancel(cancel)
        validate_pcm(samples)
        frame_count = len(samples) * FPS // RATE
        output = {key: np.empty((frame_count, bins), dtype=np.float32) for key, (_, bins) in OUTPUTS.items()}
        options = self.runtime.RunOptions()
        finished = Event()

        def watch_cancel():
            while not finished.is_set():
                if cancel.wait(0.05):
                    options.terminate = True
                    return

        watcher = Thread(target=watch_cancel, daemon=True) if cancel is not None else None
        if watcher is not None:
            watcher.start()
        written = 0
        try:
            for index, window in enumerate(audio_windows(samples)):
                if written == frame_count:
                    break
                check_cancel(cancel)
                values = self.session.run(
                    [name for name, _ in OUTPUTS.values()], {INPUT_NAME: window}, options
                )
                check_cancel(cancel)
                count = min(KEPT_FRAMES, frame_count - written)
                for (key, (_, bins)), value in zip(OUTPUTS.items(), values, strict=True):
                    if value.shape != (1, WINDOW_FRAMES, bins) or value.dtype != np.float32:
                        raise ValueError("Unexpected ONNX output shape or type")
                    if not np.isfinite(value).all():
                        raise ValueError("Non-finite ONNX activations")
                    output[key][written : written + count] = value[0, TRIM : TRIM + count]
                written += count
                check_memory()
                if progress is not None:
                    progress(index + 1)
            check_cancel(cancel)
            if written != frame_count:
                raise RuntimeError("Incomplete Basic Pitch frame stream")
            return output
        except Exception:
            check_cancel(cancel)
            raise
        finally:
            finished.set()
            if watcher is not None:
                watcher.join()


def inferred_onsets(frames, onsets):
    # The first two frames have no complete history. Silent/constant arrays
    # must stay finite instead of dividing by zero in the upstream rescaling.
    delta = np.zeros(frames.shape, dtype=np.float64)
    delta[2:] = np.maximum(
        0,
        np.minimum(frames[2:].astype(np.float64) - frames[1:-1], frames[2:].astype(np.float64) - frames[:-2]),
    )
    maximum = float(delta.max(initial=0))
    if maximum == 0:
        return onsets
    return np.maximum(onsets, float(onsets.max()) * delta / maximum)


def clear_energy(energy, low, high, pitch_bin):
    energy[low:high, max(0, pitch_bin - 1) : min(NOTE_BINS, pitch_bin + 2)] = 0


def decode_frames(activations, settings=PROFILES["default"], cancel=None):
    """Upstream onset-first and residual-energy decoder, in model frame coordinates."""
    check_cancel(cancel)
    frames, onsets = activations["note"], activations["onset"]
    if frames.shape != onsets.shape or frames.ndim != 2 or frames.shape[1] != NOTE_BINS:
        raise ValueError("Invalid Basic Pitch note/onset matrix")
    if len(frames) > MAX_SAMPLES * FPS // RATE or not all(np.isfinite(a).all() for a in (frames, onsets)):
        raise ValueError("Invalid or oversized Basic Pitch activations")
    if len(frames) < 2:
        return []
    onsets = inferred_onsets(frames, onsets)
    times, pitches = argrelmax(onsets, axis=0)
    events = []
    energy = frames.astype(np.float64, copy=True)
    last_frame = len(frames) - 1

    def add_event(first, end, pitch_bin):
        if end - first > settings.min_frames:
            activation = float(np.mean(frames[first:end, pitch_bin]))
            events.append((int(first), int(end), int(pitch_bin + FIRST_MIDI), activation))

    for first, pitch_bin in zip(times[::-1], pitches[::-1], strict=True):
        check_cancel(cancel)
        if onsets[first, pitch_bin] < settings.onset_threshold:
            continue
        end, quiet = first + 1, 0
        while end < last_frame and quiet < settings.energy_tolerance:
            quiet = quiet + 1 if energy[end, pitch_bin] < settings.frame_threshold else 0
            end += 1
        end -= quiet
        if end - first > settings.min_frames:
            clear_energy(energy, first, end, pitch_bin)
            add_event(first, end, pitch_bin)

    # Residual activations can contain a sustained note without a peak in the
    # onset matrix. Recover them with the same neighbour suppression as upstream.
    while float(energy.max()) > settings.frame_threshold:
        check_cancel(cancel)
        middle, pitch_bin = np.unravel_index(energy.argmax(), energy.shape)
        energy[middle, pitch_bin] = 0
        end, quiet = middle + 1, 0
        while end < last_frame and quiet < settings.energy_tolerance:
            quiet = quiet + 1 if energy[end, pitch_bin] < settings.frame_threshold else 0
            clear_energy(energy, end, end + 1, pitch_bin)
            end += 1
        end -= 1 + quiet
        first, quiet = middle - 1, 0
        while first > 0 and quiet < settings.energy_tolerance:
            quiet = quiet + 1 if energy[first, pitch_bin] < settings.frame_threshold else 0
            clear_energy(energy, first, first + 1, pitch_bin)
            first -= 1
        first += 1 + quiet
        add_event(first, end, pitch_bin)
    check_cancel(cancel)
    return events


def frame_times(count):
    # Basic Pitch 0.4.0 compensates its window/frame clock by this correction.
    indices = np.arange(count)
    correction = FFT_HOP / RATE * (WINDOW_FRAMES - WINDOW_SAMPLES / FFT_HOP) + 0.0018
    return indices * FFT_HOP / RATE - indices // WINDOW_FRAMES * correction


def note_candidates(activations, duration_us, settings=PROFILES["default"], cancel=None):
    times = frame_times(len(activations["note"]))
    notes = []
    for first, end, midi, activation in decode_frames(activations, settings, cancel):
        onset = round(float(times[first]) * 1e6)
        offset = min(duration_us, round(float(times[end]) * 1e6))
        if 0 <= onset < offset:
            notes.append(
                {
                    "onset_us": onset,
                    "offset_us": offset,
                    "midi": midi,
                    "activation": activation,
                    "onset_activation": float(activations["onset"][first, midi - FIRST_MIDI]),
                    "start_frame": first,
                    "end_frame": end,
                }
            )
    return sorted(notes, key=lambda n: (n["onset_us"], n["midi"], n["offset_us"]))
