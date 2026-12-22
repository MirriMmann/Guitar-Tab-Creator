"""Fixed generated signals with known attacks, pitches and sounding lengths."""

import hashlib
from dataclasses import dataclass

import numpy as np

GUITAR = [64, 59, 55, 50, 45, 40]
BASS = [43, 38, 33, 28]
RATE = 44_100
SEED = 707


@dataclass(frozen=True)
class Probe:
    name: str
    instrument: str
    duration: float
    # Each tuple contains the onset in seconds, duration, MIDI and amplitude.
    notes: tuple
    weak_fundamental: bool = False
    noise: bool = False


PROBES = (
    Probe(
        "repeat",
        "guitar",
        2.8,
        (
            (0.2, 0.075, 64, 0.8),
            (0.3, 0.075, 64, 0.42),
            (0.4, 0.10, 64, 0.7),
            (0.54, 0.11, 67, 0.8),
            (0.7, 0.26, 67, 0.55),
            (1.18, 0.1, 64, 0.2),
            (1.32, 0.1, 64, 0.7),
            (1.5, 0.6, 64, 0.7),
        ),
    ),
    Probe(
        "bass-low",
        "bass",
        4.0,
        (
            (0.2, 0.35, 28, 0.7),
            (0.62, 0.18, 28, 0.55),
            (0.87, 0.26, 31, 0.8),
            (1.2, 0.17, 33, 0.5),
            (1.44, 0.16, 33, 0.7),
            (1.7, 0.4, 38, 0.8),
            (2.22, 0.3, 40, 0.65),
            (2.64, 0.45, 28, 0.7),
        ),
        True,
    ),
    Probe(
        "overlap",
        "guitar",
        3.2,
        (
            (0.2, 0.76, 52, 0.7),
            (0.42, 0.74, 59, 0.45),
            (0.65, 0.62, 64, 0.55),
            (1.4, 0.58, 55, 0.7),
            (1.4, 0.65, 62, 0.6),
            (1.4, 0.74, 67, 0.45),
            (2.08, 0.55, 64, 0.65),
            (2.32, 0.55, 71, 0.5),
        ),
    ),
    Probe(
        "octaves",
        "guitar",
        3.2,
        (
            (0.15, 0.42, 40, 0.65),
            (0.68, 0.35, 52, 0.7),
            (1.13, 0.36, 64, 0.7),
            (1.6, 0.38, 76, 0.7),
            (2.05, 0.48, 47, 0.6),
        ),
        True,
    ),
    Probe(
        "windows",
        "guitar",
        4.0,
        (
            (0.12, 0.45, 64, 0.6),
            (1.53, 0.10, 67, 0.8),
            (1.66, 0.33, 69, 0.6),
            (2.0, 0.42, 64, 0.7),
            (3.21, 0.13, 71, 0.7),
            (3.37, 0.11, 71, 0.55),
            (3.7, 0.29, 64, 0.7),
        ),
    ),
    Probe("silence", "guitar", 2.2, ()),
    Probe("noise", "guitar", 2.2, (), noise=True),
)


def generate_probes():
    rng = np.random.default_rng(SEED)
    for probe in PROBES:
        pcm = np.zeros(round(probe.duration * RATE), dtype=np.float32)
        truth = []
        for index, (onset, length, midi, amplitude) in enumerate(probe.notes):
            first, count = round(onset * RATE), round(length * RATE)
            time = np.arange(count) / RATE
            frequency = 440 * 2 ** ((midi - 69) / 12)
            weights = (0.10, 0.85, 0.45, 0.19, 0.10) if probe.weak_fundamental else (1, 0.45, 0.25, 0.12)
            tone = sum(
                weight * np.sin(2 * np.pi * harmonic * frequency * time + rng.uniform(-0.2, 0.2))
                for harmonic, weight in enumerate(weights, 1)
            )
            envelope = (
                np.minimum(time / 0.004, 1) * np.minimum((length - time) / 0.012, 1) * np.exp(-2 * time)
            )
            pcm[first : first + count] += (tone * envelope * amplitude).astype(np.float32)
            truth.append(
                {
                    "id": f"note-{index}",
                    "onset_us": round(onset * 1e6),
                    "offset_us": round((onset + length) * 1e6),
                    "midi": midi,
                    "onset_uncertainty_us": 1,
                }
            )
        if probe.noise:
            pcm += rng.normal(0, 0.0005, len(pcm)).astype(np.float32)
            first = RATE // 2
            pcm[first : first + 600] += (rng.normal(0, 0.02, 600) * np.exp(-np.arange(600) / 75)).astype(
                np.float32
            )
        peak = float(np.abs(pcm).max())
        if peak > 0.8:
            pcm *= 0.8 / peak
        duration_us = round(len(pcm) / RATE * 1e6)
        identity = f"synthetic-{probe.name}"
        yield (
            pcm,
            {
                "id": identity,
                "session_id": identity,
                "split": "development",
                "previously_used": False,
                "instrument": probe.instrument,
                "playing": "unknown",
                "condition": probe.name,
                "source": {
                    "relative_path": f"synthetic/{identity}.wav",
                    "sha256": hashlib.sha256(pcm).hexdigest(),
                    "duration_us": duration_us,
                },
                "start_us": 0,
                "end_us": duration_us,
                "tuning": BASS if probe.instrument == "bass" else GUITAR,
                "annotation": "complete",
                "provenance": "developer_reviewed",
                "annotation_method": "Known generated PCM event intervals; synthetic diagnostic only",
                "notes": truth,
            },
        )
