"""Paired ablation of dense-audio recovery on generated single tones and fifths.

Run with python -m benchmarks.distorted_audio after installing local audio models.
No source recordings or reference GP files are used.
"""

import json
from collections import Counter
from threading import Event

import numpy as np

from tab_refiner.fusion import assemble_recording, recognize_recording
from tab_refiner.phrase_review import review_points

TRACK = {"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": 0}


def signal(seed, drive):
    """Fourteen half-second groups, including repeats. Sum before saturation."""
    rng = np.random.default_rng(seed)
    t = np.arange(22050) / 44100
    chunks = []
    expected = []
    for i, midi in enumerate(rng.choice(np.arange(41, 54), size=14, replace=True)):
        pitches = [int(midi)]
        if i % 3:
            pitches.append(int(midi) + 7)
        y = np.zeros_like(t)
        for m in pitches:
            phase = 2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t + rng.random() * 2 * np.pi
            y += sum(np.sin(k * phase + rng.uniform(-0.3, 0.3)) / k for k in range(1, 8))
            expected.append((i * 500000, m))
        y *= 0.8 * np.exp(-1.5 * t) * np.minimum(t * 500, 1)
        chunks.append(np.tanh(drive * y))
    from scipy.signal import butter, sosfilt

    x = sosfilt(butter(2, [250, 3000], fs=44100, btype="bandpass", output="sos"), np.concatenate(chunks))
    return (x * 0.2 + rng.normal(0, 0.005, len(x))).astype(np.float32), expected


def counts(phrase, expected):
    remaining = list(expected)
    stats = Counter(reference=len(expected), review=len(review_points(phrase)))
    for n in phrase["notes"]:
        found = next(
            (key for key in remaining if abs(n["onset_us"] - key[0]) <= 80000 and n["midi"] == key[1]), None
        )
        if found is not None:
            remaining.remove(found)
            stats["correct"] += 1
        else:
            stats["extra"] += 1
            if n["review"] is None:
                stats["extra_outside_review"] += 1
        if (n.get("attack_evidence") or {}).get("kind") == "spectral_attack":
            stats["added"] += 1
            if found is None:
                stats["added_extra"] += 1
    stats["missed"] = len(remaining)
    return stats


def compare(seed, drive):
    x, expected = signal(seed, drive)
    audio = {}
    p, _ = recognize_recording(x, TRACK, 24, 7000000, Event(), local_models=True, capture=audio)
    evidence = audio["evidence"]
    if evidence["status"] != "ready":
        raise RuntimeError(evidence.get("reason", "Basic Pitch unavailable"))
    # Identical measurements and model inference. Only remove the new evidence.
    events = [
        {k: v for k, v in e.items() if k not in ("spectral_attack", "lower_series")}
        for e in evidence["events"]
    ]
    old = assemble_recording(
        TRACK, 24, 7000000, Event(), **{**audio, "evidence": {**evidence, "events": events}}
    )
    return counts(old, expected), counts(p, expected)


def main():
    for name, cases in [
        ("development", [(11, 3), (5, 8), (21, 1), (31, 5)]),
        ("additional", [(seed, drive) for seed, drive in enumerate((1, 2, 3, 4, 5, 6, 7, 8), start=100)]),
    ]:
        before, after = Counter(), Counter()
        for seed, drive in cases:
            baseline, current = compare(seed, drive)
            before.update(baseline)
            after.update(current)
        print(json.dumps({"set": name, "before": before, "after": after}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
