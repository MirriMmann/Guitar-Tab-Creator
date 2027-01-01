"""Generated isolated probes for the string experiment. No melody or real labels."""

import json
from collections import Counter
from time import process_time

import numpy as np

from benchmarks.atlas.string_tone import RATE, measure
from benchmarks.string_calibration import Mark, Setup, build_profile
from benchmarks.string_identity import positions, variants


def probe(midi, string, fret, seed, technique="pick", shift=False):
    rng = np.random.default_rng(seed)
    t = np.arange(round(0.34 * RATE)) / RATE
    fundamental = 440 * 2 ** ((midi - 69 + rng.uniform(-0.08, 0.08)) / 12)
    stiffness = 0.000022 * (1 + 0.22 * (string - 1)) * 2 ** (fret / 6)
    if shift:
        stiffness *= 0.52
    attack = 0.12 + 0.021 * string + rng.normal(0, 0.004)
    y = np.zeros_like(t)
    for k in range(1, 13):
        gain = abs(np.sin(np.pi * k * attack)) + 0.15
        gain *= rng.uniform(0.91, 1.09) / k ** (0.86 if technique == "finger" else 0.65)
        decay = 1.1 + k * (0.29 if technique == "finger" else 0.16) + rng.uniform(-0.25, 0.25)
        if shift:
            decay += 0.5
            gain *= 0.4 + 1.5 * (k % 2)
        hz = k * fundamental * np.sqrt(1 + stiffness * k * k)
        y += gain * np.exp(-decay * t) * np.sin(2 * np.pi * hz * t + rng.uniform(-np.pi, np.pi))
    return 0.55 * y / np.max(np.abs(y)) + rng.normal(0, 0.0006, len(y))


def controls(tuning, technique):
    setup = {"tuning": tuning, "capo": 0, "instrument": "synthetic", "technique": technique}
    metrics = Counter()
    for offset in (0, 3):
        midi = tuning[0] + offset
        options = positions(setup, midi)
        # The second group uses neighbouring frets rather than exact templates.
        marks = []
        signals = []
        start = 0
        for s, f in options:
            for delta in (-1, 1) if offset else (0,):
                signal = probe(midi + delta, s, f + delta, 1000 + s * 10 + delta, technique)
                signals.append(signal)
                stop = start + len(signal)
                marks.append(
                    {
                        "string": s,
                        "fret": f + delta,
                        "onset_us": round(start * 1e6 / RATE),
                        "end_us": round(stop * 1e6 / RATE),
                    }
                )
                start = stop
        profile = build_profile(
            np.concatenate(signals), Setup.model_validate(setup), [Mark.model_validate(m) for m in marks]
        )
        notes = []
        labels = []
        for repeat in range(4):
            for s, f in options:
                t = len(notes) * 1000000
                baseline = options[repeat % len(options)]
                notes.append(
                    {
                        "string": baseline[0],
                        "fret": baseline[1],
                        "onset_us": t,
                        "offset_us": t + 340000,
                        "midi": midi,
                        "cost_components": {"audio": 0.0},
                        "alternatives": [
                            {"string": a, "fret": b, "midi": midi, "cost": 0.0}
                            for a, b in options
                            if (a, b) != baseline
                        ],
                    }
                )
                labels.append((s, f))
        for shift in (False, True):
            tones = [
                measure(probe(midi, s, f, 2000 + i, technique, shift), midi)[0]
                for i, (s, f) in enumerate(labels)
            ]
            results, coverage = variants(notes, tones, setup, profile)
            prefix = "shift_" if shift else ""
            metrics[prefix + "probes"] += len(labels)
            metrics[prefix + "decisive"] += coverage["profile"]
            for mode, rows in results.items():
                for base, note, (s, f) in zip(notes, rows, labels, strict=True):
                    hit = note["string"] == s
                    metrics[prefix + mode] += int(hit)
                    metrics[prefix + mode + "_spoiled"] += int(not hit and base["string"] == s)
                    if mode == "profile" and not f:
                        metrics[prefix + "open_total"] += 1
                        metrics[prefix + "open_correct"] += int(hit)
    return dict(metrics)


def main():
    report = {}
    for instrument, tuning, technique in [
        ("guitar", [63, 58, 54, 49, 44, 39], "pick"),
        ("bass-pick", [43, 38, 33, 28], "pick"),
        ("bass-finger", [43, 38, 33, 28], "finger"),
    ]:
        start = process_time()
        report[instrument] = controls(tuning, technique)
        report[instrument]["cpu_ms"] = round(1000 * (process_time() - start), 2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
