"""Frozen original PCM controls for expression measurements and musical quantization."""

import json

import numpy as np

from tab_refiner.audio import AudioConfig, extract_features
from tab_refiner.gp import ROOT
from tab_refiner.rhythm import ALGORITHM as RHYTHM_ALGORITHM
from tab_refiner.rhythm import RhythmGrid, quantize_events, tempo_candidates
from tab_refiner.techniques import ALGORITHM as TECHNIQUE_ALGORITHM
from tab_refiner.techniques import measure_curve


def main():
    protocol = json.loads((ROOT / "benchmarks/protocol-stage5.json").read_text(encoding="utf8"))
    rng = np.random.default_rng(protocol["seed"])
    records = []
    for kind, count in protocol["technique_clips"].items():
        for index in range(count):
            midi = 40 if index % 4 == 0 else int(rng.integers(60, 72))
            duration = 1.0 if kind == "slide" else 1.25
            rate = 44100
            t = np.arange(round(duration * rate)) / rate
            depth, frequency = 0.0, None
            if kind == "bend":
                depth = float([100, 175, 200, 300][index % 4])
                cents = np.interp(t, [0, 0.2, 0.75, duration], [0, 0, depth, depth])
            elif kind == "bend_release":
                depth = float([100, 175, 200][index % 3])
                cents = np.interp(t, [0, 0.15, 0.5, 0.7, 1.1, duration], [0, 0, depth, depth, 0, 0])
            elif kind == "vibrato":
                depth, frequency = float(rng.uniform(30, 65)), float(rng.uniform(4, 8))
                cents = depth * np.sin(2 * np.pi * frequency * t)
            elif kind == "slide":
                depth = float([200, 300, 400][index % 3])
                cents = depth * t / duration
            else:
                cents = np.zeros_like(t)
            phase = 2 * np.pi * np.cumsum(440 * 2 ** ((midi - 69 + cents / 100) / 12)) / rate
            envelope = np.minimum(t / 0.008, 1) * np.minimum((duration - t) / 0.02, 1)
            tone = (np.sin(phase) + 0.2 * np.sin(phase * 2)) * envelope * 0.4
            samples = tone + rng.normal(0, 0.001, len(t)) if kind != "noise" else rng.normal(0, 0.08, len(t))
            features = extract_features(samples.astype(np.float32), AudioConfig(fmin=25.0))
            # Exclude onset/offset windowing boundaries equally in all controls.
            frames = [f for f in features["frames"] if 40000 <= f["time_us"] < duration * 1e6 - 30000]
            measured = measure_curve(frames, midi)
            prediction = measured["kind"] if measured and measured["kind"] else "none"
            records.append(
                {
                    "kind": kind,
                    "index": index,
                    "midi": midi,
                    "predicted": prediction,
                    "depth_cents": depth,
                    "frequency_hz": frequency,
                    "measured_depth_cents": measured["depth_cents"] if measured else None,
                    "measured_frequency_hz": measured["frequency_hz"] if measured else None,
                }
            )
            print(kind, index + 1, prediction, flush=True)
    metrics = {}
    for kind in ("bend", "bend_release", "vibrato", "slide"):
        tp = sum(r["kind"] == kind and r["predicted"] == kind for r in records)
        fp = sum(r["kind"] != kind and r["predicted"] == kind for r in records)
        fn = sum(r["kind"] == kind and r["predicted"] != kind for r in records)
        errors = [
            abs(r["depth_cents"] - r["measured_depth_cents"])
            for r in records
            if r["kind"] == kind and r["predicted"] == kind
        ]
        hz = [
            abs(r["frequency_hz"] - r["measured_frequency_hz"])
            for r in records
            if r["kind"] == kind and r["predicted"] == kind and r["frequency_hz"] is not None
        ]
        metrics[kind] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "depth_mae_cents": float(np.mean(errors)) if errors else None,
            "frequency_mae_hz": float(np.mean(hz)) if hz else None,
        }
    rhythm = []
    for bpm in (60, 90, 120, 150):
        for index in range(4):
            ticks = np.r_[0, np.cumsum(rng.choice([1, 2, 3, 4, 6, 8], 11))].astype(int)
            grid = RhythmGrid(bpm=float(bpm), origin_us=350000)
            events = [
                {
                    "onset_us": round(350000 + tick / 4 * 60000000 / bpm + float(rng.uniform(-20000, 20000))),
                    "offset_us": round(350000 + (tick / 4 + 0.2) * 60000000 / bpm),
                }
                for tick in ticks
            ]
            predicted, _ = quantize_events(events, grid)
            rhythm.append(
                {
                    "bpm": bpm,
                    "index": index,
                    "notes": len(events),
                    "exact_onsets": int(sum(p["start_tick"] == t for p, t in zip(predicted, ticks))),
                    "onset_mae_ms": float(np.mean([abs(p["onset_error_ms"]) for p in predicted])),
                    "tempo_candidates": tempo_candidates([e["onset_us"] for e in events]),
                }
            )
    result = {
        "technique_algorithm": TECHNIQUE_ALGORITHM,
        "rhythm_algorithm": RHYTHM_ALGORITHM,
        "protocol": protocol,
        "status": "Development/regression PCM controls, oracle windows, no independent real technique acceptance",
        "metrics": metrics,
        "technique_cases": records,
        "rhythm_cases": rhythm,
        "confident_technique_predictions": 0,
        "confidence_acceptance": "Not calibrated; every technique hypothesis needs manual confirmation",
    }
    path = ROOT / "docs/reports/stage5-synthetic-expression.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
