"""Reproducible evaluation of the audio+draft baseline; no private media in this generator."""

import json
import platform
import time
from threading import Event

import numpy as np
from scipy.optimize import linear_sum_assignment

from tab_refiner.alignment import ALIGNMENT_VERSION, compare_draft
from tab_refiner.audio import ALGORITHM, AudioConfig, extract_features, midi_frequency
from tab_refiner.gp import ROOT


def synthesize(rng, condition, count):
    pitches = rng.integers(52, 83, count).tolist()
    notes, cursor = [], 0.3
    for midi in pitches:
        duration = float(rng.uniform(0.25, 0.6))
        notes.append(
            {"midi": midi, "onset_us": round(cursor * 1e6), "offset_us": round((cursor + duration) * 1e6)}
        )
        cursor += duration + float(rng.uniform(0.055, 0.13))
    samples = np.zeros(round((cursor + 0.2) * 44100), dtype=np.float32)
    for note in notes:
        duration = (note["offset_us"] - note["onset_us"]) / 1e6
        t = np.arange(round(duration * 44100)) / 44100
        frequency = float(midi_frequency(note["midi"]))
        envelope = (
            np.minimum(t / 0.006, 1)
            * np.minimum((duration - t) / 0.025, 1)
            * np.exp(-t * rng.uniform(0.3, 2))
        )
        weights = [1, *rng.uniform(0.1, 0.8, 5)]
        tone = (
            sum(
                weight * np.sin(2 * np.pi * h * frequency * t + rng.uniform(-0.1, 0.1)) / h**0.8
                for h, weight in enumerate(weights, 1)
            )
            * envelope
            * 0.25
        )
        if condition == "distorted":
            tone = np.tanh(tone * 7) * 0.5
        start = round(note["onset_us"] / 1e6 * 44100)
        samples[start : start + len(tone)] += tone.astype(np.float32)
    if condition == "mix":
        t = np.arange(len(samples)) / 44100
        for midi in (45, 52, 57):
            samples += (0.12 * np.sin(2 * np.pi * float(midi_frequency(midi)) * t)).astype(np.float32)
        for start in range(0, len(samples), 11025):
            count = min(3500, len(samples) - start)
            samples[start : start + count] += (
                rng.normal(size=count) * np.exp(-np.arange(count) / 350) * 0.14
            ).astype(np.float32)
    samples += rng.normal(0, 0.0002, len(samples)).astype(np.float32)
    return samples, notes


def synthetic_state(notes, rng):
    tuning = [64, 59, 55, 50, 45, 40]
    events, ids, errors = [], {}, {}
    for i, note in enumerate(notes):
        wrong = i % 2 == 0
        midi = note["midi"] + int(rng.choice([-2, -1, 1, 2, 12])) if wrong else note["midi"]
        if midi > 88:
            midi = note["midi"] - 12
        string = next(s for s, open_midi in enumerate(tuning, 1) if 0 <= midi - open_midi <= 24)
        address = f"0/0/0/0/{i}/0"
        ids[address] = f"event-{i}"
        errors[ids[address]] = {"target": note["midi"], "wrong": wrong}
        events.append(
            {
                "address": address,
                "track": 0,
                "bar": 0,
                "voice": 0,
                "beat_index": i,
                "beat_position": {"num": i, "den": 1},
                "duration_beats": {"num": 1, "den": 1},
                "base_midi": midi,
                "string": string,
                "fret": midi - tuning[string - 1],
                "bend_points": [],
                "slide_out": 0,
                "vibrato": 0,
                "tie_origin": None,
                "tie_destination": None,
                "slide_target": None,
            }
        )
    return {
        "score": {
            "events": events,
            "tracks": [{"index": 0, "tuning": tuning, "capo": 0}],
            "tempo": [{"beat": 0, "bpm": 120}],
            "diagnostics": [],
        },
        "event_ids": ids,
        "selected_track": 0,
        "fret_count": 24,
        "timing": {},
        "locks": {},
        "anchors": [],
    }, errors


def matched_count(predicted, truth, pitch=False, offset=False):
    if not predicted or not truth:
        return 0
    costs = np.full((len(predicted), len(truth)), 1e6)
    for i, p in enumerate(predicted):
        for j, t in enumerate(truth):
            delta = abs(p["onset_us"] - t["onset_us"])
            if (
                delta <= 50000
                and (not pitch or abs(p["midi"] - t["midi"]) <= 0.5)
                and (
                    not offset
                    or abs(p["offset_us"] - t["offset_us"])
                    <= max(50000, (t["offset_us"] - t["onset_us"]) * 0.2)
                )
            ):
                costs[i, j] = delta
    rows, cols = linear_sum_assignment(costs)
    return sum(costs[i, j] < 1e6 for i, j in zip(rows, cols))


def wilson(correct, count):
    if not count:
        return None
    p, z = correct / count, 1.959963984540054
    center = (p + z * z / (2 * count)) / (1 + z * z / count)
    width = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / (1 + z * z / count)
    return [round(float(center - width), 4), round(float(center + width), 4)]


def main():
    protocol = json.loads((ROOT / "benchmarks/protocol-stage2.json").read_text(encoding="utf8"))
    rng = np.random.default_rng(protocol["seed"])
    report = {
        "algorithm": ALGORITHM,
        "alignment_algorithm": ALIGNMENT_VERSION,
        "evaluation_status": "Fixed synthetic development/regression suite; initial run retained separately. Not a fresh held-out acceptance result.",
        "protocol": protocol,
        "environment": {
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "conditions": {},
    }
    for condition, clips in protocol["conditions"].items():
        totals = {
            k: 0
            for k in (
                "true_notes",
                "predicted_notes",
                "onset_tp",
                "pitch_onset_tp",
                "pitch_onset_offset_tp",
                "voiced_frames",
                "answered_frames",
                "accurate_frames",
                "octave_errors",
                "wrong_draft_events",
                "proposals",
                "correct_proposals",
                "strong_proposals",
                "correct_strong",
            )
        }
        seconds, elapsed = 0, 0
        for index in range(clips):
            samples, truth = synthesize(rng, condition, protocol["notes_per_clip"])
            state, errors = synthetic_state(truth, rng)
            config = AudioConfig(profile="mix" if condition == "mix" else "mono-clean")
            started = time.perf_counter()
            features = extract_features(
                samples, config, expected_midis=[event["base_midi"] for event in state["score"]["events"]]
            )
            result = compare_draft(state, features, config, 0, round(len(samples) / 44100 * 1e6), Event())
            elapsed += time.perf_counter() - started
            seconds += len(samples) / 44100
            predicted = features["observations"]
            totals["true_notes"] += len(truth)
            totals["predicted_notes"] += len(predicted)
            for key, with_pitch, with_offset in (
                ("onset_tp", False, False),
                ("pitch_onset_tp", True, False),
                ("pitch_onset_offset_tp", True, True),
            ):
                totals[key] += matched_count(predicted, truth, with_pitch, with_offset)
            for frame in features["frames"]:
                true = next(
                    (t for t in truth if t["onset_us"] + 40000 <= frame["time_us"] < t["offset_us"] - 40000),
                    None,
                )
                if true is None:
                    continue
                totals["voiced_frames"] += 1
                if frame["midi"] is not None:
                    delta = abs(frame["midi"] - true["midi"])
                    totals["answered_frames"] += 1
                    totals["accurate_frames"] += delta <= 0.5
                    totals["octave_errors"] += abs(delta - 12) <= 0.5
            totals["wrong_draft_events"] += sum(e["wrong"] for e in errors.values())
            for p in result["proposals"]:
                if p["kind"] != "pitch" or not p["actionable"]:
                    continue
                correct = p["target_midi"] == errors[p["event_id"]]["target"]
                totals["proposals"] += 1
                totals["correct_proposals"] += correct
                if p["pitch_status"] == "strong_audio":
                    totals["strong_proposals"] += 1
                    totals["correct_strong"] += correct
            print(condition, index + 1, flush=True)

        def divide(a, b):
            return round(float(a / b), 4) if b else None

        metrics = {
            "f0_accuracy_50c": divide(totals["accurate_frames"], totals["voiced_frames"]),
            "f0_coverage": divide(totals["answered_frames"], totals["voiced_frames"]),
            "octave_error_rate": divide(totals["octave_errors"], totals["voiced_frames"]),
            "proposal_precision": divide(totals["correct_proposals"], totals["proposals"]),
            "correct_error_coverage": divide(totals["correct_proposals"], totals["wrong_draft_events"]),
            "strong_precision": divide(totals["correct_strong"], totals["strong_proposals"]),
            "strong_precision_wilson95": wilson(totals["correct_strong"], totals["strong_proposals"]),
            "strong_error_coverage": divide(totals["correct_strong"], totals["wrong_draft_events"]),
        }
        for name, key in (
            ("onset", "onset_tp"),
            ("pitch_onset", "pitch_onset_tp"),
            ("pitch_onset_offset", "pitch_onset_offset_tp"),
        ):
            metrics[name] = {
                "precision": divide(totals[key], totals["predicted_notes"]),
                "recall": divide(totals[key], totals["true_notes"]),
                "f1": divide(2 * totals[key], totals["predicted_notes"] + totals["true_notes"]),
            }
        report["conditions"][condition] = {
            "clips": clips,
            "audio_seconds": round(seconds, 2),
            "cpu_elapsed_seconds": round(elapsed, 2),
            "counts": {k: int(v) for k, v in totals.items()},
            "metrics": metrics,
            "strong_criterion_evaluable": totals["strong_proposals"] >= protocol["minimum_strong_proposals"]
            and (metrics["strong_error_coverage"] or 0) >= protocol["minimum_strong_error_coverage"],
        }
    folder = ROOT / "artifacts/stage2"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "synthetic-benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(folder / "synthetic-benchmark.json")


if __name__ == "__main__":
    main()
