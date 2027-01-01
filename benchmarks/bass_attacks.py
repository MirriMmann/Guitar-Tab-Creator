"""Aggregate attack metrics on frozen local recordings. No media or notes in the report."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np

from tab_refiner.basic_pitch_onnx import frame_times
from tab_refiner.bass_attacks import bass_checks

from .atlas.pitch import distinct_peak, positions
from .joint_voices import counts, predict, read
from .transcription_metrics import align, group_notes, voices

BASS = ("bass-pick", "bass-finger", "bass-two", "bass-three")


def timing(groups, sections):
    """Match distinct onset groups by clock only, including groups with multiple voices."""
    hits = set()
    reference = predicted = 0
    for start, end, marks in sections:
        actual = [g for g in groups if start <= g[0] < end]
        reference += len(marks)
        predicted += len(actual)
        for i, j in align([(t, []) for t in marks], actual, True):
            if i is not None and j is not None:
                hits.add(marks[i])
    return hits, reference, predicted


def metrics(p, labels, spans, track, previous):
    c = counts(p, labels, track)
    groups = group_notes(p["notes"])
    hits, ref, total = timing(groups, spans)
    known = all(k != "partial" for _, k, _, _ in labels)
    octaves = 0
    for truth, kind, left, right in labels:
        observations = [item for item in groups if left <= item[0] < right]
        for i, j in align(truth, observations, kind != "order"):
            if i is None or j is None:
                continue
            for a, b in voices(truth[i][1], observations[j][1]):
                if a and b and abs(a["midi"] - b["midi"]) == 12:
                    octaves += 1
    return {
        "timed_hits": len(hits),
        "timed_reference": ref,
        "timed_predictions": total,
        "timed_precision": round(len(hits) / total, 4) if total and known else None,
        "precision_lower_bound": round(len(hits) / total, 4) if total else None,
        "timed_recall": round(len(hits) / ref, 4) if ref else None,
        "lost_previous_onsets": len(previous - hits),
        "pitches": c["correct_pitches"],
        "reference_notes": c["reference_notes"],
        "positions": c["correct_pairs"] if c["labelled_positions"] else None,
        "position_reference": c["labelled_positions"],
        "octave_errors": octaves,
        "missing": c["missing"],
        "extra": c["extra"] if known else None,
        "review": c["review_points"],
        "wrong_outside_review": c["wrong_predictions_outside_queue"] if known else None,
    }


def peak_counts(phrase, ac):
    curve = ac["onset"]
    times = frame_times(len(curve)) * 1e6
    count = Counter()
    for a, b in pairwise(phrase["notes"]):
        if a["midi"] != b["midi"] or a["onset_us"] == b["onset_us"]:
            continue
        count["repeats"] += 1
        count["two_peaks"] += int(
            distinct_peak((times, curve[:, a["midi"] - 21]), a["onset_us"], b["onset_us"])
        )
    return {key: count[key] for key in ("repeats", "two_peaks")}


def compare(name, v, labels, markers, signals):
    report = v["evidence"]
    old = {**report, "bass_checks": []}
    signals_file = signals / f"{name}.npy"
    if name in markers and hashlib.sha256(signals_file.read_bytes()).hexdigest() != markers[name]["sha256"]:
        raise ValueError("Recording changed")
    spans = [(l, r, [t for t, _ in ref]) for ref, kind, l, r in labels if kind != "order"]
    if name in markers:
        spans.extend(
            (a * 1000, b * 1000, [t * 1000 for t in times]) for a, b, times in markers[name]["sections"]
        )
    variants = {"baseline": old}
    pcm = np.load(signals_file)
    with np.load(signals / f"{name}.npz") as raw:
        act = {k: raw[k] for k in ("onset", "note")}
    for periods in (0, 7):
        checks = bass_checks(pcm, frame_times(len(act["note"])), act, v["features"], periods=periods)
        if periods and checks != report["bass_checks"]:
            raise ValueError("Stored model evidence differs from replay")
        variants["adaptive" if periods else "fixed60"] = {**report, "bass_checks": checks}
    variants["strong_only"] = {
        **report,
        "bass_checks": [c for c in checks if c["note"] >= 0.4 or c["rule"] == "tail"],
    }
    results = {}
    previous = set()
    for key, variant in variants.items():
        p = predict({**v, "evidence": variant}, "auto", video=True)
        results[key] = {**metrics(p, labels, spans, v["track"], previous), **peak_counts(p, act)}
        if key == "baseline":
            previous = timing(group_notes(p["notes"]), spans)[0]
    track = v["track"]
    results["unplayable_reference"] = sum(
        not positions(n["midi"], track["tuning"], 24, track["capo"])
        for ref, _, _, _ in labels
        for _, g in ref
        for n in g
    )
    if name == "bass-three":
        final = group_notes(p["notes"])[-1][1]
        if len(final) != 2:
            raise ValueError("Expected two voices in the final attack")
        starts = [
            min(
                e["onset_us"]
                for e in report["events"]
                if e["midi"] == n["midi"] and abs(n["onset_us"] - e["onset_us"]) <= 200000
            )
            for n in final
        ]
        results["final_pair_model_delay_us"] = abs(starts[0] - starts[1])
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("signals", type=Path)
    cli.add_argument("labels", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    markers = args.inputs / "markers.json"
    out = {"timing_sha256": hashlib.sha256(markers.read_bytes()).hexdigest(), "cases": {}}
    labels = read(args.labels)
    for name in BASS:
        inputs = read(args.inputs / f"{name}-input.json")
        out["cases"][name] = compare(name, inputs, labels[name]["sections"], read(markers), args.signals)
    controls = {}
    for name in ("third", "four", "seven", "five", "six"):
        old = read(args.signals / f"{name}-input.json")
        new = read(args.inputs / f"{name}-input.json")
        before, after = (predict(data, "auto", video=True) for data in (old, new))

        def fingerprint(phrase):
            return [
                tuple(n[k] for k in ("onset_us", "offset_us", "midi", "string", "fret"))
                for n in phrase["notes"]
            ]

        c = counts(after, labels[name]["sections"], new["track"])
        controls[name] = {
            "unchanged": fingerprint(before) == fingerprint(after),
            "positions": c["correct_pairs"],
            "labelled": c["labelled_positions"],
            "attacks": c["predicted_attacks"],
        }
    out["guitar"] = controls
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
