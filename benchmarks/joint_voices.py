"""Replay #22 on local frozen acoustics. Emit aggregate counts, never notes or media."""

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from threading import Event
from unittest.mock import patch

from tab_refiner.alignment import chord_comparison, compare_draft, draft_groups
from tab_refiner.audio import instrument_fmin
from tab_refiner.fusion import AnalysisConfig, assemble_recording, recording_phrase
from tab_refiner.model_audio import model_polyphonic
from tab_refiner.phrase_review import review_points

from .atlas.pitch import Attack, assign_positions, positions
from .transcription_metrics import align, group_notes, score


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def predict(inputs, mode, *, draft=False, video=False):
    features = inputs["features"]
    report = inputs["evidence"]
    track = inputs["track"]
    end = inputs["end_us"]
    cancel = Event()
    if not draft:
        return assemble_recording(
            track,
            24,
            end,
            cancel,
            features=features,
            evidence=report,
            recognition=mode,
            fusion=inputs["fusion"] if video else None,
        )
    state = inputs["draft"]
    selected = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    if any(selected[k] != track[k] for k in ("tuning", "capo")):
        raise ValueError("Incompatible draft")
    config = AnalysisConfig(recognition=mode, local_models=True, fmin=instrument_fmin(track["tuning"]))
    written = draft_groups(state, 0, end, config.alignment, allow_polyphonic=True)
    chord = any(a["beat_position"] == b["beat_position"] for a, b in pairwise(written))
    poly = mode == "chords" or (mode == "auto" and (chord or model_polyphonic(report, track, 24)))
    if poly or chord:
        comparison = chord_comparison(state, features, report if poly else None, config, 0, end, cancel)
    else:
        comparison = compare_draft(state, features, config, 0, end, cancel)
    return recording_phrase(state, features, comparison, config, cancel, 0, end, model_audio=report)


def counts(phrase, sections, track):
    result = Counter()
    queue = review_points(phrase)
    for expected, kind, start, end in sections:
        stats = score(expected, {"notes": phrase["notes"], "queue": queue}, kind, start, end)
        for field in (
            "predicted_attacks",
            "reference_attacks",
            "correct_pitches",
            "reference_notes",
            "correct_pairs",
            "labelled_positions",
            "correct_groups",
            "labelled_groups",
            "review_points",
            "wrong_predictions_outside_queue",
        ):
            result[field] += stats.get(field, 0)
        result["missing"] += stats["reference_notes"] - stats["correct_pitches"]
        if kind != "partial":
            result["extra"] += stats["predicted_notes"] - stats["correct_pitches"]
        actual = group_notes([n for n in phrase["notes"] if start <= n["onset_us"] < end])
        for i, j in align(expected, actual, kind != "order"):
            if i is not None and len(expected[i][1]) == 1 and kind != "partial":
                result["single"] += 1
                result["false_chord"] += int(j is not None and len(actual[j][1]) > 1)
        attacks = [
            Attack(i, n["midi"], t, n["offset_us"])
            for i, (t, n) in enumerate((t, n) for t, notes in actual for n in notes)
        ]
        costs = {
            a.index: dict.fromkeys(positions(a.midi, track["tuning"], 24, track["capo"]), 0.0)
            for a in attacks
        }
        if attacks:
            assigned = assign_positions(attacks, costs, track["tuning"], 24, track["capo"])
            result["unassignable"] += sum(v is None for v in assigned.by_index.values())
    result["joint"] = sum(bool((n.get("model_evidence") or {}).get("joint_support")) for n in phrase["notes"])
    return dict(result)


def run(inputs, sections):
    report = inputs["evidence"]
    old = {**inputs, "evidence": {**report, "attacks": [{**g, "voices": []} for g in report["attacks"]]}}
    predictions = {"classic": predict({**inputs, "evidence": None}, "auto")}
    with patch("tab_refiner.model_audio.single_attacks", return_value=set()):
        predictions["pool12"] = predict(old, "auto")
        if "fusion" in inputs:
            predictions["camera_pool12"] = predict(old, "auto", video=True)
        with patch("tab_refiner.model_audio.CHORD_POOL", 24):
            predictions["pool24"] = predict(old, "auto")
    for variant in ("no_gain_gate", "early_peaks", "late_peaks"):
        groups = []
        for g in report["attacks"]:
            rows = []
            for v in g["voices"]:
                if variant == "no_gain_gate":
                    rows.append({**v, "gain": [1, 1]})
                else:
                    index = int(variant == "late_peaks")
                    peak = v["late" if index else "early"]
                    rows.append({**v, "early": peak, "late": peak, "gain": [v["gain"][index]] * 2})
            groups.append({**g, "voices": rows})
        predictions[variant] = predict({**inputs, "evidence": {**report, "attacks": groups}}, "auto")
    if "fusion" in inputs:
        predictions["camera"] = predict(inputs, "auto", video=True)
    for mode in ("auto", "mono", "chords"):
        predictions[mode] = predict(inputs, mode)
        if "draft" in inputs:
            predictions["gp_" + mode] = predict(inputs, mode, draft=True)
    return {name: counts(p, sections, inputs["track"]) for name, p in predictions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    labels = read(args.labels)
    results = {}
    for key in args.cases:
        data = read(args.folder / f"{key}-input.json")
        results[key] = run(data, labels[key]["sections"])
    columns = sorted({field for row in results.values() for r in row.values() for field in r})
    totals = {}
    cases = {}
    for name, row in results.items():
        cases[name] = {}
        for mode, metrics in row.items():
            totals.setdefault(mode, Counter()).update(metrics)
            cases[name][mode] = [metrics.get(field, 0) for field in columns]
    output = {"columns": columns, "totals": totals, "cases": cases}
    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
