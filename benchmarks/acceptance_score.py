"""Paired, aggregate-only transcription regression. Never pass reference notes to inference."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from benchmarks.librosa_comparison import digest, read
from benchmarks.transcription_matrix import checked_labels, verified_prediction, verified_sections
from benchmarks.transcription_metrics import TOLERANCE, align, group_notes, same_position, voices

BUDGETS = (1, 3, 5, 8)
FIELDS = (
    "known",
    "correct",
    "wrong_position",
    "wrong_pitch",
    "pitch_matched",
    "missing",
    "extra",
    "hidden",
    "missing_voice",
    "extra_voice",
    "missed_attack",
    "extra_attack",
    "reviews",
)


def measure(prediction, sections):
    counts = Counter(dict.fromkeys(FIELDS, 0))
    outcomes = {}
    resolved = Counter({str(b): 0 for b in BUDGETS})
    points = [p for p in prediction["queue"] if any(lo <= p["onset_us"] < hi for _, _, lo, hi in sections)]
    counts["reviews"] = len(points)
    ranks = {p["observation_id"]: (i, p) for i, p in enumerate(points, 1)}
    recovery = [
        (i, p)
        for i, p in enumerate(points, 1)
        if p.get("selected") is None and "missing" in p.get("reasons", [])
    ]
    for section, (expected, annotation, start, end) in enumerate(sections):
        timed = annotation != "order"
        partial = annotation == "partial"
        actual = group_notes([n for n in prediction["notes"] if start <= n["onset_us"] < end])
        for i, j in align(expected, actual, timed):
            truth = expected[i][1] if i is not None else []
            notes = actual[j][1] if j is not None else []
            if partial and not truth:
                continue
            counts["extra_attack"] += int(not truth)
            counts["missed_attack"] += int(not notes)
            # A chord may have repeated pitches. Follow each reference voice once.
            keys = {id(t): (section, i, v) for v, t in enumerate(truth)}
            for t, n in voices(truth, notes):
                offer = None
                if t is None:
                    if partial:
                        continue
                    counts["extra"] += 1
                    counts["extra_voice"] += int(bool(truth))
                else:
                    labelled = t.get("string") is not None and t.get("fret") is not None
                    counts["known"] += int(labelled)
                    if n is None:
                        state = "missing"
                        counts["missing_voice"] += int(bool(notes))
                        if labelled and (timed or notes):
                            onset = expected[i][0] if timed else actual[j][0]
                            matches = [
                                (k, p)
                                for k, p in recovery
                                if abs(p["onset_us"] - onset) <= TOLERANCE
                                and any(same_position(t, a) for a in p["alternatives"])
                            ]
                            if matches:
                                hit = min(matches, key=lambda item: abs(item[1]["onset_us"] - onset))
                                recovery.remove(hit)
                                offer = hit[0]
                    elif n["midi"] != t["midi"]:
                        state = "wrong_pitch"
                    else:
                        counts["pitch_matched"] += 1
                        state = (
                            ("correct" if same_position(t, n) else "wrong_position")
                            if labelled
                            else "unlabelled"
                        )
                    counts[state] += 1
                    outcomes[keys[id(t)]] = state
                    if state in ("correct", "unlabelled"):
                        continue
                if n:
                    ranked = ranks.get(n["observation_id"])
                    if not ranked:
                        counts["hidden"] += 1
                    elif t and any(same_position(t, a) for a in ranked[1]["alternatives"]):
                        offer = ranked[0]
                if offer:
                    for budget in BUDGETS:
                        resolved[str(budget)] += int(offer <= budget)
    counts["reference"] = len(outcomes)
    counts["errors"] = sum(counts[k] for k in ("wrong_position", "wrong_pitch", "missing", "extra"))
    return dict(counts), resolved, outcomes


def compare(before, after, sections):
    a, qa, x = measure(before, sections)
    b, qb, y = measure(after, sections)
    if x.keys() != y.keys():
        raise ValueError("Reference population changed")
    common = [k for k in x if x[k] in ("correct", "wrong_position") and y[k] in ("correct", "wrong_position")]
    return {
        "before": a,
        "after": b,
        "offers_before": qa,
        "offers_after": qb,
        "common_pitch": len(common),
        "wrong_before_common": sum(x[k] == "wrong_position" for k in common),
        "wrong_after_common": sum(y[k] == "wrong_position" for k in common),
        "lost_correct": sum(v == "correct" and y[k] != "correct" for k, v in x.items()),
        "gained_correct": sum(v != "correct" and y[k] == "correct" for k, v in x.items()),
    }


def load_frozen(directory, plan_hash, pinned=None):
    path = directory / "predictions.json"
    if pinned and digest(path) != pinned:
        raise ValueError("Baseline manifest changed")
    result = read(path)
    if result["plan_sha256"] != plan_hash:
        raise ValueError("Different input plans")
    return result


def get_prediction(root, manifest, name, mode):
    row = manifest["cases"][name]
    return verified_prediction(root, name, mode, row["predictions"][mode])


def totals(rows):
    result = {}
    for label in ("before", "after", "offers_before", "offers_after"):
        values = Counter()
        for row in rows:
            values.update(row[label])
        result[label] = dict(values)
    for field in (
        "common_pitch",
        "wrong_before_common",
        "wrong_after_common",
        "lost_correct",
        "gained_correct",
    ):
        result[field] = sum(row[field] for row in rows)
    prior = result["wrong_before_common"]
    result["position_error_reduction"] = round(1 - result["wrong_after_common"] / prior, 5) if prior else None
    return result


def aggregate(cases):
    # A recording is one observation regardless of the number of cached or replayed passes.
    output = {}
    for name in (
        "baseline_to_auto",
        "baseline_to_audio",
        "audio_to_auto",
        "replay_video",
        "replay_no_video",
        "draft_replay",
    ):
        chosen = {n: row for n, row in cases.items() if name in row}
        groups = {}
        for row in chosen.values():
            annotations = row["annotations"]
            bucket = "partial" if "partial" in annotations else "order" if "order" in annotations else "timed"
            groups.setdefault(bucket, []).append(row[name])
        if chosen:
            output[name] = {key: totals(rows) for key, rows in groups.items()}
            complete = [row[name] for row in chosen.values() if "partial" not in row["annotations"]]
            if complete:
                output[name]["nonpartial"] = totals(complete)
    return output


def parity(directory, plan_hash, predictions):
    other = load_frozen(directory, plan_hash)
    if set(other["cases"]) != set(predictions):
        raise ValueError("Incomplete comparison")
    outcomes = {}
    for name, (current, _) in predictions.items():
        path = directory / name / "capture.json"
        if digest(path) != other["cases"][name]:
            raise ValueError("Secondary prediction changed")
        data = read(path)
        if data["source_sha256"] != current["source_sha256"] or data["audio_model"] != current["audio_model"]:
            raise ValueError("Different source or audio model")

        def signature(row):
            return [(n["onset_us"], n["offset_us"], n["midi"], n["string"], n["fret"]) for n in row["notes"]]

        outcomes[name] = {
            mode: signature(data[mode]) == signature(current[mode]) for mode in ("audio", "auto")
        }
    return {"sha256": digest(directory / "predictions.json"), "identical": outcomes}


def evaluate(old, work, media, published, parity_dir=None):
    plan = old / "plan.json"
    plan_hash = digest(plan)
    references = old / "references.json"
    pins = read(published)
    for key in ("base", "replay", "trial"):
        if pins[key]["labels_sha256"] != digest(references) or pins[key]["plan_sha256"] != plan_hash:
            raise ValueError("Protocol changed")
    base = load_frozen(old / "base", plan_hash, pins["base"]["captures_sha256"])
    previous = load_frozen(old / "replay", plan_hash, pins["replay"]["captures_sha256"])
    trial = load_frozen(old / "trial", plan_hash, pins["trial"]["captures_sha256"])
    fresh = load_frozen(work / "current", plan_hash)
    replay = load_frozen(work / "replayed", plan_hash)
    cases = read(plan)
    predictions = {}
    for name, sha in fresh["cases"].items():
        if not re.fullmatch("[a-zA-Z0-9_-]+", name):
            raise ValueError("Invalid recording ID")
        path = work / "current" / name / "capture.json"
        if digest(path) != sha:
            raise ValueError("Prediction changed")
        data = read(path)
        if data["source_sha256"] != cases[name]["video"]["sha256"]:
            raise ValueError("Source mismatch")
        initial = get_prediction(old / "base", base, name, "mp4")
        if not data["audio_model"] or data["audio_model"] != initial["models"]["audio"]["model_sha256"]:
            raise ValueError("Incomparable audio models")
        predictions[name] = (data, initial)
    if not predictions:
        raise ValueError("Empty capture")
    labels = checked_labels(cases, references)
    report = {
        "baseline": "ad8fe5c9f96d0a691a8740ba2e759616b1be08f6",
        "evaluation": "development",
        "plan_sha256": plan_hash,
        "references_sha256": digest(references),
        "installed": {k: fresh[k] for k in ("release", "phrase", "fusion")},
        "capture_sha256": digest(work / "current" / "predictions.json"),
        "replay_sha256": digest(work / "replayed" / "predictions.json"),
        "manual_edits_per_100": None,
        "cases": {},
    }
    for name, (capture, initial) in predictions.items():
        sections = verified_sections(name, cases, labels, media.resolve())
        row = report["cases"][name] = {
            k: capture[k] for k in ("seconds", "audio_seconds", "process_high_water", "vision", "audio_model")
        }
        row.update(
            annotations=sorted({s[1] for s in sections}),
            baseline_to_auto=compare(initial, capture["auto"], sections),
            baseline_to_audio=compare(initial, capture["audio"], sections),
            audio_to_auto=compare(capture["audio"], capture["auto"], sections),
        )
        if name in trial["cases"] and "draft" in trial["cases"][name]["predictions"]:
            proof = read(work / "draft-manifest.json")
            if proof["draft_sha256"] != cases[name]["draft"]["sha256"] or proof[
                "prediction_sha256"
            ] != digest(work / "draft.json"):
                raise ValueError("Wrong draft or prediction changed")
            row["draft_replay"] = compare(
                get_prediction(old / "trial", trial, name, "draft"), read(work / "draft.json"), sections
            )
            row["draft_hashes"] = proof
        if name in replay["cases"]:
            for mode in ("replay_no_video", "replay_video"):
                row[mode] = compare(
                    get_prediction(old / "replay", previous, name, mode),
                    get_prediction(work / "replayed", replay, name, mode),
                    sections,
                )
    report["totals"] = aggregate(report["cases"])
    if parity_dir:
        report["parity"] = parity(parity_dir, plan_hash, predictions)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--media", type=Path, default=Path("real-test"))
    parser.add_argument("--pins", type=Path, default=Path("docs/reports/issue-16-matrix.json"))
    parser.add_argument("--parity", type=Path)
    args = parser.parse_args()
    result = evaluate(args.baseline, args.work, args.media, args.pins, args.parity)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
