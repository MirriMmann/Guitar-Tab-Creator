"""Replay the automatic crossing rule on pre-9.7 predictions. Score after all decisions freeze."""

import argparse
import json
from pathlib import Path

from benchmarks.transcription_matrix import (
    checked_labels,
    digest,
    verified_prediction,
    verified_sections,
    write,
)
from benchmarks.transcription_metrics import score
from tab_refiner.phrase_review import review_points
from tab_refiner.repeated_position import resolve_repetitions


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def prepare(data):
    original = data["notes"]
    if any(n.get("position_context") for n in original):
        raise ValueError("Expected a baseline without crossing corrections")
    changed = original
    if data.get("recognition", "monophonic") == "monophonic":
        changed = resolve_repetitions(original)
    queue = data["queue"] if "queue" in data else review_points(data)
    return original, changed, queue


def summarize(before, after, queue, sections):
    def metrics(notes):
        results = [
            score(expected, {"notes": notes, "queue": queue}, kind, a, b) for expected, kind, a, b in sections
        ]
        return {
            k: sum(r[k] for r in results)
            for k in ("correct_pairs", "labelled_positions", "wrong_predictions_outside_queue")
        }

    return {
        "changes": sum(a["string"] != b["string"] for a, b in zip(before, after, strict=True)),
        "checks": len(queue),
        "before": metrics(before),
        "after": metrics(after),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("dense", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--media", type=Path, default=Path("real-test"))
    parser.add_argument("--trial", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument(
        "--runtime",
        type=Path,
        help="Optional full recording_phrase outputs from the same cached observations",
    )
    args = parser.parse_args()
    plan = read(args.plan)
    frozen = {}
    for path in sorted(args.dense.glob("*.json")):
        if path.stem not in plan:
            continue
        data = read(path)
        key = ("dense", path.stem)
        frozen[key] = prepare(data)
        if args.runtime:
            fresh = read(args.runtime / path.name)

            def signature(notes):
                return [
                    tuple(n[k] for k in ("observation_id", "onset_us", "offset_us", "midi", "string", "fret"))
                    for n in notes
                ]

            if (
                signature(fresh["notes"]) != signature(frozen[key][1])
                or review_points(fresh) != frozen[key][2]
            ):
                raise ValueError(f"Runtime mismatch for {path.stem}")
    if not frozen:
        raise ValueError("Missing dense results")
    for root, mode in ((args.trial, "video"), (args.trial, "draft"), (args.replay, "replay_video")):
        if not root:
            continue
        manifest = read(root / "predictions.json")
        if manifest["plan_sha256"] != digest(args.plan):
            raise ValueError("Prediction plan mismatch")
        for name, case in manifest["cases"].items():
            if sha := case["predictions"].get(mode):
                frozen[mode, name] = prepare(verified_prediction(root, name, mode, sha))
    labels = checked_labels(plan, args.references)
    report = {}
    for (mode, name), values in frozen.items():
        sections = list(verified_sections(name, plan, labels, args.media.resolve()))
        report[f"{mode}-{name}"] = summarize(*values, sections)
    write(args.output, report)


if __name__ == "__main__":
    main()
