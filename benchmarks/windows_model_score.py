"""Compare frozen source and installed #17 outputs to each other and the #16 labels."""

import argparse
import json
from pathlib import Path

from benchmarks.librosa_comparison import digest, read
from benchmarks.transcription_matrix import checked_labels, verified_prediction, verified_sections
from benchmarks.transcription_metrics import score
from tab_refiner.model_runtime import AUDIO_MODEL_SHA


def compare(plan, refs, media, source, installed):
    cases = read(plan)
    labels = checked_labels(cases, refs)
    captures = [read(folder / "predictions.json") for folder in (source, installed)]
    if any(row["plan_sha256"] != digest(plan) or not row.get("cancelled") for row in captures):
        raise ValueError("Plan changed or cancellation not confirmed")
    if captures[0]["cases"].keys() != captures[1]["cases"].keys():
        raise ValueError("Different case sets")
    output = {"plan_sha256": digest(plan), "references_sha256": digest(refs), "cases": {}}
    for name in captures[0]["cases"]:
        sections = verified_sections(name, cases, labels, media)
        runs = []
        rows = []
        for folder, manifest, mode in zip((source, installed), captures, ("mp4", "windows"), strict=True):
            record = manifest["cases"][name]
            if record["tuning"] != cases[name]["tuning"]:
                raise ValueError("Wrong tuning")
            pred = verified_prediction(folder, name, mode, record["predictions"][mode])
            evidence = pred["models"]["audio"]
            if evidence["status"] != "ready" or evidence["model_sha256"] != AUDIO_MODEL_SHA:
                raise ValueError("Missing audio evidence")
            runs.append(
                [
                    tuple(n[k] for k in ("onset_us", "offset_us", "midi", "string", "fret"))
                    for n in pred["notes"]
                ]
            )
            scores = [
                score(expected, pred, annotation, start, end) for expected, annotation, start, end in sections
            ]
            rows.append(
                {
                    k: sum(s[k] for s in scores)
                    for k in ("correct_pitches", "correct_pairs", "labelled_positions")
                }
            )
        if runs[0] != runs[1] or rows[0] != rows[1]:
            raise ValueError(f"Predictions disagree for {name}")
        output["cases"][name] = {"events": len(runs[0]), **rows[0]}
        if name == "seven":
            hands = [r["cases"][name].get("hand") for r in captures]
            if not hands[0] or not hands[0]["visible_frames"] or hands[0] != hands[1]:
                raise ValueError("No matching hand evidence")
            output["hand"] = hands[0]
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("references", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("installed", type=Path)
    p.add_argument("--media", type=Path, default=Path("real-test"))
    args = p.parse_args()
    print(
        json.dumps(
            compare(args.plan, args.references, args.media.resolve(), args.source, args.installed), indent=2
        )
    )
