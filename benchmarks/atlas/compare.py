"""Reassign frozen #16 voices without changing pitch or timing. Print aggregates only."""

import argparse
import json
import math
from pathlib import Path

from benchmarks.atlas.pitch import Attack, assign_positions
from benchmarks.atlas.review import rank_positions, review_hits
from benchmarks.librosa_comparison import digest, read
from benchmarks.transcription_matrix import checked_labels, verified_prediction, verified_sections
from benchmarks.transcription_metrics import score
from tab_refiner.audio_draft import TUNINGS


def reassign(notes, tuning, *, fret_count=24, capo=0, move_penalty=0.5):
    if not math.isfinite(move_penalty) or move_penalty < 0:
        raise ValueError("Invalid move penalty")
    attacks = []
    costs = {}
    for i, n in enumerate(notes):
        attacks.append(Attack(i, n["midi"], n["onset_us"], n["offset_us"]))
        original = (n["string"], n["fret"])
        options = costs[i] = {original: sum(n["cost_components"].values())}
        for alt in n["alternatives"]:
            pos = (alt["string"], alt["fret"])
            if alt["midi"] == n["midi"] and pos != original:
                options[pos] = min(options.get(pos, float("inf")), alt["cost"] + move_penalty)
    result = assign_positions(attacks, costs, tuning, fret_count, capo)
    revised = []
    moved = held = tied = 0
    for i, n in enumerate(notes):
        pos = result.by_index[i]
        if pos is None:
            held += 1
        elif pos != (n["string"], n["fret"]):
            moved += 1
            delta = costs[i][pos] - move_penalty - costs[i][n["string"], n["fret"]]
            tied += int(abs(delta) <= 1e-6)
        string, fret = pos or (None, None)
        revised.append(dict(n, string=string, fret=fret))
    return revised, {"moved": moved, "tied_moves": tied, "held": held, "optimal": result.optimal}


def compare(root, mode, plan, references, media, move_penalty):
    manifest = read(root / "predictions.json")
    if digest(plan) != manifest["plan_sha256"]:
        raise ValueError("Plan changed after inference")
    cases = read(plan)
    frozen = {}
    for name, config in manifest["cases"].items():
        if mode not in config["predictions"]:
            continue
        if name not in cases or cases[name]["tuning"] != config["tuning"]:
            raise ValueError("Unknown recording or mismatched tuning")
        data = verified_prediction(root, name, mode, config["predictions"][mode])
        before = data["notes"]
        after, counts = reassign(before, TUNINGS[config["tuning"]], move_penalty=move_penalty)
        frozen[name] = (before, after, counts, rank_positions(before))
    if not frozen:
        raise ValueError("No predictions for this mode")

    # Only the scorer has access to the control files.
    labels = checked_labels(cases, references)
    results = {}
    for name, (before, after, counts, ranking) in frozen.items():
        sections = verified_sections(name, cases, labels, media)
        totals = []
        for notes in (before, after):
            rows = [
                score(expected, {"notes": notes, "queue": []}, annotation, start, end)
                for expected, annotation, start, end in sections
            ]
            totals.append(
                [
                    sum(row[k] for row in rows)
                    for k in ("correct_pairs", "correct_pitches", "labelled_positions")
                ]
            )
        if totals[0][1:] != totals[1][1:]:
            raise RuntimeError("Pitch or label counts changed")
        results[name] = dict(
            before=totals[0][0],
            after=totals[1][0],
            positions=totals[0][2],
            pitches=totals[0][1],
            voices=len(before),
            review=review_hits(before, ranking, sections),
            **counts,
        )
    return {
        "mode": mode,
        "move_penalty": move_penalty,
        "captures_sha256": digest(root / "predictions.json"),
        "labels_sha256": digest(references),
        "cases": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, default=Path("real-test"))
    parser.add_argument("--move-penalty", type=float, default=0.5)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                args.root, args.mode, args.plan, args.references, args.media_root.resolve(), args.move_penalty
            ),
            indent=2,
        )
    )
