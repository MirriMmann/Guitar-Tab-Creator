"""Measure partial draft delivery and diagnose each blocked observation."""

import argparse
import base64
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from benchmarks.audio_draft_acceptance_a3 import EXPECTED_SHA256, encode_pcm, summarize_delivery, track_bpm
from benchmarks.draft_free_d0 import match
from benchmarks.phrase_dataset_r11 import (
    checked_read,
    choose_tracks,
    members,
    pcm,
    read_notes,
    verified_archives,
)
from tab_refiner.audio_draft import TUNINGS, read_draft_items, render_gp
from tab_refiner.gp import import_gp
from tab_refiner.research_partial_grid import partial_grid


def evaluate(root):
    rows = []
    with ZipFile(root / "annotation.zip") as annotations, ZipFile(root / "audio_mono-mic.zip") as audio:
        ann = members(annotations, ".jams")
        aud = members(audio, "_mic.wav")
        roster = choose_tracks(list(ann)) + choose_tracks(list(ann), offset=2)
        for identity in roster:
            bpm = track_bpm(identity)
            wav = encode_pcm(pcm(checked_read(audio, aud[identity])))
            items = read_draft_items(wav, bpm, "standard", legacy=True)
            report = partial_grid(items, TUNINGS["standard"], 24, 0, bpm, 0)
            grid = report["grid"]
            predictions = []
            error = None
            status = "grid_refused"
            if grid["exportable"]:
                try:
                    score = import_gp(base64.b64decode(render_gp(grid)["data"], validate=True))
                    predictions = [
                        {"midi": n["base_midi"], "onset_us": round(
                            n["beat_position"]["num"] / n["beat_position"]["den"] * 60_000_000 / bpm)}
                        for n in score["events"] if not n["tie"]
                    ]
                    if len(predictions) != len(grid["notes"]) or not predictions:
                        raise ValueError("preview attack count mismatch")
                    status = "exported"
                except ValueError as exc:
                    predictions = []
                    status = "other_refused"
                    error = str(exc)[:300]
            truth = read_notes(json.loads(checked_read(annotations, ann[identity])))
            row = {
                "track": identity, "status": status, "references": len(truth),
                "predictions": len(predictions), "matched": len(match(predictions, truth)),
                "observations": len(items), "retained": len(grid["notes"]),
                "excluded": len(report["excluded"]),
                "strict_issue_counts": report["strict_issue_counts"],
                "excluded_reasons": dict(Counter(e["reason"] for e in report["excluded"])),
                "adaptive_exportable": report["adaptive_exportable"],
                "subdivision": grid["subdivision"], "error": error,
            }
            if row["retained"] + row["excluded"] != row["observations"]:
                raise ValueError("evidence partition mismatch")
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    if any(provenance[name]["sha256"] != expected for name, expected in EXPECTED_SHA256.items()):
        raise ValueError("archive SHA-256 differs from frozen corpus")
    rows = evaluate(args.dataset)
    totals = summarize_delivery(rows)
    exported = [r for r in rows if r["status"] == "exported"]
    retained_fraction = sum(r["retained"] for r in exported) / max(1, sum(r["observations"] for r in exported))
    original = {r["track"]: (r["status"], r["predictions"], r["matched"], r["excluded"])
                for r in rows if r["adaptive_exportable"]}
    checks = {
        "coverage": len(rows) == 24 and totals["references"] == 1615,
        "exports": totals["exports"] >= 20,
        "precision": totals["precision"] is not None and totals["precision"] >= .65,
        "recall": totals["delivered_recall"] >= .50,
        "retention": retained_fraction >= .85,
        "preserved_adaptive": original == {
            "02_BN2-166-Ab_solo": ("exported", 61, 51, 0),
            "04_BN1-129-Eb_solo": ("exported", 45, 32, 0),
        },
    }
    issues, excluded = Counter(), Counter()
    for row in rows:
        issues.update(row["strict_issue_counts"])
        excluded.update(row["excluded_reasons"])
    report = {
        "protocol": "audio-draft-partial-a5", "archive_provenance": provenance,
        "totals": totals, "strict_issue_counts": dict(issues), "excluded_reasons": dict(excluded),
        "retained_fraction_exported": retained_fraction,
        "gate": {"checks": checks, "passed": all(checks.values())},
        "absolute_a3_gate": {
            "coverage": totals["coverage"] >= .8,
            "precision": totals["precision"] is not None and totals["precision"] >= .8,
            "recall": totals["delivered_recall"] >= .6,
        },
        "rows": rows, "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
