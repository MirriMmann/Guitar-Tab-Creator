"""Compare strict sixteenth and collision-only finer grid GP delivery."""

import argparse
import json
from functools import partial
from pathlib import Path

from benchmarks.audio_draft_acceptance_a3 import EXPECTED_SHA256, evaluate, summarize_delivery
from benchmarks.phrase_dataset_r11 import verified_archives
from tab_refiner.audio_draft import audio_draft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    if any(provenance[name]["sha256"] != expected for name, expected in EXPECTED_SHA256.items()):
        raise ValueError("archive SHA-256 differs from frozen corpus")
    baseline = evaluate(args.dataset)
    adaptive = evaluate(args.dataset, preview=partial(audio_draft, adaptive_grid=True))
    if [r["track"] for r in baseline] != [r["track"] for r in adaptive]:
        raise ValueError("comparison roster differs")
    before, after = summarize_delivery(baseline), summarize_delivery(adaptive)
    pairs = list(zip(baseline, adaptive, strict=True))
    preserved = all(
        a["status"] != "exported" or (
            b["status"] == "exported" and all(a[k] == b[k] for k in
                                            ("predictions", "matched", "duration_shortened_count", "subdivision"))
        ) for a, b in pairs
    )
    checks = {
        "coverage": len(pairs) == 24 and before["references"] >= 100,
        "more_exports": after["exports"] >= before["exports"] + 3,
        "preserved_baseline": preserved,
        "recall_gain": after["delivered_recall"] >= before["delivered_recall"] + .05,
        "precision": after["precision"] is not None and after["precision"] >= .65,
    }
    report = {
        "protocol": "audio-draft-grid-a4", "archive_provenance": provenance,
        "scope": "reused full GuitarSet development recordings; supplied filename BPM",
        "baseline": before, "adaptive": after,
        "rescued": [b["track"] for a, b in pairs if a["status"] != "exported" and b["status"] == "exported"],
        "gate": {"checks": checks, "passed": all(checks.values())},
        "absolute_a3_gate": {
            "coverage": after["coverage"] >= .8,
            "precision": after["precision"] is not None and after["precision"] >= .8,
            "recall": after["delivered_recall"] >= .6,
        },
        "rows": [{"baseline": a, "adaptive": b} for a, b in pairs], "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
