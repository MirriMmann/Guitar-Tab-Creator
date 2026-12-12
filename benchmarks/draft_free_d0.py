"""D0 full-track feasibility; no reference note data enters extraction."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from benchmarks.phrase_dataset_r11 import (
    TUNING,
    checked_read,
    choose_tracks,
    members,
    pcm,
    read_notes,
    verified_archives,
)
from tab_refiner.audio import AudioConfig, extract_features
from tab_refiner.research_draft_free import candidates


def match(predictions, truth, *, tolerance_us=50000, pitch_sensitive=True):
    """Maximum cardinality matching for equal rounded pitch and fixed onset tolerance."""
    pred, ref = defaultdict(list), defaultdict(list)
    for note in predictions:
        pred[note["midi"] if pitch_sensitive else 0].append(note["onset_us"])
    for index, note in enumerate(truth):
        ref[round(note["midi"]) if pitch_sensitive else 0].append((note["onset_us"], index))
    found = set()
    for pitch, times in pred.items():
        expected = sorted(ref[pitch])
        i = j = 0
        times.sort()
        while i < len(times) and j < len(expected):
            difference = times[i] - expected[j][0]
            if difference < -tolerance_us:
                i += 1
            elif difference > tolerance_us:
                j += 1
            else:
                found.add(expected[j][1])
                i += 1
                j += 1
    return found


def counts(predictions, truth, isolated):
    found = match(predictions, truth)
    return {
        "predictions": len(predictions), "references": len(truth), "matched": len(found),
        "isolated": len(isolated), "isolated_matched": len(found & isolated),
        "overlapping": len(truth) - len(isolated), "overlapping_matched": len(found - isolated),
    }


def ratio(a, b):
    return a / b if b else None


def summarize(rows, mode):
    total = {}
    for key in ("predictions", "references", "matched", "isolated", "isolated_matched",
                "overlapping", "overlapping_matched"):
        total[key] = sum(r[mode][key] for r in rows)
    return {
        **total, "precision": ratio(total["matched"], total["predictions"]),
        "recall": ratio(total["matched"], total["references"]),
        "f1": ratio(2 * total["matched"], total["predictions"] + total["references"]),
        "isolated_recall": ratio(total["isolated_matched"], total["isolated"]),
        "overlapping_recall": ratio(total["overlapping_matched"], total["overlapping"]),
    }


def evaluate(root):
    rows = []
    config = AudioConfig(profile="mono-clean", alignment="order")
    with ZipFile(root / "annotation.zip") as annotations, ZipFile(root / "audio_mono-mic.zip") as audio:
        ann_members = members(annotations, ".jams")
        aud_members = members(audio, "_mic.wav")
        roster = choose_tracks(list(ann_members)) + choose_tracks(list(ann_members), offset=2)
        for identifier in roster:
            raw = checked_read(audio, aud_members[identifier])
            samples = pcm(raw)
            features = extract_features(samples, config)
            items = candidates(features["observations"], TUNING, 24, 0)
            # Read labels only after inference and selection have finished.
            labels = checked_read(annotations, ann_members[identifier])
            truth = read_notes(json.loads(labels))
            isolated = {
                i for i, a in enumerate(truth)
                if not any(i != j and min(a["offset_us"], b["offset_us"]) >
                           max(a["onset_us"], b["onset_us"]) for j, b in enumerate(truth))
            }
            playable = [n for n in items if n["midi"] is not None]
            strong = [n for n in playable if n["review_priority"] == "ordinary"]
            rows.append({
                "track": identifier, "player": identifier[:2],
                "audio_sha256": hashlib.sha256(raw).hexdigest(),
                "annotation_sha256": hashlib.sha256(labels).hexdigest(),
                "unplayable": len(items) - len(playable),
                "all_playable": counts(playable, truth, isolated),
                "strong_only": counts(strong, truth, isolated),
                "diagnostics": {
                    "pitch_onset_100ms": len(match(playable, truth, tolerance_us=100000)),
                    "onset_only_50ms": len(match(playable, truth, pitch_sensitive=False)),
                },
            })
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    rows = evaluate(args.dataset)
    modes = ("all_playable", "strong_only")
    totals = {mode: summarize(rows, mode) for mode in modes}
    primary = totals["all_playable"]
    players = sorted({r["player"] for r in rows})
    checks = {
        "coverage": primary["references"] >= 100 and len(players) >= 4,
        "precision": primary["precision"] is not None and primary["precision"] >= 0.80,
        "isolated_recall": primary["isolated_recall"] is not None and primary["isolated_recall"] >= 0.70,
    }
    report = {
        "protocol": "draft-free-d0", "scope": "reused full GuitarSet development tracks",
        "archive_provenance": provenance, "tracks": len(rows), "players": players,
        "unplayable": sum(r["unplayable"] for r in rows), "totals": totals,
        "by_player": {p: {mode: summarize([r for r in rows if r["player"] == p], mode)
                          for mode in modes} for p in players},
        "diagnostics": {key: sum(r["diagnostics"][key] for r in rows)
                        for key in ("pitch_onset_100ms", "onset_only_50ms")},
        "rows": rows, "gate": {"passed": all(checks.values()), "checks": checks},
        "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
