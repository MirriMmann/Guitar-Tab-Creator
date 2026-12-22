"""A6a: frozen A5 musical regression and evidence retention on public GuitarSet."""

import argparse
import base64
import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks.audio_draft_acceptance_a3 import EXPECTED_SHA256, encode_pcm, track_bpm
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
from tab_refiner.research_partial_ledger import decode_ledger, encode_ledger

# Observed per-track counts, A5 run 49008944444, evaluate job 150743238796.
# (references, predictions, matches, observations, retained, excluded, subdivision)
BASELINE = {
    "00_BN1-129-Eb_solo": (71, 56, 29, 63, 56, 7, 32),
    "00_BN1-147-Gb_solo": (89, 76, 72, 78, 76, 2, 32),
    "01_BN1-129-Eb_solo": (61, 63, 47, 64, 63, 1, 32),
    "01_BN1-147-Gb_solo": (68, 74, 46, 78, 74, 4, 32),
    "02_BN1-129-Eb_solo": (57, 64, 47, 67, 64, 3, 32),
    "02_BN1-147-Gb_solo": (44, 36, 30, 38, 36, 2, 32),
    "03_BN1-129-Eb_solo": (58, 61, 49, 62, 61, 1, 32),
    "03_BN1-147-Gb_solo": (64, 60, 51, 63, 60, 3, 32),
    "04_BN1-129-Eb_solo": (42, 45, 32, 45, 45, 0, 32),
    "04_BN1-147-Gb_solo": (62, 57, 34, 61, 57, 4, 32),
    "05_BN1-129-Eb_solo": (44, 52, 33, 56, 52, 4, 32),
    "05_BN1-147-Gb_solo": (27, 36, 21, 37, 36, 1, 32),
    "00_BN2-131-B_solo": (97, 100, 72, 103, 100, 3, 32),
    "00_BN2-166-Ab_solo": (87, 81, 63, 83, 81, 2, 32),
    "01_BN2-131-B_solo": (105, 101, 61, 115, 101, 14, 32),
    "01_BN2-166-Ab_solo": (115, 104, 84, 116, 104, 12, 32),
    "02_BN2-131-B_solo": (66, 69, 49, 73, 69, 4, 32),
    "02_BN2-166-Ab_solo": (59, 61, 51, 61, 61, 0, 16),
    "03_BN2-131-B_solo": (72, 79, 61, 81, 79, 2, 32),
    "03_BN2-166-Ab_solo": (76, 83, 64, 85, 83, 2, 32),
    "04_BN2-131-B_solo": (67, 74, 51, 83, 74, 9, 32),
    "04_BN2-166-Ab_solo": (48, 53, 35, 57, 53, 4, 32),
    "05_BN2-131-B_solo": (69, 79, 48, 80, 79, 1, 32),
    "05_BN2-166-Ab_solo": (67, 70, 47, 75, 70, 5, 32),
}


def evaluate(root):
    rows = []
    with ZipFile(root / "annotation.zip") as annotations, ZipFile(root / "audio_mono-mic.zip") as audio:
        ann = members(annotations, ".jams")
        aud = members(audio, "_mic.wav")
        roster = choose_tracks(list(ann)) + choose_tracks(list(ann), offset=2)
        if len(roster) != 24 or set(roster) != set(BASELINE):
            raise ValueError("fixed A5 roster differs")
        for identity in roster:
            bpm = track_bpm(identity)
            wav = encode_pcm(pcm(checked_read(audio, aud[identity])))
            items = read_draft_items(wav, bpm, "standard", legacy=True)
            report = partial_grid(items, TUNINGS["standard"], 24, 0, bpm, 0)
            grid = report["grid"]
            gp = base64.b64decode(render_gp(grid)["data"], validate=True)
            data = encode_ledger(report, wav, gp)
            ledger = decode_ledger(data, wav, gp)
            if ledger["report"] != report or encode_ledger(ledger["report"], wav, gp) != data:
                raise ValueError("ledger roundtrip or determinism differs")
            score = import_gp(gp)
            predictions = [
                {"midi": n["base_midi"], "onset_us": round(
                    n["beat_position"]["num"] / n["beat_position"]["den"] * 60_000_000 / bpm)}
                for n in score["events"] if not n["tie"]
            ]
            # Reference labels are read only after all generation and ledger verification.
            truth = read_notes(json.loads(checked_read(annotations, ann[identity])))
            counts = (len(truth), len(predictions), len(match(predictions, truth)), len(items),
                      len(grid["notes"]), len(report["excluded"]), grid["subdivision"])
            if counts != BASELINE[identity]:
                raise ValueError(f"A5 regression for {identity}: {counts} != {BASELINE[identity]}")
            retained = {n["source_id"] for n in ledger["report"]["grid"]["notes"]}
            excluded = {e["observation"]["source_id"] for e in ledger["report"]["excluded"]}
            expected = {n["source_id"] for n in items}
            if retained & excluded or retained | excluded != expected or len(expected) != len(items):
                raise ValueError("ledger lost or duplicated observations")
            row = {"track": identity, "counts": counts, "ledger_bytes": len(data)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    if any(provenance[name]["sha256"] != digest for name, digest in EXPECTED_SHA256.items()):
        raise ValueError("archive SHA-256 differs from frozen corpus")
    rows = evaluate(args.dataset)
    report = {
        "protocol": "partial-draft-ledger-a6.v1", "baseline_run": 49008944444,
        "archive_provenance": provenance, "rows": rows, "exports": len(rows),
        "observations": sum(r["counts"][3] for r in rows),
        "retained": sum(r["counts"][4] for r in rows),
        "excluded": sum(r["counts"][5] for r in rows),
        "max_ledger_bytes": max(r["ledger_bytes"] for r in rows),
        "total_ledger_bytes": sum(r["ledger_bytes"] for r in rows),
        "per_track_a5_counts_preserved": True, "roundtrip_and_partition_verified": True,
        "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
