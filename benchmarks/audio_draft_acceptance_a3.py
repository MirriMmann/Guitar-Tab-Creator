"""Real-recording draft delivery diagnostic; no project writes or media publication."""

import argparse
import base64
import hashlib
import io
import json
import re
import wave
from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from benchmarks.draft_free_d0 import match
from benchmarks.phrase_dataset_r11 import (
    checked_read,
    choose_tracks,
    members,
    pcm,
    read_notes,
    verified_archives,
)
from tab_refiner.audio_draft import audio_draft
from tab_refiner.gp import import_gp

EXPECTED_SHA256 = {
    "annotation.zip": "8daa02e6417ccca1685feb44b135e95928ad7037e5032ecb326b5791856fda99",
    "audio_mono-mic.zip": "237cdc58353d25c3c9683f4565a0f1cf2db30a9051abca545a919f8f1296dc28",
}


def track_bpm(identity):
    result = re.fullmatch(r"\d{2}_[A-Za-z0-9]+-(\d{2,3})-[A-Za-z0-9#b]+_solo", identity)
    if not result or not 40 <= int(result[1]) <= 240:
        raise ValueError("unsupported recording tempo identity")
    return int(result[1])


def encode_pcm(samples):
    samples = np.asarray(samples)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("expected finite mono PCM")
    data = np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(44100)
        stream.writeframes(data.tobytes())
    return buffer.getvalue()


def ratio(n, d):
    return n / d if d else None


def summarize_delivery(rows):
    exported = [r for r in rows if r["status"] == "exported"]
    references = sum(r["references"] for r in rows)
    predicted = sum(r["predictions"] for r in exported)
    matched = sum(r["matched"] for r in exported)
    return {
        "tracks": len(rows), "exports": len(exported), "coverage": ratio(len(exported), len(rows)),
        "status_counts": dict(sorted(Counter(r["status"] for r in rows).items())),
        "references": references, "predictions": predicted, "matched": matched,
        "precision": ratio(matched, predicted),
        "conditional_recall": ratio(matched, sum(r["references"] for r in exported)),
        "delivered_recall": ratio(matched, references),
        "delivered_f1": ratio(2 * matched, references + predicted),
    }


def evaluate(root, *, preview=audio_draft):
    rows = []
    with ZipFile(root / "annotation.zip") as annotations, ZipFile(root / "audio_mono-mic.zip") as audio:
        ann = members(annotations, ".jams")
        aud = members(audio, "_mic.wav")
        roster = choose_tracks(list(ann)) + choose_tracks(list(ann), offset=2)
        for identity in roster:
            bpm = track_bpm(identity)
            raw = checked_read(audio, aud[identity])
            wav = encode_pcm(pcm(raw))
            start = perf_counter()
            predictions = []
            shortened = None
            subdivision = None
            error = None
            try:
                report = preview(wav, bpm, "standard")
                score = import_gp(base64.b64decode(report["gp_base64"], validate=True))
                if not report["gp_roundtrip_verified"] or not report["provisional"]:
                    raise ValueError("preview verification missing")
                predictions = [
                    {"midi": n["base_midi"], "onset_us": report.get("origin_us", 0) + round(
                        n["beat_position"]["num"] / n["beat_position"]["den"] * 60_000_000 / bpm)}
                    for n in score["events"] if not n["tie"]
                ]
                if len(predictions) != report["note_count"] or not predictions:
                    raise ValueError("preview attack count mismatch")
                shortened = report["duration_shortened_count"]
                subdivision = report.get("subdivision", 16)
                status = "exported"
            except ValueError as exc:
                predictions = []
                error = str(exc)[:300]
                status = "grid_refused" if error.startswith((
                    "Черновик не создан:", "Ритмическая сетка не вмещает", "Для предпросмотра нужны"
                )) else "other_refused"
            elapsed = perf_counter() - start
            labels = checked_read(annotations, ann[identity])
            truth = read_notes(json.loads(labels))
            row = {
                "track": identity, "player": identity[:2], "bpm": bpm, "status": status,
                "references": len(truth), "predictions": len(predictions), "matched": len(match(predictions, truth)),
                "duration_shortened_count": shortened, "subdivision": subdivision,
                "elapsed_seconds": elapsed, "error": error,
                "audio_sha256": hashlib.sha256(raw).hexdigest(),
                "canonical_wav_sha256": hashlib.sha256(wav).hexdigest(),
                "annotation_sha256": hashlib.sha256(labels).hexdigest(),
            }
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
    checks = {
        "roster": len(rows) == 24 and totals["references"] >= 100,
        "coverage": totals["coverage"] >= .8,
        "precision": totals["precision"] is not None and totals["precision"] >= .8,
        "recall": totals["delivered_recall"] >= .6,
    }
    report = {
        "protocol": "audio-draft-acceptance-a3", "archive_provenance": provenance,
        "scope": "reused full GuitarSet stress recordings; supplied filename tempo",
        "totals": totals, "gate": {"checks": checks, "passed": all(checks.values())},
        "by_player": {p: summarize_delivery([r for r in rows if r["player"] == p])
                      for p in sorted({r["player"] for r in rows})},
        "rows": rows, "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
