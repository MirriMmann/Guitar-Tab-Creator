"""Compare notation on identical frozen attacks, with an optional Librosa beat reference.

Private snapshots are assembled from Issue #9 receipts. Only aggregate metrics are
exported. Librosa runs in the separate, hash-locked reference environment.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from benchmarks.librosa_comparison import digest, read, write


def attack_digest(case):
    fields = ("observation_id", "midi", "string", "fret", "onset_us", "offset_us", "attack_group")
    notes = [{key: n[key] for key in fields if key in n} for n in case["phrase"]["notes"]]
    return hashlib.sha256(json.dumps(notes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def collect(args):
    from benchmarks.multimodal_evaluation import Dataset
    from benchmarks.recording_evaluation import Inputs, validate_inputs

    dataset = Dataset.model_validate(read(args.annotations / "dataset.json"))
    inputs = Inputs.model_validate(read(args.annotations / "inputs.json"))
    dataset_hash = digest(args.annotations / "dataset.json")
    inputs_hash = digest(args.annotations / "inputs.json")
    groups = validate_inputs(dataset, inputs, args.media_root.resolve(strict=True), dataset_hash)
    prior = read(args.frozen / "report.json")
    if (prior["dataset_sha256"], prior["inputs_sha256"]) != (dataset_hash, inputs_hash):
        raise ValueError("Frozen predictions belong to another corpus")
    cases = []
    for case in inputs.cases:
        clip = groups[case.source_sha256][0]
        prediction_path = args.frozen / f"{case.id}-predictions.json"
        predictions = read(prediction_path)
        for mode, key in (("only", "video_model_roi_only"), ("draft", "video_model_roi_draft")):
            if key not in predictions:
                continue
            value = predictions[key]
            if value["source_sha256"] != case.source_sha256:
                raise ValueError("Frozen prediction source changed")
            notes = [
                {
                    **{k: n[k] for k in ("midi", "string", "fret", "onset_us", "offset_us")},
                    "observation_id": n["id"],
                }
                for n in value["events"]
                if n["offset_us"] is not None and n["offset_us"] > n["onset_us"]
            ]
            cases.append(
                {
                    "id": case.id,
                    "mode": mode,
                    "tuning": clip.tuning,
                    "capo": clip.capo,
                    "fret_count": clip.fret_count,
                    "source_sha256": case.source_sha256,
                    "duration_us": clip.source.duration_us,
                    "prediction_sha256": digest(prediction_path),
                    "phrase": {
                        "status": "provisional",
                        "notes": notes,
                        "excluded": [],
                        "recognition": "monophonic",
                    },
                }
            )
    chord = read(args.chord_api / "report.json")
    for case in chord["recordings"]:
        label = case["id"]
        path = args.chord_probe / f"{label}-evidence-v2.json"
        phrase = read(path)["phrase"]
        features = read(args.chord_probe / f"{label}-features.json")
        if (
            sorted({n["onset_us"] for n in phrase["notes"]}) != case["predicted_group_onsets_us"]
            or len(phrase["notes"]) != case["local_model"]["predicted_notes"]
        ):
            raise ValueError("Chord probe and API receipt disagree")
        cases.append(
            {
                "id": label,
                "mode": "only",
                "tuning": features["track"]["tuning"],
                "capo": 0,
                "fret_count": 24,
                "source_sha256": case["video_sha256"],
                "duration_us": features["duration_us"],
                "prediction_sha256": digest(path),
                "phrase": phrase,
            }
        )
    write(
        args.output,
        {
            "dataset_sha256": dataset_hash,
            "inputs_sha256": inputs_hash,
            "receipt_sha256": prior["receipt_sha256"],
            "cases": cases,
        },
    )


def pcm_sources(snapshot, prepared, chord_probe):
    manifest = read(prepared / "prepared.json")
    if (
        manifest["dataset_sha256"] != snapshot["dataset_sha256"]
        or manifest["inputs_sha256"] != snapshot["inputs_sha256"]
    ):
        raise ValueError("PCM manifest belongs to another corpus")
    entries = {r["source_sha256"]: r for r in manifest["recordings"]}
    for case in snapshot["cases"]:
        if case["mode"] != "only":
            continue
        if case["source_sha256"] in entries:
            item = entries[case["source_sha256"]]
            path = prepared / item["pcm"]
            if digest(path) != item["pcm_sha256"]:
                raise ValueError("Prepared PCM changed")
        else:
            path = chord_probe / f"{case['id']}.npy"
        yield case, path, manifest["sample_rate"]


def librosa_reference(args):
    from importlib.metadata import version

    import librosa
    import numpy as np

    snapshot = read(args.snapshot)
    rows = []
    for case, path, sr in pcm_sources(snapshot, args.prepared, args.chord_probe):
        started = perf_counter()
        pcm = np.load(path, allow_pickle=False)
        # Beat phase and octave are independent hypotheses from the same sound.
        bpm, beats = librosa.beat.beat_track(y=pcm, sr=sr, hop_length=256, trim=False)
        tempo = float(np.asarray(bpm).ravel()[0])
        beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=256)
        row = {
            "id": case["id"],
            "pcm_sha256": digest(path),
            "bpm": round(tempo, 3),
            "beat_count": len(beat_times),
            "seconds": perf_counter() - started,
        }
        onsets = np.array(sorted({n["onset_us"] / 1e6 for n in case["phrase"]["notes"]}))
        if tempo > 0 and len(beat_times):
            # Distance to an eighth-note grid with Librosa's phase, in seconds.
            phase = beat_times[0]
            step = 30 / tempo
            row["onset_grid_mae_ms"] = float(
                np.mean(np.abs((onsets - phase) - np.rint((onsets - phase) / step) * step)) * 1000
            )
        rows.append(row)
        print(row, flush=True)
    write(
        args.output,
        {
            "librosa": version("librosa"),
            "numpy": version("numpy"),
            "snapshot_sha256": digest(args.snapshot),
            "rows": rows,
        },
    )


def reference_metrics(case, old_grid, new_grid, clips):
    from benchmarks.multimodal_evaluation import ONSET_US, match

    old = {n["source_id"]: n for n in old_grid["notes"]}
    new = {n["source_id"]: n for n in new_grid["notes"]}
    truth = [
        t
        for clip in clips
        for t in clip.notes
        if t.kind == "attack"
        and t.onset_us is not None
        and t.midi is not None
        and t.onset_uncertainty_us is not None
        and t.onset_uncertainty_us <= ONSET_US
    ]
    pred = [SimpleNamespace(**n) for n in case["phrase"]["notes"]]
    pairs = match(pred, truth, lambda a, b: abs(a.midi - b.midi) <= 0.5)
    result = {
        "matched": len(pairs),
        "matched_ends": 0,
        "before_onset_abs_us": 0,
        "after_onset_abs_us": 0,
        "before_offset_abs_us": 0,
        "after_offset_abs_us": 0,
        "before_duration_abs_us": 0,
        "after_duration_abs_us": 0,
    }
    for i, j in pairs:
        a, b = pred[i], truth[j]
        for label, grid in (("before", old), ("after", new)):
            event = grid[a.observation_id]
            onset = a.onset_us + event["onset_error_us"]
            offset = a.offset_us + event["offset_error_us"]
            result[f"{label}_onset_abs_us"] += abs(onset - b.onset_us)
            if b.offset_us is not None:
                result[f"{label}_offset_abs_us"] += abs(offset - b.offset_us)
                result[f"{label}_duration_abs_us"] += abs((offset - onset) - (b.offset_us - b.onset_us))
        result["matched_ends"] += b.offset_us is not None
    return result


def compare(args):
    import base64

    import numpy as np

    from benchmarks.multimodal_evaluation import Dataset
    from tab_refiner.audio_draft import grid_timing_metrics, make_grid, make_recording_grid
    from tab_refiner.gp import import_gp
    from tab_refiner.phrase_preview import phrase_preview
    from tab_refiner.recording_tempo import measured_accents
    from tab_refiner.rhythm import RhythmGrid, quantize_events, timing_metrics

    snapshot = read(args.snapshot)
    if digest(args.annotations / "dataset.json") != snapshot["dataset_sha256"]:
        raise ValueError("Reference labels changed")
    dataset = Dataset.model_validate(read(args.annotations / "dataset.json"))
    clips = defaultdict(list)
    for clip in dataset.clips:
        clips[clip.source.sha256].append(clip)
    prior = read(args.baseline)
    prior = prior.get("baseline", prior)
    rows = []
    before = {(r["id"], r["mode"]): r for r in prior["rows"]}
    pcm = {c["id"]: (path, sr) for c, path, sr in pcm_sources(snapshot, args.prepared, args.chord_probe)}
    for case in snapshot["cases"]:
        old = before[case["id"], case["mode"]]
        phrase = case["phrase"]
        notes = phrase["notes"]
        origin = min(n["onset_us"] for n in notes)
        if (
            old["notes"] != len(notes)
            or old["origin_us"] != origin
            or (old.get("attack_sha256") is not None and old["attack_sha256"] != attack_digest(case))
        ):
            raise ValueError("Baseline uses different attacks")
        # Accents were absent from older frozen predictions. Recover production
        # post-attack levels from their PCM (chord probes retain full frames).
        if case["id"] in ("five", "six"):
            features = read(args.chord_probe / f"{case['id']}-features.json")["features"]
            phrase["rhythm_accents"] = measured_accents(notes, features["frames"])
        else:
            path, sr = pcm[case["id"]]
            samples = np.load(path, allow_pickle=False)
            frames = [
                {"time_us": round(i * 1e6 / sr), "rms": float(np.std(samples[i : i + round(0.025 * sr)]))}
                for i in range(0, len(samples) - round(0.025 * sr), round(0.005 * sr))
            ]
            phrase["rhythm_accents"] = measured_accents(notes, frames)
        items = [
            {
                "source_id": n["observation_id"],
                "midi": n["midi"],
                "onset_us": n["onset_us"] - origin,
                "offset_us": n["offset_us"] - origin,
                "fingerings": [{"string": n["string"], "fret": n["fret"]}],
                **({"attack_group": n["attack_group"]} if "attack_group" in n else {}),
            }
            for n in notes
        ]
        instrument = (case["tuning"], case["fret_count"], case["capo"])
        old_grid = make_grid(items, *instrument, old["bpm"], 0, subdivision=old["subdivision"])
        start = perf_counter()
        preview = phrase_preview(phrase, {"tuning": case["tuning"], "capo": case["capo"]}, case["fret_count"])
        score = import_gp(base64.b64decode(preview["gp_base64"]))
        new_grid = make_recording_grid(
            items,
            *instrument,
            preview["bpm"],
            0,
            meter=preview["meter"],
            pickup_eighths=preview["pickup_eighths"],
        )
        row = {
            "id": case["id"],
            "mode": case["mode"],
            "pcm_sha256": digest(pcm[case["id"]][0]),
            "attack_sha256": attack_digest(case),
            "bpm": preview["bpm"],
            "subdivision": preview["subdivision"],
            "meter": preview["meter"],
            "pickup_eighths": preview["pickup_eighths"],
            "meter_source": preview["meter_source"],
            "tempo_source": preview["tempo_source"],
            "tempo_ambiguous": preview["tempo_ambiguous"],
            "notes": preview["note_count"],
            "attacks": sum(not e["tie"] for e in score["events"]),
            "ties": sum(e["tie"] for e in score["events"]),
            "diagnostics": len(score["diagnostics"]),
            "bars": preview["bar_count"],
            "elapsed_seconds": perf_counter() - start,
            "before": {
                "bpm": old["bpm"],
                "subdivision": old["subdivision"],
                "notes": old["notes"],
                "ties": old["ties"],
                **grid_timing_metrics(old_grid),
            },
            **preview["timing_metrics"],
            "tempo_candidates": preview["tempo_candidates"],
            "grid_candidates": preview["grid_candidates"],
            "labelled": reference_metrics(case, old_grid, new_grid, clips[case["source_sha256"]]),
        }
        if phrase.get("recognition") == "monophonic":
            events, _ = quantize_events(
                notes,
                RhythmGrid(bpm=preview["bpm"], origin_us=origin),
                preview["subdivision"],
                "acoustic",
                strict=True,
            )
            row["rhythm_panel"] = {"before": old.get("rhythm_panel"), "after": timing_metrics(events)}
        if row["notes"] != old["notes"] or row["attacks"] != old["notes"] or row["diagnostics"]:
            raise ValueError("Notation dropped attacks or produced invalid bars")
        rows.append(row)
        print(
            case["id"],
            case["mode"],
            old["bpm"],
            row["bpm"],
            old["subdivision"],
            row["subdivision"],
            [round(row[k], 1) for k in ("onset_mae_ms", "offset_mae_ms", "duration_mae_ms")],
            old["ties"],
            row["ties"],
            flush=True,
        )
    write(
        args.output,
        {
            "baseline_revision": prior["revision"],
            "dataset_sha256": snapshot["dataset_sha256"],
            "inputs_sha256": snapshot["inputs_sha256"],
            "receipt_sha256": snapshot["receipt_sha256"],
            "snapshot_sha256": digest(args.snapshot),
            "rows": rows,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    collect_parser = cmds.add_parser("collect")
    collect_parser.add_argument("--media-root", type=Path, required=True)
    collect_parser.add_argument("--annotations", type=Path, required=True)
    collect_parser.add_argument("--frozen", type=Path, required=True)
    collect_parser.add_argument("--chord-api", type=Path, required=True)
    collect_parser.add_argument("--chord-probe", type=Path, required=True)
    collect_parser.add_argument("--output", type=Path, required=True)
    for action in ("librosa", "compare"):
        command = cmds.add_parser(action)
        for field in ("snapshot", "prepared", "chord-probe", "output"):
            command.add_argument("--" + field, type=Path, required=True)
        if action == "compare":
            command.add_argument("--baseline", type=Path, required=True)
            command.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()
    {"collect": collect, "librosa": librosa_reference, "compare": compare}[args.action](args)


if __name__ == "__main__":
    main()
