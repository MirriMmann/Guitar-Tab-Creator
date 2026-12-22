"""Score Basic Pitch experiments on the same frozen audio evaluation corpus."""

import subprocess
from collections import Counter
from pathlib import Path

from benchmarks.basic_pitch_candidates import model_predictions, same_pitch, select_candidates
from benchmarks.basic_pitch_onnx import MEMORY_BUDGET_BYTES, MODEL_SHA256, PROFILES
from benchmarks.librosa_comparison import digest, read, write
from benchmarks.multimodal_evaluation import (
    ONSET_US,
    PITCH_SEMITONES,
    Clip,
    Dataset,
    PredictedClip,
    evaluate_clip,
    match,
    note_counts,
    ratio,
)
from benchmarks.recording_evaluation import Inputs, partial_diagnostics, slice_prediction, validate_inputs


def score_complete(clip, prediction):
    row = evaluate_clip(clip, prediction)
    truth = sorted((note for note in clip.notes if note.kind == "attack"), key=lambda note: note.onset_us)
    pairs = match(prediction.events, truth, same_pitch)
    matched_truth, matched_pred = {j for _, j in pairs}, {i for i, _ in pairs}
    repeats = {
        i
        for i in range(1, len(truth))
        if truth[i].midi == truth[i - 1].midi and 0 < truth[i].onset_us - truth[i - 1].onset_us <= 600_000
    }
    low = {i for i, note in enumerate(truth) if clip.instrument == "bass" and note.midi <= 40}
    overlaps = set()
    for i, first in enumerate(truth):
        if first.offset_us is not None:
            for j in range(i + 1, len(truth)):
                later = truth[j]
                if later.onset_us >= first.offset_us:
                    break
                if first.midi != later.midi and later.offset_us is not None:
                    overlaps.update((i, j))
    offsets = [
        (prediction.events[i], truth[j])
        for i, j in pairs
        if prediction.events[i].offset_us is not None and truth[j].offset_us is not None
    ]
    octave_extras = 0
    for i, note in enumerate(prediction.events):
        if i in matched_pred or note.midi is None:
            continue
        for reference in truth:
            delta = abs(note.midi - reference.midi)
            if (
                abs(note.onset_us - reference.onset_us) <= ONSET_US
                and delta > PITCH_SEMITONES
                and abs(delta - 12 * round(delta / 12)) <= PITCH_SEMITONES
            ):
                octave_extras += 1
                break
    result = {
        key: row[key]
        for key in (
            "id",
            "instrument",
            "playing",
            "condition",
            "onset",
            "pitch_onset",
            "candidate_matches",
            "candidate_recall",
            "octave_errors",
            "onset_abs_error_us_sum",
            "onset_mae_us",
            "duration",
        )
    }
    result["false_notes"] = row["pitch_onset"]["predicted"] - row["pitch_onset"]["matched"]
    result["false_attacks"] = row["onset"]["predicted"] - row["onset"]["matched"]
    result["unmatched_octave_notes_near_attack"] = octave_extras
    for key, indices in (
        ("repeated_attacks", repeats),
        ("bass_midi_at_most_40", low),
        ("known_overlaps", overlaps),
    ):
        result[key] = {"matched": len(indices & matched_truth), "references": len(indices)}
    result["pitch_matched_offsets"] = {
        "labelled": sum(note.offset_us is not None for note in truth),
        "compared": len(offsets),
        "correct": sum(
            abs(p.offset_us - t.offset_us) <= max(ONSET_US, 0.2 * (t.offset_us - t.onset_us))
            for p, t in offsets
        ),
        "offset_abs_error_us_sum": sum(abs(p.offset_us - t.offset_us) for p, t in offsets),
        "length_abs_error_us_sum": sum(
            abs((p.offset_us - p.onset_us) - (t.offset_us - t.onset_us)) for p, t in offsets
        ),
    }
    return result


def aggregate(rows):
    result = {"clips": len(rows)}
    for key in ("onset", "pitch_onset"):
        result[key] = note_counts(
            *(sum(row[key][field] for row in rows) for field in ("matched", "predicted", "references"))
        )
    for key in (
        "false_notes",
        "false_attacks",
        "octave_errors",
        "unmatched_octave_notes_near_attack",
        "candidate_matches",
    ):
        result[key] = sum(row[key] for row in rows)
    result["candidate_recall"] = ratio(result["candidate_matches"], result["onset"]["references"])
    result["onset_mae_us"] = ratio(
        sum(row["onset_abs_error_us_sum"] for row in rows), result["onset"]["matched"]
    )
    for key in ("repeated_attacks", "bass_midi_at_most_40", "known_overlaps"):
        result[key] = {field: sum(row[key][field] for row in rows) for field in ("matched", "references")}
    offsets = {
        field: sum(row["pitch_matched_offsets"][field] for row in rows)
        for field in (
            "labelled",
            "compared",
            "correct",
            "offset_abs_error_us_sum",
            "length_abs_error_us_sum",
        )
    }
    offsets["offset_mae_us"] = ratio(offsets["offset_abs_error_us_sum"], offsets["compared"])
    offsets["length_mae_us"] = ratio(offsets["length_abs_error_us_sum"], offsets["compared"])
    result["pitch_matched_offsets"] = offsets
    return result


def score_experiment(args, upstream_files):
    dataset_hash, inputs_hash = digest(args.dataset), digest(args.inputs)
    dataset = Dataset.model_validate(read(args.dataset))
    inputs = Inputs.model_validate(read(args.inputs))
    groups = validate_inputs(dataset, inputs, args.media_root.resolve(strict=True), dataset_hash)
    prepared_file = args.prepared / "prepared.json"
    inference_file = args.inference / "inference.json"
    prepared, inference, parity, resources = (
        read(path) for path in (prepared_file, inference_file, args.parity, args.resources)
    )
    if (prepared["dataset_sha256"], prepared["inputs_sha256"]) != (dataset_hash, inputs_hash):
        raise ValueError("Preparation belongs to another corpus")
    if (
        inference["prepared_sha256"] != digest(prepared_file)
        or parity["prepared_sha256"] != digest(prepared_file)
        or parity["inference_sha256"] != digest(inference_file)
        or parity["upstream_files"] != upstream_files
        or inference["model_sha256"] != MODEL_SHA256
        or resources["model_sha256"] != MODEL_SHA256
    ):
        raise ValueError("Experiment receipts describe different inputs or models")
    by_id = {item["id"]: item for item in inference["recordings"]}
    roster = {case.id: case for case in inputs.cases}
    real_ids = {item["id"] for item in prepared["recordings"] if not item["synthetic"]}
    all_ids = {item["id"] for item in prepared["recordings"]}
    if (
        real_ids != set(roster)
        or all_ids != set(by_id)
        or all_ids != {item["id"] for item in parity["recordings"]}
        or len(all_ids) != len(prepared["recordings"])
    ):
        raise ValueError("Experiment recording roster changed")
    recordings = []
    local_candidates = []
    for item in prepared["recordings"]:
        model_result = by_id[item["id"]]
        if model_result["pcm_sha256"] != item["pcm_sha256"]:
            raise ValueError("Inference uses different prepared audio")
        if item["synthetic"]:
            clips = [Clip.model_validate(item["synthetic_clip"])]
        else:
            case = roster[item["id"]]
            if item["source_sha256"] != case.source_sha256 or item["purpose"] != case.purpose:
                raise ValueError("Recording source or role changed")
            clips = groups[case.source_sha256]
        baseline = PredictedClip.model_validate(item["classical"])
        variants = {
            "classical": baseline,
            "classical_observations": PredictedClip.model_validate(item["classical_observations"]),
        }
        selections = {}
        local_profiles = {}
        for profile in PROFILES:
            model_events = model_result["profiles"][profile]["notes"]
            model = model_predictions(baseline, model_events)
            pool, selected, receipt, decisions = select_candidates(
                baseline,
                item["observations"],
                item["attack_candidates"],
                model,
                model_events,
                item["min_midi"],
                item["max_midi"],
            )
            playable_ids = {
                decision["model_id"] for decision in decisions if decision["status"] != "outside_instrument"
            }
            bounded_model = model.model_copy(
                update={"events": [note for note in model.events if note.id in playable_ids]}
            )
            variants.update(
                {
                    f"model_{profile}": model,
                    f"bounded_{profile}": bounded_model,
                    f"pool_{profile}": pool,
                    f"selected_{profile}": selected,
                }
            )
            selections[profile] = receipt
            if args.candidates_output is not None:
                local_profiles[profile] = {
                    "pool": pool.model_dump(),
                    "selected": selected.model_dump(),
                    "decisions": decisions,
                }
        if args.candidates_output is not None:
            local_candidates.append(
                {"id": item["id"], "pcm_sha256": item["pcm_sha256"], "profiles": local_profiles}
            )
        rows = []
        for clip in clips:
            complete = clip.annotation == "complete"
            evaluate = score_complete if complete else partial_diagnostics
            rows.append(
                {
                    "id": clip.id,
                    "complete": complete,
                    "variants": {
                        name: evaluate(clip, slice_prediction(clip, prediction))
                        for name, prediction in variants.items()
                    },
                }
            )
        recordings.append(
            {
                "id": item["id"],
                "purpose": item["purpose"],
                "synthetic": item["synthetic"],
                "instrument": item["instrument"],
                "duration_us": item["duration_us"],
                "decode_seconds": item["decode_seconds"],
                "classical_seconds": item["classical_seconds"],
                "model_pcm_seconds": item["model_pcm_seconds"],
                "inference_seconds": model_result["inference_seconds"],
                "decoding_seconds": {
                    name: model_result["profiles"][name]["decode_seconds"] for name in PROFILES
                },
                "classical_peak_process_bytes": item["process_peak_working_set_bytes"],
                "model_peak_process_bytes": model_result["process_peak_working_set_bytes"],
                "selection": selections,
                "clips": rows,
            }
        )

    def summarize_group(predicate):
        rows = [
            clip
            for recording in recordings
            if predicate(recording)
            for clip in recording["clips"]
            if clip["complete"]
        ]
        return {name: aggregate([row["variants"][name] for row in rows]) for name in variants}

    real = summarize_group(lambda row: not row["synthetic"])
    development = summarize_group(lambda row: not row["synthetic"] and row["purpose"] == "development")
    regression = summarize_group(lambda row: not row["synthetic"] and row["purpose"] == "regression")
    bass = summarize_group(lambda row: not row["synthetic"] and row["instrument"] == "bass")
    guitar = summarize_group(lambda row: not row["synthetic"] and row["instrument"] == "guitar")
    synthetic = summarize_group(lambda row: row["synthetic"])

    def improved(summary):
        return (summary["selected_short"]["pitch_onset"]["f1"] or 0) > (
            summary["classical"]["pitch_onset"]["f1"] or 0
        )

    regressions = []
    for recording in recordings:
        if recording["synthetic"]:
            continue
        for clip in recording["clips"]:
            if clip["complete"]:
                before, after = (clip["variants"][name] for name in ("classical", "selected_short"))
                if (
                    after["pitch_onset"]["matched"] < before["pitch_onset"]["matched"]
                    or after["false_notes"] > before["false_notes"]
                ):
                    regressions.append(clip["id"])
    resource_pass = (
        resources["peak_working_set_bytes"] <= MEMORY_BUDGET_BYTES
        and resources["setup_seconds"] + resources["inference_seconds"] + resources["decode_seconds"] <= 60
        and resources["cancelled_without_result"]
        and max(row["model_peak_process_bytes"] for row in recordings) <= MEMORY_BUDGET_BYTES
    )
    measured_gain = improved(development) or improved(bass)
    decision = {
        "profile": "selected_short",
        "development_or_bass_f1_improved": measured_gain,
        "regressed_complete_clips": regressions,
        "resources_pass": resource_pass,
        "eligible_for_independent_validation": measured_gain and not regressions and resource_pass,
        "production_enabled": False,
    }
    files = (
        "basic_pitch_comparison.py",
        "basic_pitch_onnx.py",
        "basic_pitch_candidates.py",
        "basic_pitch_probes.py",
        "basic_pitch_metrics.py",
        "basic-pitch-runtime.lock",
        "basic-pitch-reference.lock",
        "process_memory.py",
        "multimodal_evaluation.py",
        "recording_evaluation.py",
    )
    if args.candidates_output is not None:
        write(
            args.candidates_output,
            {
                "prepared_sha256": digest(prepared_file),
                "model_sha256": MODEL_SHA256,
                "inference_sha256": digest(inference_file),
                "recordings": local_candidates,
            },
        )
    write(
        args.output,
        {
            "scope": "Frozen local development/regression audio, plus explicitly synthetic probes. No GP or video prior. Partial fragments report matches only.",
            "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "dataset_sha256": dataset_hash,
            "inputs_sha256": inputs_hash,
            "prepared_sha256": digest(prepared_file),
            "inference_sha256": digest(inference_file),
            "source_hashes": {name: digest(Path(__file__).with_name(name)) for name in files},
            "classical_source_hashes": {
                name: digest(Path(__file__).resolve().parents[1] / "src" / "tab_refiner" / name)
                for name in ("audio.py", "attack_notes.py", "fusion.py", "alignment.py", "note_gaps.py")
            },
            "sample_rate": prepared["sample_rate"],
            "classical_algorithm": prepared["classical_algorithm"],
            "phrase_algorithm": prepared["phrase_algorithm"],
            "classical_packages": prepared["packages"],
            "model_sha256": MODEL_SHA256,
            "upstream_commit": inference["upstream_commit"],
            "model_packages": inference["packages"],
            "model_settings": inference["settings"],
            "model_setup_seconds": inference["setup_seconds"],
            "model_providers": inference["cpu_providers"],
            "model_memory_budget_bytes": inference["memory_budget_bytes"],
            "parity": parity,
            "resources": resources,
            "recordings": recordings,
            "summary": {
                "real_complete": real,
                "development": development,
                "regression": regression,
                "guitar": guitar,
                "bass": bass,
                "synthetic": synthetic,
            },
            "selection_totals": {
                profile: dict(
                    sum(
                        (Counter(row["selection"][profile]) for row in recordings if not row["synthetic"]),
                        Counter(),
                    )
                )
                for profile in PROFILES
            },
            "decision": decision,
        },
    )
