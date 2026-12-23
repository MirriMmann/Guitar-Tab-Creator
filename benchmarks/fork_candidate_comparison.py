"""Compare the fork's single-attack ranker on the frozen Issue #9 DSP attacks."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.librosa_comparison import digest, read, write
from benchmarks.mediapipe_geometry import project_recording
from benchmarks.multimodal_evaluation import (
    PITCH_SEMITONES,
    Dataset,
    PredictedClip,
    Prediction,
    evaluate_clip,
    match,
    summarize,
)
from benchmarks.multimodal_search_comparison import read_model, validate_receipts
from benchmarks.recording_evaluation import Inputs, slice_prediction, validate_inputs
from tab_refiner.fusion import combined_event_evidence
from tab_refiner.research_candidate_ledger import rank_candidates


def fixed_attacks(recording, duration_us):
    return [o for o in recording["observations"] if 0 <= o["onset_us"] < min(o["offset_us"], duration_us)]


def rank_recording(case, clip, observations, model, hand=None, fallback=None):
    events = [{**e, "id": e["model_id"]} for e in model["events"]]
    times = [f["time_us"] for f in hand["frames"]] if hand else []
    selected = []
    for obs in observations:
        onset = obs["onset_us"]
        offset = min(obs["offset_us"], clip.source.duration_us)
        visual = combined_event_evidence(hand, times, onset, offset, fallback) if hand else None
        ledger = rank_candidates(
            events,
            observations,
            onset,
            tuning=clip.tuning,
            fret_count=clip.fret_count,
            capo=clip.capo,
            video=visual,
        )
        if ledger["candidates"]:
            best = ledger["candidates"][0]
            selected.append(
                Prediction(
                    id=obs["id"],
                    onset_us=onset,
                    offset_us=offset,
                    midi=best["midi"],
                    string=best["string"],
                    fret=best["fret"],
                    candidates=sorted({c["midi"] for c in ledger["candidates"]}),
                )
            )
    return PredictedClip(id=case.id, source_sha256=clip.source.sha256, events=selected)


def pitch_changes(reference, stream, observations):
    truth = [n for n in reference.notes if n.kind == "attack"]
    original = {o["id"]: o["midi"] for o in observations}
    counts = Counter(dsp_correct_prototype_wrong=0, prototype_correct_dsp_wrong=0, both_wrong=0)
    for i, j in match(stream.events, truth, lambda p, t: True):
        predicted, actual = stream.events[i], truth[j]
        if abs(predicted.midi - original[predicted.id]) <= PITCH_SEMITONES:
            continue
        dsp_correct = abs(original[predicted.id] - actual.midi) <= PITCH_SEMITONES
        prototype_correct = abs(predicted.midi - actual.midi) <= PITCH_SEMITONES
        if dsp_correct and not prototype_correct:
            counts["dsp_correct_prototype_wrong"] += 1
        elif prototype_correct and not dsp_correct:
            counts["prototype_correct_dsp_wrong"] += 1
        elif not dsp_correct and not prototype_correct:
            counts["both_wrong"] += 1
    return dict(counts)


def run(args):
    dataset_hash, inputs_hash = digest(args.dataset), digest(args.inputs)
    dataset, inputs = Dataset.model_validate(read(args.dataset)), Inputs.model_validate(read(args.inputs))
    groups = validate_inputs(dataset, inputs, args.media_root.resolve(strict=True), dataset_hash)
    audio, audio_infer, hand, hand_infer, receipts = validate_receipts(args, dataset_hash, inputs_hash)
    previous = read(args.baseline / "report.json")
    if (previous["dataset_sha256"], previous["inputs_sha256"], previous["receipt_sha256"]) != (
        dataset_hash,
        inputs_hash,
        receipts,
    ):
        raise ValueError("Issue #9 baseline belongs to different inputs")
    complete_rows = defaultdict(list)
    full_baseline_rows = defaultdict(list)
    changes = defaultdict(Counter)
    recordings = []
    prediction_hashes = {}
    for case in inputs.cases:
        clips = groups[case.source_sha256]
        clip = clips[0]
        item = audio[case.id]
        observations = fixed_attacks(item, clip.source.duration_us)
        # The frozen PCM starts at zero on the original recording clock.
        features = {
            "start_us": 0,
            "observations": item["observations"],
            "attack_candidates": item["attack_candidates"],
        }
        model = read_model(case, clip, features, item, audio_infer[case.id], args)
        hand_item, receipt = hand[case.id], hand_infer[case.id]
        path = args.hand_inference / receipt["file"]
        if hand_item["source_sha256"] != clip.source.sha256 or digest(path) != receipt["sha256"]:
            raise ValueError("Hand evidence changed")
        roi = {**project_recording(hand_item, read(path), "roi"), "detector": "mediapipe"}
        fallback = hand_item["classical_hand"]
        streams = {
            "fork_audio": rank_recording(case, clip, observations, model),
            "fork_video": rank_recording(case, clip, observations, model, roi, fallback),
        }
        baseline_path = args.baseline / f"{case.id}-predictions.json"
        prediction_hashes[case.id] = digest(baseline_path)
        baseline = read(baseline_path)
        identities = {o["id"] for o in observations}
        for name, key in (("current_audio", "audio_model_only"), ("current_video", "video_model_roi_only")):
            original = PredictedClip.model_validate(baseline[key])
            if original.source_sha256 != clip.source.sha256 or original.id != case.id:
                raise ValueError("Issue #9 prediction belongs to different recording")
            for reference in clips:
                if reference.annotation == "complete":
                    full_baseline_rows[key].append(
                        evaluate_clip(reference, slice_prediction(reference, original))
                    )
            streams[name] = original.model_copy(
                update={"events": [p for p in original.events if p.id in identities]}
            )
        rows = {}
        for name, stream in streams.items():
            metrics = []
            changed = Counter()
            for ref in clips:
                if ref.annotation != "complete":
                    continue
                pred = slice_prediction(ref, stream)
                metrics.append(evaluate_clip(ref, pred))
                if name.startswith("fork_"):
                    changed.update(pitch_changes(ref, pred, observations))
            complete_rows[name].extend(metrics)
            changes[name].update(changed)
            rows[name] = {
                "complete": summarize(metrics),
                "pitch_changes": dict(changed),
                "selected": len(stream.events),
            }
        recordings.append({"id": case.id, "fixed_attacks": len(observations), "modes": rows})
        print(
            case.id,
            {
                name: (
                    row["complete"]["pitch_onset"]["matched"],
                    row["complete"]["fingering_exact"]["matched"],
                )
                for name, row in rows.items()
            },
            flush=True,
        )
    for key, rows in full_baseline_rows.items():
        actual = summarize(rows)
        expected = previous["summary"][key]["phrase"]
        if any(actual[k] != expected[k] for k in ("onset", "pitch_onset", "fingering_exact")):
            raise ValueError("Stored predictions disagree with the measured Issue #9 baseline")
    return {
        "scope": "Fixed classical DSP attacks, no GP prior. Complete annotated fragments; prototype requires review of every selected note. Baseline model-only recoveries outside the shared attack IDs are excluded.",
        "dataset_sha256": dataset_hash,
        "inputs_sha256": inputs_hash,
        "receipt_sha256": receipts,
        "baseline_prediction_sha256": prediction_hashes,
        "recordings": recordings,
        "summary": {
            name: {"metrics": summarize(rows), "pitch_changes": dict(changes[name])}
            for name, rows in complete_rows.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in (
        "dataset",
        "inputs",
        "media-root",
        "audio-prepared",
        "audio-inference",
        "hand-prepared",
        "hand-inference",
        "baseline",
        "output",
    ):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, report)


if __name__ == "__main__":
    main()
