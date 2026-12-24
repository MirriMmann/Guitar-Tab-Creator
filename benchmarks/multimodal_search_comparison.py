"""Paired Issue #9 measurements using frozen audio/model and tracking receipts."""

import argparse
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np

from benchmarks.librosa_comparison import digest, read, write
from benchmarks.mediapipe_geometry import project_recording
from benchmarks.multimodal_evaluation import (
    ONSET_US,
    PITCH_SEMITONES,
    Dataset,
    PredictedClip,
    Prediction,
    evaluate_clip,
    match,
    summarize,
)
from benchmarks.recording_evaluation import (
    Inputs,
    extract_audio,
    neutral_state,
    partial_diagnostics,
    slice_prediction,
    validate_inputs,
)
from tab_refiner.alignment import compare_draft
from tab_refiner.audio import instrument_fmin
from tab_refiner.fusion import AnalysisConfig, recording_phrase
from tab_refiner.gp import import_gp
from tab_refiner.model_audio import model_polyphonic, summarize_model
from tab_refiner.model_runtime import AUDIO_MODEL_SHA, HAND_MODEL_SHA
from tab_refiner.phrase_review import review_points
from tab_refiner.project import Projects


def prediction(case, clip, phrase):
    return PredictedClip(
        id=case.id,
        source_sha256=clip.source.sha256,
        events=[
            Prediction(
                id=n["observation_id"],
                onset_us=n["onset_us"],
                offset_us=min(n["offset_us"], clip.source.duration_us),
                midi=n["midi"],
                string=n["string"],
                fret=n["fret"],
                candidates=sorted({p["midi"] for p in n.get("alternatives", [])}),
            )
            for n in phrase["notes"]
            if 0 <= n["onset_us"] < clip.source.duration_us
        ],
    )


def _matched_pitch_attacks(reference, stream):
    truth = [
        n
        for n in reference.notes
        if n.kind == "attack"
        and n.onset_us is not None
        and n.midi is not None
        and n.onset_uncertainty_us is not None
        and n.onset_uncertainty_us <= ONSET_US
    ]
    predicted = stream.events
    pairs = match(
        predicted, truth, lambda a, b: a.midi is not None and abs(a.midi - b.midi) <= PITCH_SEMITONES
    )
    return [(predicted[i], truth[j]) for i, j in pairs]


def conditional_fingering(reference, stream):
    known = [(p, t) for p, t in _matched_pitch_attacks(reference, stream) if t.string is not None]
    return {
        "matched_known": len(known),
        "correct": sum((a.string, a.fret) == (b.string, b.fret) for a, b in known),
    }


def _contains_position(options, target):
    return any(
        (candidate["string"], candidate["fret"]) == (target.string, target.fret)
        and abs(candidate["midi"] - target.midi) <= PITCH_SEMITONES
        for candidate in options
    )


def fingering_review_diagnostics(reference, stream, phrase, points):
    """Count wrong positions on matched pitches and attacks with known fingering."""
    selected = {note["observation_id"]: note for note in phrase["notes"]}
    queued = {point["observation_id"]: point["alternatives"] for point in points}
    counts = Counter(
        errors=0,
        outside_review=0,
        retained_alternative=0,
        retained_in_review=0,
        offered_alternative=0,
        with_visual_weight=0,
    )
    for note, target in _matched_pitch_attacks(reference, stream):
        if target.string is None or (note.string, note.fret) == (target.string, target.fret):
            continue
        evidence = selected[note.id]

        retained = _contains_position(evidence.get("alternatives", ()), target)
        counts["errors"] += 1
        counts["outside_review"] += note.id not in queued
        counts["retained_alternative"] += retained
        counts["retained_in_review"] += retained and note.id in queued
        counts["offered_alternative"] += _contains_position(queued.get(note.id, ()), target)
        counts["with_visual_weight"] += (evidence.get("visual") or {}).get("weight", 0) > 0
    return dict(counts)


def repeated_pitch_strings(clips):
    positions = defaultdict(set)
    for clip in clips:
        if clip.annotation == "complete":
            for note in clip.notes:
                if note.kind == "attack" and note.string is not None:
                    positions[round(note.midi)].add(note.string)
    return {midi for midi, strings in positions.items() if len(strings) > 1}


def position_choice_diagnostics(reference, stream, repeated):
    known = [
        n
        for n in reference.notes
        if n.kind == "attack"
        and n.string is not None
        and n.onset_us is not None
        and n.onset_uncertainty_us is not None
        and n.onset_uncertainty_us <= ONSET_US
    ]
    ambiguous = [
        n
        for n in known
        if sum(
            0 <= round(n.midi) - pitch - reference.capo <= reference.fret_count - reference.capo
            for pitch in reference.tuning
        )
        > 1
    ]
    result = {}
    for name, truth in (
        ("multiple_playable_strings", ambiguous),
        ("repeated_on_different_strings", [n for n in known if round(n.midi) in repeated]),
    ):
        pairs = match(
            stream.events, truth, lambda p, t: p.midi is not None and abs(p.midi - t.midi) <= PITCH_SEMITONES
        )
        result[name] = {
            "references": len(truth),
            "matched_pitch": len(pairs),
            "correct_pair": sum(
                (stream.events[i].string, stream.events[i].fret) == (truth[j].string, truth[j].fret)
                for i, j in pairs
            ),
        }
    return result


def unreviewed_diagnostics(reference, stream, queued):
    """Evaluate selected notes outside the review queue, without calibrating a confidence claim."""
    truth = [n for n in reference.notes if n.kind == "attack"]
    predicted = stream.events
    paired = dict(match(predicted, truth, lambda p, t: True))
    counts = Counter(correct=0, pitch_only=0, wrong_pitch=0, wrong_fingering=0, extra=0)
    for i, note in enumerate(predicted):
        if note.id in queued:
            continue
        if i not in paired:
            counts["extra"] += 1
            continue
        actual = truth[paired[i]]
        if note.midi is None or abs(note.midi - actual.midi) > PITCH_SEMITONES:
            counts["wrong_pitch"] += 1
        elif actual.string is None:
            counts["pitch_only"] += 1
        elif (note.string, note.fret) != (actual.string, actual.fret):
            counts["wrong_fingering"] += 1
        else:
            counts["correct"] += 1
    return dict(counts)


def validate_receipts(args, dataset_hash, inputs_hash):
    apath = args.audio_prepared / "prepared.json"
    ipath = args.audio_inference / "inference.json"
    hpath = args.hand_prepared / "prepared.json"
    himpath = args.hand_inference / "inference.json"
    audio, audio_infer = read(apath), read(ipath)
    hand, hand_infer = read(hpath), read(himpath)
    for prepared in (audio, hand):
        if (prepared["dataset_sha256"], prepared["inputs_sha256"]) != (dataset_hash, inputs_hash):
            raise ValueError("Prepared inputs differ from the frozen evaluation corpus")
    for prepared_path, receipt, sha in (
        (apath, audio_infer, AUDIO_MODEL_SHA),
        (hpath, hand_infer, HAND_MODEL_SHA),
    ):
        if receipt["model_sha256"] != sha or receipt["prepared_sha256"] != digest(prepared_path):
            raise ValueError("Model receipt does not match frozen observations")
    return (
        {r["id"]: r for r in audio["recordings"]},
        {r["id"]: r for r in audio_infer["recordings"]},
        {r["id"]: r for r in hand["recordings"]},
        {r["id"]: r for r in hand_infer["recordings"]},
        {
            "audio_prepared": digest(apath),
            "audio_inference": digest(ipath),
            "hand_prepared": digest(hpath),
            "hand_inference": digest(himpath),
        },
    )


def read_model(case, clip, features, prepared, receipt, args):
    if prepared["source_sha256"] != clip.source.sha256:
        raise ValueError("Audio model recording differs")
    pcm = args.audio_prepared / prepared["pcm"]
    activations = args.audio_inference / receipt["activations"]
    if digest(pcm) != prepared["pcm_sha256"] or digest(activations) != receipt["activations_sha256"]:
        raise ValueError("Model PCM or activations changed")
    if (
        prepared["observations"] != features["observations"]
        or prepared["attack_candidates"] != features["attack_candidates"]
    ):
        raise ValueError(f"Acoustic evidence changed for {case.id}")
    with np.load(activations, allow_pickle=False) as values:
        result = summarize_model(
            np.load(pcm, allow_pickle=False),
            dict(values),
            {name: data["notes"] for name, data in receipt["profiles"].items()},
            features,
            cancel=Event(),
        )
    return {**result, "status": "ready"}


def draft_state(case, clip, root, output):
    data = case.draft_gp.checked_path(root).read_bytes()
    score = import_gp(data)
    state = Projects(output / "work" / case.id).create(score, data, case.id, "draft.gp")
    state.update(selected_track=case.draft_track, fret_count=clip.fret_count)
    track = next(t for t in score["tracks"] if t["index"] == case.draft_track)
    if (track["tuning"], track["capo"]) != (clip.tuning, clip.capo):
        raise ValueError("Incorrect draft instrument")
    return state


def run(args):
    dataset_hash, inputs_hash = digest(args.dataset), digest(args.inputs)
    dataset, inputs = Dataset.model_validate(read(args.dataset)), Inputs.model_validate(read(args.inputs))
    root = args.media_root.resolve(strict=True)
    groups = validate_inputs(dataset, inputs, root, dataset_hash)
    audio, audio_infer, hand, hand_infer, receipts = validate_receipts(args, dataset_hash, inputs_hash)
    args.output.mkdir(parents=True, exist_ok=False)
    recordings = []
    per_mode = {}
    for case in inputs.cases:
        clips = groups[case.source_sha256]
        repeated = repeated_pitch_strings(clips)
        clip = clips[0]
        neutral = neutral_state(clip)
        track = neutral["score"]["tracks"][0]
        config = AnalysisConfig(fmin=instrument_fmin(clip.tuning))
        features = extract_audio(root / clip.source.relative_path, config, clip.source.duration_us, Event())
        model = read_model(case, clip, features, audio[case.id], audio_infer[case.id], args)
        item, receipt = hand[case.id], hand_infer[case.id]
        path = args.hand_inference / receipt["file"]
        if item["source_sha256"] != clip.source.sha256 or digest(path) != receipt["sha256"]:
            raise ValueError("Hand model recording differs")
        observations = read(path)
        classic_hand = item["classical_hand"]
        reports = {}
        for profile in ("full", "roi"):
            reports[profile] = {**project_recording(item, observations, profile), "detector": "mediapipe"}
        draft = draft_state(case, clip, root, args.output) if case.draft_gp else None
        streams = {}
        complete = {}
        for suffix, state in (("only", neutral), ("draft", draft)):
            if state is None:
                continue
            comparison = (
                {"matches": [], "alignment": {"mode": "order"}}
                if suffix == "only"
                else compare_draft(state, features, config, 0, clip.source.duration_us, Event())
            )
            modes = {
                "audio_classic": (None, None),
                "video_classic": (None, {"segments": [], "automatic_hand": classic_hand}),
                "audio_model": (model, None),
                **{
                    "video_model_" + profile: (
                        model,
                        {"segments": [], "automatic_hand": report, "classical_hand": classic_hand},
                    )
                    for profile, report in reports.items()
                },
            }
            for mode, (model_report, fusion) in modes.items():
                name = mode + "_" + suffix
                started = perf_counter()
                phrase = recording_phrase(
                    state,
                    features,
                    comparison,
                    config,
                    Event(),
                    0,
                    clip.source.duration_us,
                    fusion,
                    model_report,
                )
                stream = prediction(case, clip, phrase)
                queued = {point["observation_id"] for point in review_points(phrase)}
                streams[name] = {
                    "prediction": stream.model_dump(),
                    "review_points": len(queued),
                    "recognition": phrase["recognition"],
                    "search_seconds": perf_counter() - started,
                    "excluded": dict(Counter(n["reason"] for n in phrase["excluded"])),
                }
                rows = []
                for ref in clips:
                    pred = slice_prediction(ref, stream)
                    metrics = (
                        evaluate_clip(ref, pred)
                        if ref.annotation == "complete"
                        else partial_diagnostics(ref, pred)
                    )
                    result = {
                        "id": ref.id,
                        "complete": ref.annotation == "complete",
                        "metrics": metrics,
                        "conditional": conditional_fingering(ref, pred),
                        **(
                            {"position_choices": position_choice_diagnostics(ref, pred, repeated)}
                            if ref.annotation == "complete"
                            else {}
                        ),
                        **(
                            {"unreviewed": unreviewed_diagnostics(ref, pred, queued)}
                            if ref.annotation == "complete"
                            else {}
                        ),
                    }
                    rows.append(result)
                    if result["complete"]:
                        per_mode.setdefault(name, []).append(result)
                complete[name] = rows
        recordings.append(
            {
                "id": case.id,
                "purpose": case.purpose,
                "auto_polyphonic": model_polyphonic(model, track, clip.fret_count),
                "modes": {
                    name: {k: v for k, v in data.items() if k != "prediction"}
                    for name, data in streams.items()
                },
                "clips": complete,
            }
        )
        write(
            args.output / f"{case.id}-predictions.json",
            {name: data["prediction"] for name, data in streams.items()},
        )
        print(
            case.id,
            {
                mode: (
                    sum(r["conditional"]["correct"] for r in rows if r["complete"]),
                    streams[mode]["review_points"],
                )
                for mode, rows in complete.items()
            },
            flush=True,
        )
    summary = {}
    for mode, rows in per_mode.items():
        queue_totals = Counter()
        choice_totals = defaultdict(Counter)
        for row in rows:
            queue_totals.update(row["unreviewed"])
            for kind, counts in row["position_choices"].items():
                choice_totals[kind].update(counts)
        summary[mode] = {
            "phrase": summarize([r["metrics"] for r in rows]),
            "unreviewed": dict(queue_totals),
            "position_choices": {k: dict(v) for k, v in choice_totals.items()},
            "conditional": {k: sum(r["conditional"][k] for r in rows) for k in ("correct", "matched_known")},
            "review_points": sum(r["modes"].get(mode, {}).get("review_points", 0) for r in recordings),
        }
    validate_inputs(dataset, inputs, root, dataset_hash)
    write(
        args.output / "report.json",
        {
            "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "dataset_sha256": dataset_hash,
            "inputs_sha256": inputs_hash,
            "receipt_sha256": receipts,
            "scope": "Same frozen source recordings; prior model inference and calibration; current production search.",
            "recordings": recordings,
            "summary": summary,
        },
    )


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
        "output",
    ):
        parser.add_argument("--" + field, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
