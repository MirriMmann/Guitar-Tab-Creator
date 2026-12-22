"""Compare classical and landmark-based visual evidence on frozen audio attacks."""

import subprocess
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from threading import Event
from time import perf_counter

from benchmarks.librosa_comparison import digest, read, write
from benchmarks.mediapipe_geometry import contact, project_recording
from benchmarks.mediapipe_runtime import PROTOCOL, PROTOCOL_PATH
from benchmarks.multimodal_evaluation import (
    ONSET_US,
    PITCH_SEMITONES,
    Dataset,
    evaluate_clip,
    match,
    summarize,
)
from benchmarks.recording_evaluation import (
    Inputs,
    extract_audio,
    neutral_state,
    partial_diagnostics,
    predictions_from,
    slice_prediction,
    validate_inputs,
)
from tab_refiner.audio import instrument_fmin
from tab_refiner.fusion import (
    AnalysisConfig,
    automatic_event_evidence,
    candidate_states,
    recording_phrase,
    search_paths,
)


def pair_set(visual):
    if (
        not visual["weight"]
        or visual.get("window") != "attack"
        or visual.get("contact", {}).get("status") != "possible"
    ):
        return set()
    return {(p["string"], p["physical_fret"]) for p in visual["contact"]["candidates"]}


def range_only(report):
    return {**report, "frames": [{**frame, "contact": contact()} for frame in report["frames"]]}


def attack_fret_pool(automatic, times, visual):
    if automatic is None or not visual["weight"] or visual.get("window") != "attack":
        return set(), None
    # Require an actual fresh sampled frame near the attack, plus continuity
    # already established by automatic_event_evidence for this interval.
    index = bisect_left(times, visual["start_us"])
    for frame in automatic["frames"][index:]:
        if frame["time_us"] >= visual["end_us"]:
            break
        if frame.get("stable_frets"):
            return {p["physical_fret"] for p in frame["stable_frets"]}, frame["time_us"]
    return set(), None


def fixed_pitch_path(
    state,
    phrase,
    features,
    automatic,
    use_compatible_tips=False,
    use_compatible_frets=False,
    protect_open=True,
):
    """Isolate fingering, keeping the actual audio-only selected pitches and attacks fixed."""
    times = [f["time_us"] for f in automatic["frames"]] if automatic is not None else []
    observations = {o["id"]: o for o in features["observations"]}
    segments = []
    for note in phrase["notes"]:
        midi = note["midi"]
        observation = {
            "midi": midi,
            "periodicity": observations[note["observation_id"]]["periodicity"],
            "alternatives": [],
        }
        group = {"base_midi": midi, "string": None, "fret": 0, "members": []}
        base_options = [
            c
            for c in candidate_states(state, group, observation, {"weight": 0.0}, pitch_costs={midi: 0.0})
            if c["kind"] == "note"
        ]
        if not base_options:
            raise ValueError("Selected audio pitch has no playable fingering")
        visual = (
            automatic_event_evidence(automatic, times, note["onset_us"], note["offset_us"])
            if automatic is not None
            else {"weight": 0.0, "reason": "No video prior"}
        )
        raw_pairs = pair_set(visual)
        # Intersect a tentative finger pool with positions of the same measured
        # pitch. Open strings remain in base_options even when a tip is nearby.
        compatible = raw_pairs & {(c["string"], c["physical_fret"]) for c in base_options if c["fret"]}
        ranked_visual = visual
        if use_compatible_tips and raw_pairs:
            ranked_visual = {**visual, "contact": {**visual["contact"], **contact(compatible)}}
        options = [
            c
            for c in candidate_states(state, group, observation, ranked_visual, pitch_costs={midi: 0.0})
            if c["kind"] == "note"
        ]
        if {(c["string"], c["fret"]) for c in options} != {(c["string"], c["fret"]) for c in base_options}:
            raise ValueError("Visual evidence removed a playable audio position")
        raw_frets, fret_time = (
            attack_fret_pool(automatic, times, visual) if use_compatible_frets else (set(), None)
        )
        fret_compatible = {
            (c["string"], c["physical_fret"])
            for c in options
            if c["fret"]
            and c["physical_fret"] in raw_frets
            and visual["min_fret"] <= c["physical_fret"] <= visual["max_fret"]
        }
        if use_compatible_frets:
            # A weak independent tie-breaker. No string is certified and no
            # playable position is removed; never double-count a tip bonus.
            singleton = (
                next(iter(fret_compatible))
                if (
                    len(fret_compatible) == 1
                    and all(c["components"]["contact"] == 0 for c in options)
                    and (not protect_open or all(c["fret"] > 0 for c in options))
                )
                else None
            )
            for candidate in options:
                candidate["components"]["fret_proximity"] = (
                    -PROTOCOL["fret_proximity_bonus"]
                    if candidate["fret"] and (candidate["string"], candidate["physical_fret"]) == singleton
                    else 0.0
                )
                candidate["cost"] = sum(candidate["components"].values())
        segments.append(
            {
                "id": note["observation_id"],
                "onset_us": note["onset_us"],
                "offset_us": note["offset_us"],
                "midi": midi,
                "visual": visual,
                "raw_pairs": sorted(raw_pairs),
                "compatible_pairs": sorted(compatible),
                "raw_frets": sorted(raw_frets),
                "fret_compatible_pairs": sorted(fret_compatible),
                "fret_evidence_time_us": fret_time,
                "candidates": options,
            }
        )
    path = search_paths(segments, Event())[0]["steps"]
    return {
        segment["id"]: {**segment, "selected": segment["candidates"][step["candidate_index"]]}
        for segment, step in zip(segments, path, strict=True)
    }


def range_annotation_counts(clips, report):
    counts = Counter()
    iou_sum = 0.0
    for clip in clips:
        for hand in clip.hands:
            if hand.visibility == "visible":
                counts["visible_labels"] += 1
            elif hand.visibility in ("absent", "occluded"):
                counts["absent_or_occluded_labels"] += 1
            if hand.min_fret is not None:
                counts["labelled_ranges"] += 1
            frame = min(report["frames"], key=lambda f: abs(f["time_us"] - hand.time_us), default=None)
            if (
                frame is None
                or abs(frame["time_us"] - hand.time_us) > PROTOCOL["annotation_frame_tolerance_us"]
            ):
                continue
            if frame["status"] != "visible_range":
                continue
            if hand.visibility == "visible":
                counts["visible_observed"] += 1
            elif hand.visibility in ("absent", "occluded"):
                counts["range_on_absent_or_occluded"] += 1
            if hand.min_fret is not None:
                counts["labelled_ranges_observed"] += 1
                low, high = frame["min_fret"], frame["max_fret"]
                overlap = max(0, min(high, hand.max_fret) - max(low, hand.min_fret) + 1)
                union = max(high, hand.max_fret) - min(low, hand.min_fret) + 1
                iou = overlap / union
                counts["range_iou_matches"] += iou >= PROTOCOL["range_iou_threshold"]
                iou_sum += iou
    return {**counts, "range_iou_sum": iou_sum}


def frame_counts(tracking, report, model=False):
    counts = Counter(frames=len(tracking), valid_geometry=sum(f["valid"] for f in tracking))
    for tracked, frame in zip(tracking, report["frames"], strict=True):
        counts["visible_ranges"] += frame["weight"] > 0
        counts["possible_contact_frames"] += frame["contact"]["status"] == "possible"
        counts["stable_fret_frames"] += bool(frame.get("stable_frets"))
        if not tracked["valid"] and (
            frame["weight"] or frame["contact"]["candidates"] or frame.get("stable_frets")
        ):
            raise ValueError("Visual evidence survived lost geometry")
        if model:
            raw = frame["raw"]
            counts["frames_with_model_hands"] += raw.get("detected_hands", 0) > 0
            counts["frames_with_unique_role"] += raw.get("role_candidates", 0) == 1
            counts["frames_with_competing_roles"] += raw.get("role_candidates", 0) > 1
            counts["raw_range_frames"] += raw["status"] == "candidate"
            counts["raw_tip_frames"] += bool(raw.get("tip_candidates"))
            counts["raw_fret_frames"] += bool(raw.get("fret_candidates"))
            if "fretting_hand" in raw:
                counts["selected_role_frames"] += 1
                counts["expected_handedness_label"] += raw["handedness"] == raw["expected_hand"]
            if raw["status"] == "unknown" and (
                frame["weight"] or frame["contact"]["candidates"] or frame.get("stable_frets")
            ):
                raise ValueError("Landmark evidence survived missing hand")
    return dict(counts)


def conditional_counts(clip, audio, paths):
    truth = [
        note
        for note in clip.notes
        if note.kind == "attack"
        and note.onset_us is not None
        and note.midi is not None
        and note.onset_uncertainty_us is not None
        and note.onset_uncertainty_us <= ONSET_US
    ]
    events = slice_prediction(clip, audio).events
    pairs = match(events, truth, lambda p, t: p.midi is not None and abs(p.midi - t.midi) <= PITCH_SEMITONES)
    result = {name: Counter() for name in paths}
    for i, j in pairs:
        event, reference = events[i], truth[j]
        if reference.string is None:
            continue
        physical = (reference.string, reference.fret + clip.capo)
        classical_choice = paths["classical"][event.id]["selected"]
        correct_classical = (classical_choice["string"], classical_choice["fret"]) == (
            reference.string,
            reference.fret,
        )
        for name, path in paths.items():
            segment = path[event.id]
            selected, visual = segment["selected"], segment["visual"]
            counts = result[name]
            correct = (selected["string"], selected["fret"]) == (reference.string, reference.fret)
            ambiguous = len(segment["candidates"]) > 1
            counts["known_matched_pairs"] += 1
            counts["correct_pairs"] += correct
            if ambiguous:
                counts["ambiguous_pairs"] += 1
                counts["correct_ambiguous_pairs"] += correct
            if name not in ("audio", "classical"):
                counts["corrected_classical_pairs"] += correct and not correct_classical
                counts["regressed_classical_pairs"] += correct_classical and not correct
            if reference.fret == 0:
                counts["open_pairs"] += 1
                counts["correct_open_pairs"] += correct
            else:
                counts["fretted_pairs"] += 1
                if visual["weight"]:
                    counts["fretted_range_available"] += 1
                    contains = visual["min_fret"] <= physical[1] <= visual["max_fret"]
                    counts["fretted_range_contains_pair"] += contains
                    if ambiguous:
                        counts["ambiguous_range_available"] += 1
                        counts["ambiguous_range_contains_pair"] += contains
                if segment["raw_pairs"]:
                    counts["fretted_tip_pool_available"] += 1
                    counts["fretted_tip_pool_contains_pair"] += physical in segment["raw_pairs"]
                if segment["raw_frets"]:
                    counts["fretted_fret_pool_available"] += 1
                    counts["fretted_fret_pool_contains_pair"] += physical[1] in segment["raw_frets"]
            fret_compatible = segment["fret_compatible_pairs"]
            if ambiguous and fret_compatible:
                counts["ambiguous_fret_compatible_pool"] += 1
                counts["ambiguous_fret_compatible_contains_pair"] += (
                    reference.fret > 0 and physical in fret_compatible
                )
                if len(fret_compatible) == 1:
                    counts["ambiguous_fret_single_correct"] += (
                        reference.fret > 0 and physical == fret_compatible[0]
                    )
                    counts["ambiguous_fret_single_conflicting"] += (
                        reference.fret == 0 or physical != fret_compatible[0]
                    )
            compatible = segment["compatible_pairs"]
            if ambiguous and compatible:
                counts["ambiguous_compatible_pool"] += 1
                counts["ambiguous_compatible_contains_pair"] += physical in compatible
                if len(compatible) == 1:
                    counts["ambiguous_single_compatible"] += 1
                    counts["ambiguous_single_correct"] += reference.fret > 0 and physical == compatible[0]
                    counts["ambiguous_single_conflicting"] += reference.fret == 0 or physical != compatible[0]
    return {name: dict(counts) for name, counts in result.items()}


def transcribe(state, features, config, cancel, duration, report=None):
    empty = {"matches": [], "alignment": {"mode": "order"}}
    fusion = {"segments": [], "automatic_hand": report} if report is not None else None
    return recording_phrase(state, features, empty, config, cancel, 0, duration, fusion)


def score_experiment(args):
    dataset_hash, inputs_hash = digest(args.dataset), digest(args.inputs)
    dataset, inputs = Dataset.model_validate(read(args.dataset)), Inputs.model_validate(read(args.inputs))
    root = args.media_root.resolve(strict=True)
    groups = validate_inputs(dataset, inputs, root, dataset_hash)
    prepared_path, inference_path = args.prepared / "prepared.json", args.inference / "inference.json"
    prepared, inference = read(prepared_path), read(inference_path)
    protocol_hash = digest(PROTOCOL_PATH)
    if (
        (prepared["dataset_sha256"], prepared["inputs_sha256"], prepared["protocol_sha256"])
        != (dataset_hash, inputs_hash, protocol_hash)
        or inference["prepared_sha256"] != digest(prepared_path)
        or inference["protocol_sha256"] != protocol_hash
        or inference["model_sha256"] != PROTOCOL["model_sha256"]
    ):
        raise ValueError("MediaPipe receipts describe different inputs")
    by_id = {r["id"]: r for r in inference["recordings"]}
    if set(by_id) != {case.id for case in inputs.cases} or set(by_id) != {
        item["id"] for item in prepared["recordings"]
    }:
        raise ValueError("Recording roster changed")
    recordings, evidence = [], []
    cancel = Event()
    for item in prepared["recordings"]:
        receipt = by_id[item["id"]]
        path = args.inference / receipt["file"]
        if digest(path) != receipt["sha256"]:
            raise ValueError("Stored landmark observations changed")
        landmarks = read(path)
        if (landmarks["id"], landmarks["source_sha256"]) != (item["id"], item["source_sha256"]):
            raise ValueError("Landmarks belong to another recording")
        clips = groups[item["source_sha256"]]
        clip = clips[0]
        state = neutral_state(clip)
        config = AnalysisConfig(fmin=instrument_fmin(clip.tuning))
        source = root / clip.source.relative_path
        features = extract_audio(source, config, clip.source.duration_us, cancel)
        audio_phrase = transcribe(state, features, config, cancel, clip.source.duration_us)
        audio = predictions_from(item["id"], clip.source, features["observations"], audio_phrase)
        reports = {"audio": None, "classical": item["classical_hand"]}
        projection_seconds = {}
        for profile in PROTOCOL["profiles"]:
            started = perf_counter()
            model_report = project_recording(item, landmarks, profile)
            projection_seconds[profile] = perf_counter() - started
            reports[f"{profile}_range"] = range_only(model_report)
            reports[f"{profile}_tips"] = model_report
        streams = {"audio": audio}
        paths = {}
        for name, report in reports.items():
            if report is not None:
                streams[name] = predictions_from(
                    item["id"],
                    clip.source,
                    features["observations"],
                    transcribe(state, features, config, cancel, clip.source.duration_us, report),
                )
            paths[name] = fixed_pitch_path(
                state, audio_phrase, features, report, use_compatible_tips=name.endswith("_tips")
            )
        for profile in PROTOCOL["profiles"]:
            for suffix, protect_open in (("frets", False), ("frets_open_aware", True)):
                paths[f"{profile}_{suffix}"] = fixed_pitch_path(
                    state,
                    audio_phrase,
                    features,
                    reports[f"{profile}_tips"],
                    use_compatible_tips=True,
                    use_compatible_frets=True,
                    protect_open=protect_open,
                )
        rows = []
        for reference in clips:
            complete = reference.annotation == "complete"
            evaluate = evaluate_clip if complete else partial_diagnostics
            rows.append(
                {
                    "id": reference.id,
                    "complete": complete,
                    "whole_phrase": {
                        name: evaluate(reference, slice_prediction(reference, predicted))
                        for name, predicted in streams.items()
                    },
                    "conditional": conditional_counts(reference, audio, paths),
                }
            )
        frame_results, annotations = {}, {}
        for name, report in reports.items():
            if name == "classical" or name.endswith("_tips"):
                frame_results[name] = frame_counts(item["frames"], report, model=name.endswith("_tips"))
                annotations[name] = range_annotation_counts(clips, report)
        recordings.append(
            {
                "id": item["id"],
                "purpose": item["purpose"],
                "instrument": clip.instrument,
                "tracking": item["tracking_summary"],
                "decoded_frames": receipt["decoded_frames"],
                "inference_seconds": receipt["seconds"],
                "total_seconds": receipt["total_seconds"],
                "projection_seconds": projection_seconds,
                "peak_working_set_bytes": receipt["peak_working_set_bytes"],
                "frames": frame_results,
                "annotations": annotations,
                "clips": rows,
            }
        )
        if args.evidence_output is not None:
            evidence.append(
                {
                    "id": item["id"],
                    "source_sha256": item["source_sha256"],
                    "tracking_fingerprint": item["tracking_fingerprint"],
                    "model_frames": {name: reports[f"{name}_tips"] for name in PROTOCOL["profiles"]},
                    "fixed_audio_paths": paths,
                }
            )
        print(
            item["id"],
            {
                name: (frame_results[name]["visible_ranges"], frame_results[name]["possible_contact_frames"])
                for name in frame_results
            },
            flush=True,
        )

    def aggregate(predicate):
        selected = [row for row in recordings if predicate(row)]
        complete = [clip for row in selected for clip in row["clips"] if clip["complete"]]
        return {
            "frames": {
                name: dict(sum((Counter(row["frames"][name]) for row in selected), Counter()))
                for name in frame_results
            },
            "annotations": {
                name: dict(sum((Counter(row["annotations"][name]) for row in selected), Counter()))
                for name in annotations
            },
            "whole_phrase": {
                name: summarize([clip["whole_phrase"][name] for clip in complete]) for name in streams
            },
            "conditional": {
                name: dict(sum((Counter(clip["conditional"][name]) for clip in complete), Counter()))
                for name in paths
            },
        }

    validate_inputs(dataset, inputs, root, dataset_hash)
    if digest(args.dataset) != dataset_hash or digest(args.inputs) != inputs_hash:
        raise ValueError("Frozen annotations changed")
    if args.evidence_output is not None:
        write(
            args.evidence_output,
            {
                "prepared_sha256": digest(prepared_path),
                "inference_sha256": digest(inference_path),
                "model_sha256": PROTOCOL["model_sha256"],
                "recordings": evidence,
            },
        )
    write(
        args.output,
        {
            "scope": "Same original-time source PTS and frozen geometry. Conditional fingering uses actual selected audio pitches only and known reference pairs for scoring. Landmark proximity is tentative; no labelled physical hand contact or independent held-out recordings.",
            "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "dataset_sha256": dataset_hash,
            "inputs_sha256": inputs_hash,
            "protocol": PROTOCOL,
            "additional_scoring": {
                "frets_open_aware": (
                    "Post-v2 exploratory conditional profile. Retain all candidates and observations, "
                    "but withhold the fret-only tie-breaker when the measured pitch has an open-string "
                    "position. A nearby finger cannot establish whether an open string is sounding."
                ),
            },
            "protocol_sha256": protocol_hash,
            "prepared_sha256": digest(prepared_path),
            "inference_sha256": digest(inference_path),
            "source_hashes": {
                name: digest(Path(__file__).with_name(name))
                for name in (
                    "mediapipe_metrics.py",
                    "mediapipe_geometry.py",
                    "mediapipe_runtime.py",
                    "mediapipe_comparison.py",
                    "mediapipe-hand.lock",
                )
            },
            "tracking_algorithm": prepared["tracking_algorithm"],
            "classical_hand_algorithm": prepared["classical_hand_algorithm"],
            "reused_tracking": prepared["reused_tracking"],
            "packages": inference["packages"],
            "setup_seconds": inference["setup_seconds"],
            "platform": inference["platform"],
            "processor": inference["processor"],
            "logical_cpus": inference["logical_cpus"],
            "recordings": recordings,
            "summary": {
                "all": aggregate(lambda r: True),
                "development": aggregate(lambda r: r["purpose"] == "development"),
                "regression": aggregate(lambda r: r["purpose"] == "regression"),
                "guitar": aggregate(lambda r: r["instrument"] == "guitar"),
                "bass": aggregate(lambda r: r["instrument"] == "bass"),
            },
        },
    )
