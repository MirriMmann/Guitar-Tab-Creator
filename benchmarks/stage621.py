"""Compare audio, phrase search and video on copied prepared projects.

Use the same reviewed fragments for every prediction mode. Timings are wall-clock
measurements in this process, with no browser or human review in the interval.
"""

import argparse
import platform
import shutil
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from threading import Event
from time import perf_counter
from uuid import uuid4

from benchmarks.multimodal_evaluation import (
    PITCH_SEMITONES,
    Dataset,
    DurationIssue,
    PredictedClip,
    Prediction,
    Predictions,
    digest,
    evaluate,
    match,
    read_json,
    verify_sources,
    write_new,
)
from tab_refiner.alignment import ALIGNMENT_VERSION
from tab_refiner.analysis import run_analysis
from tab_refiner.audio import ALGORITHM as AUDIO_VERSION
from tab_refiner.automatic_hand import ALGORITHM as HAND_VERSION
from tab_refiner.fusion import ALGORITHM as FUSION_VERSION
from tab_refiner.fusion import AnalysisConfig, combine
from tab_refiner.project import Projects
from tab_refiner.vision import TrackingConfig, run_tracking

MODES = ("audio_draft", "phrase_without_video", "audio_video_draft")


def quiet_progress(*_):
    pass


def timed(method, *args):
    start = perf_counter()
    value = method(*args)
    return value, round(perf_counter() - start, 4)


def observation_prediction(clip, event, observation, candidate=None):
    if candidate is not None and candidate["kind"] != "note":
        return None
    if not clip.start_us <= event["onset_us"] < clip.end_us:
        return None
    onset = event["onset_us"]
    offset = event["offset_us"]
    return Prediction(
        id=event["event_id"],
        onset_us=onset,
        offset_us=offset if onset < offset <= clip.end_us else None,
        midi=float(candidate["midi"] if candidate is not None else event["midi"]),
        string=candidate["string"] if candidate is not None else None,
        fret=candidate["fret"] if candidate is not None else None,
        candidates=[float(m) for m in observation["alternatives"]],
    )


def predictions_for(clip, result, fusion=None):
    observations = {o["id"]: o for o in result["features"]["observations"]}
    chosen = (
        {
            s["event_id"]: s["candidates"][step["candidate_index"]]
            for s, step in zip(fusion["segments"], fusion["paths"][0]["steps"], strict=True)
        }
        if fusion is not None and fusion["paths"]
        else {}
    )
    events, issues = [], []
    for event in result["matches"]:
        if fusion is not None and event["event_id"] not in chosen:
            continue
        prediction = observation_prediction(
            clip, event, observations[event["observation_ids"][0]], chosen.get(event["event_id"])
        )
        if prediction is not None:
            events.append(prediction)
            if event["offset_us"] <= event["onset_us"]:
                issues.append(
                    DurationIssue(
                        event_id=prediction.id,
                        onset_us=prediction.onset_us,
                        measured_offset_us=event["offset_us"],
                    )
                )
    return PredictedClip(id=clip.id, source_sha256=clip.source.sha256, events=events, duration_issues=issues)


def exact_pairs(clip, predicted):
    known = [t for t in clip.notes if t.kind == "attack" and t.string is not None]
    pairs = match(
        predicted.events,
        known,
        lambda p, t: abs(p.midi - t.midi) <= PITCH_SEMITONES and (p.string, p.fret) == (t.string, t.fret),
    )
    return {"matched": len(pairs), "references": len(known)}


def review_attempts(state, result, targets):
    selected = [e for e in state["score"]["events"] if e["track"] == state["selected_track"]]
    known = {state["event_ids"][selected[t["index"]]["address"]]: t for t in targets}
    change_kinds = {"pitch", "fingering"}
    proposals = {p["event_id"]: p for p in result["proposals"] if p["kind"] in change_kinds}
    available = sum(
        any(
            (c["string"], c["fret"], c["midi"]) == (t["string"], t["fret"], t["base_midi"])
            for c in proposals[event]["alternatives"]
        )
        for event, t in known.items()
        if event in proposals
        and (proposals[event]["actionable"] or proposals[event].get("manual_reviewable"))
    )
    strong = Counter(correct=0, wrong=0, unverified=0)
    for event, p in proposals.items():
        if p["kind"] != "pitch" or not p["actionable"] or p["pitch_status"] != "strong_audio":
            continue
        target = known.get(event)
        if target is None:
            strong["unverified"] += 1
        else:
            strong["correct" if p["target_midi"] == target["base_midi"] else "wrong"] += 1
    pending = [p for p in result["proposals"] if p["status"] == "pending"]
    return {
        "reference_positions": len(known),
        "reference_option_available_for_review": available,
        "actionable_strong_audio_pitch_on_reference_positions": dict(strong),
        "pending_cards_total": len(pending),
        "pending_excluding_background": sum(
            p.get("gap", {}).get("status") not in {"uncertain_audio", "outside_alignment"} for p in pending
        ),
        "pending_by_kind": dict(Counter(p["kind"] for p in pending)),
    }


def pitch_review_contract(result):
    return {
        p["event_id"]: (
            p["target_midi"],
            p["pitch_status"],
            p["actionable"],
            p.get("manual_reviewable", False),
            {
                (c["string"], c["fret"], c["midi"], c.get("requires_pitch_confirmation", False))
                for c in p["alternatives"]
            },
        )
        for p in result["proposals"]
        if p["kind"] == "pitch"
    }


def analyze_case(clip, source_dir, copied_store, targets, warm_repeats):
    saved_tracks = [read_json(path) for path in (source_dir / "vision-tracks").glob("*.json")]
    previous = max(saved_tracks, key=lambda r: (r["created_at"], r["id"]))
    directory = copied_store.root / source_dir.name
    shutil.copytree(
        source_dir,
        directory,
        ignore=shutil.ignore_patterns("analyses", "analysis-cache", "auto-hand-cache", "vision-cache"),
    )
    state = copied_store.get(directory.name)
    asset = next(a for a in state["assets"] if a["source_sha256"] == clip.source.sha256)
    video = next(a for a in state["assets"] if a["id"] == previous["asset_id"])
    duration = asset["duration_us"]
    cancel = Event()

    def analyze(config):
        return timed(
            run_analysis,
            copied_store,
            state,
            asset["id"],
            config,
            0,
            duration,
            str(uuid4()),
            cancel,
            quiet_progress,
        )

    audio_config = AnalysisConfig()
    audio, audio_cold = analyze(audio_config)
    assert not audio["features"]["cache_hit"]
    tracking, track_cold = timed(
        run_tracking,
        copied_store,
        state,
        video["id"],
        TrackingConfig.model_validate(previous["config"]),
        0,
        duration,
        str(uuid4()),
        cancel,
        quiet_progress,
    )
    assert not tracking["cache_hit"]
    video_config = AnalysisConfig(fusion="auto", tracking_id=tracking["id"])
    multimodal, auto_first = analyze(video_config)
    assert multimodal["features"]["cache_hit"] and not multimodal["fusion"]["automatic_hand"]["cache_hit"]
    assert multimodal["matches"] == audio["matches"]
    assert pitch_review_contract(multimodal) == pitch_review_contract(audio)
    assert not any(p["kind"] == "fingering" and p["actionable"] for p in multimodal["proposals"])
    warm_audio, warm_video = [], []
    for _ in range(warm_repeats):
        a, elapsed = analyze(audio_config)
        assert a["features"]["cache_hit"]
        warm_audio.append(elapsed)
        v, elapsed = analyze(video_config)
        assert v["features"]["cache_hit"] and v["fusion"]["automatic_hand"]["cache_hit"]
        warm_video.append(elapsed)

    # Isolate the contribution of visible position, using the very same
    # sequence search and audio alignment. This is not a separate UI mode.
    without_video = combine(
        state,
        audio["features"],
        deepcopy(audio),
        video_config,
        tracking,
        cancel,
        0,
        duration,
        automatic={"frames": []},
    )
    clips = {
        "audio_draft": predictions_for(clip, audio),
        "phrase_without_video": predictions_for(clip, audio, without_video),
        "audio_video_draft": predictions_for(clip, multimodal, multimodal["fusion"]),
    }
    assert copied_store.get(directory.name) == state
    original = directory / "assets" / asset["id"] / asset["source_file"]
    assert digest(original) == clip.source.sha256
    row = {
        "id": clip.id,
        "duration_s": duration / 1e6,
        "dimensions": [video["width"], video["height"]],
        "tracking": {
            "sample_fps": tracking["config"]["sample_fps"],
            "source_frames": tracking["summary"]["source_frames_in_range"],
            "sampled_frames": tracking["summary"]["frames"],
            "valid_frames": tracking["summary"]["valid_frames"],
            "matched_attacks_with_hand_range": multimodal["fusion"]["visual_segments"],
            "contact_candidate_frames": multimodal["fusion"]["automatic_hand"]["summary"][
                "contact_possible_frames"
            ],
        },
        "timings_s": {
            "first_audio_draft": audio_cold,
            "first_tracking_from_existing_keys": track_cold,
            "first_auto_with_cached_audio": auto_first,
            "warm_audio_draft": warm_audio,
            "warm_audio_video_draft": warm_video,
            "warm_audio_draft_median": median(warm_audio),
            "warm_audio_video_draft_median": median(warm_video),
        },
        "exact_pitch_onset_string_fret": {
            mode: exact_pairs(clip, clips[mode]) for mode in MODES if mode != "audio_draft"
        },
        "review_load": {
            "audio_draft": review_attempts(state, audio, targets),
            "audio_video_draft": review_attempts(state, multimodal, targets),
        },
    }
    return clips, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--media-root", required=True, type=Path)
    parser.add_argument("--prepared-projects", required=True, type=Path)
    parser.add_argument("--project-index", required=True, type=Path)
    parser.add_argument("--review-targets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warm-repeats", type=int, choices=range(1, 6), default=3)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset_sha = digest(args.dataset)
    dataset = Dataset.model_validate(read_json(args.dataset))
    verify_sources(dataset, args.media_root)
    index = read_json(args.project_index)
    targets = {row["name"]: row for row in read_json(args.review_targets)}
    source_store = Projects(args.prepared_projects.resolve(strict=True))
    work = Path(mkdtemp(prefix="prepared-copies-", dir=args.output.parent))
    videos = {mode: [] for mode in MODES}
    cases = []
    for i, clip in enumerate(dataset.clips):
        copied_store = Projects(work / f"case-{i}")
        source_dir = source_store.directory(index[clip.id])
        reference = targets[clip.id]
        if digest(source_dir / "original.gp") != reference["hashes"]["draft"]:
            raise ValueError(f"Prepared draft differs from reference-assisted inputs for {clip.id}")
        print(f"{clip.id}: measuring prepared project", flush=True)
        clips, row = analyze_case(clip, source_dir, copied_store, reference["targets"], args.warm_repeats)
        for mode in MODES:
            videos[mode].append(clips[mode])
        cases.append(row)
        print(clip.id, row["timings_s"], flush=True)

    summaries = {}
    for mode in MODES:
        model = Predictions(
            dataset_sha256=dataset_sha,
            mode="audio_video_draft" if mode == "audio_video_draft" else "audio_draft",
            algorithm=ALIGNMENT_VERSION if mode == "audio_draft" else FUSION_VERSION,
            clips=videos[mode],
        )
        summaries[mode] = evaluate(dataset, model, dataset_sha)
    verify_sources(dataset, args.media_root)
    write_new(
        args.output,
        {
            "dataset_sha256": dataset_sha,
            "scope": "development paired replay with identical drafts and references; human review not timed",
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "runtime": platform.python_version(),
            "versions": {
                "audio": AUDIO_VERSION,
                "alignment": ALIGNMENT_VERSION,
                "fusion": FUSION_VERSION,
                "automatic_hand": HAND_VERSION,
            },
            "cases": cases,
            "evaluation": summaries,
        },
    )


if __name__ == "__main__":
    main()
