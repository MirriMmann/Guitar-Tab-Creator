"""Reproduce a full-recording recognition baseline with frozen, private references."""

import argparse
import base64
import multiprocessing
import platform
import shutil
import subprocess
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from threading import Event
from time import perf_counter
from typing import Literal
from uuid import uuid4

import av
from pydantic import Field, model_validator

from benchmarks.multimodal_evaluation import (
    ONSET_US,
    PITCH_SEMITONES,
    Dataset,
    DurationIssue,
    PredictedClip,
    Prediction,
    Predictions,
    Source,
    digest,
    evaluate,
    match,
    read_json,
    summarize,
    verify_sources,
    write_new,
)
from benchmarks.runtime_baseline import peak_memory
from tab_refiner.alignment import ALIGNMENT_VERSION, compare_draft
from tab_refiner.audio import ALGORITHM as AUDIO_VERSION
from tab_refiner.audio import decode_pcm, extract_features, instrument_fmin
from tab_refiner.audio_draft import make_grid, render_gp
from tab_refiner.automatic_hand import ALGORITHM as HAND_VERSION
from tab_refiner.automatic_hand import analyze_hand
from tab_refiner.domain import StrictModel
from tab_refiner.fusion import ALGORITHM as FUSION_VERSION
from tab_refiner.fusion import TRANSCRIPTION_VERSION, AnalysisConfig, combine, recording_phrase
from tab_refiner.gp import import_gp
from tab_refiner.media import binaries, prepare_media, run_process
from tab_refiner.phrase_review import review_points
from tab_refiner.project import Projects
from tab_refiner.vision import ALGORITHM as TRACKING_VERSION
from tab_refiner.vision import Calibration, TrackingConfig, run_tracking, save_calibration

MODES = ("audio_observations", "audio_only", "audio_video_only", "audio_draft", "audio_video_draft")
VERSIONS = {
    "audio": AUDIO_VERSION,
    "alignment": ALIGNMENT_VERSION,
    "phrase": TRANSCRIPTION_VERSION,
    "fusion": FUSION_VERSION,
    "tracking": TRACKING_VERSION,
    "hand": HAND_VERSION,
}


class BoundFile(StrictModel):
    relative_path: str = Field(min_length=1, max_length=512)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def relative(self):
        path = PurePosixPath(self.relative_path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or ":" in self.relative_path
            or "\\" in self.relative_path
        ):
            raise ValueError("expected a relative private input path")
        return self

    def checked_path(self, root):
        path = (root / self.relative_path).resolve(strict=True)
        if not path.is_relative_to(root) or digest(path) != self.sha256:
            raise ValueError("private input changed or leaves the media root")
        return path


class RecordingInput(StrictModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    purpose: Literal["development", "regression", "held_out"]
    reference_gp: BoundFile | None = None
    draft_gp: BoundFile | None = None
    draft_track: int = Field(default=0, ge=0)
    calibrations: list[Calibration] = Field(default_factory=list, max_length=100)
    tracking_config: TrackingConfig = Field(default_factory=TrackingConfig)
    geometry_provenance: str = Field(min_length=1, max_length=1000)


class Inputs(StrictModel):
    schema_version: Literal["recognition-baseline-inputs.v1"]
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cases: list[RecordingInput] = Field(min_length=1, max_length=1000)


def validate_inputs(dataset, inputs, root, dataset_hash):
    if inputs.dataset_sha256 != dataset_hash:
        raise ValueError("input manifest belongs to another reference version")
    verify_sources(dataset, root)
    groups = defaultdict(list)
    for clip in dataset.clips:
        groups[clip.source.sha256].append(clip)
    if len({case.id for case in inputs.cases}) != len(inputs.cases) or len(inputs.cases) != len(groups):
        raise ValueError("expected one uniquely named input for every recording")
    if {case.source_sha256 for case in inputs.cases} != set(groups):
        raise ValueError("input manifest and annotated recordings disagree")
    reference_hashes = {case.reference_gp.sha256 for case in inputs.cases if case.reference_gp}
    for case in inputs.cases:
        clips = groups[case.source_sha256]
        first = clips[0]
        if any(
            (c.source, c.tuning, c.capo, c.fret_count, c.instrument, c.split)
            != (first.source, first.tuning, first.capo, first.fret_count, first.instrument, first.split)
            for c in clips
        ):
            raise ValueError("fragments of one recording need identical instrument and source settings")
        if (case.purpose == "held_out") != (first.split == "held_out"):
            raise ValueError("held-out purpose must agree with reference split")
        if case.reference_gp:
            case.reference_gp.checked_path(root)
        if case.draft_gp:
            if case.draft_gp.sha256 in reference_hashes:
                raise ValueError("a reference GP cannot be used as an inference draft")
            case.draft_gp.checked_path(root)
        if any(c.string_count != len(first.tuning) for c in case.calibrations):
            raise ValueError("calibration string count disagrees with the recording")
    return groups


@dataclass(frozen=True)
class RecordingSpec:
    source: Source
    tuning: list[int]
    capo: int
    fret_count: int


def available_modes(case):
    modes = ["audio_observations", "audio_only"]
    if case.calibrations:
        modes.append("audio_video_only")
    if case.draft_gp:
        modes.append("audio_draft")
        if case.calibrations:
            modes.append("audio_video_draft")
    return modes


def timed(function, *args):
    started = perf_counter()
    value = function(*args)
    return value, perf_counter() - started


def quiet(*_):
    pass


def neutral_state(clip):
    track = {"index": 0, "tuning": clip.tuning, "capo": clip.capo}
    return {
        "score": {"tracks": [track], "events": []},
        "selected_track": 0,
        "fret_count": clip.fret_count,
        "anchors": [],
    }


def extract_audio(source, config, duration_us, cancel):
    """Decode the first original audio stream on the same clock in every mode."""
    with av.open(str(source)) as container:
        channels = len(container.streams.audio[0].codec_context.layout.channels)
    if not 1 <= channels <= 8:
        raise ValueError("unsupported original audio channel count")
    samples = decode_pcm(source, channels, cancel, duration_seconds=duration_us / 1e6)
    return extract_features(samples, config, cancel=cancel)


def prepare_project(case, clip, source, root, work, cancel):
    """Isolated project for the draft and/or the geometry; never open a user's project."""
    if case.draft_gp:
        draft_path = case.draft_gp.checked_path(root)
        data = draft_path.read_bytes()
        score = import_gp(data)
        track_index = case.draft_track
    else:
        # Geometry needs a project and instrument, so create a one-note carrier
        # from tuning alone. No-draft transcription uses neutral_state instead.
        note = {
            "source_id": "geometry",
            "midi": clip.tuning[0] + clip.capo,
            "onset_us": 0,
            "offset_us": 250_000,
            "fingerings": [{"string": 1, "fret": 0}],
        }
        grid = make_grid([note], clip.tuning, clip.fret_count, clip.capo, 120, 0)
        rendered = render_gp(grid, include_score=True)
        data, score, track_index = base64.b64decode(rendered["data"]), rendered["score"], 0
    track = next(t for t in score["tracks"] if t["index"] == track_index)
    if (track["tuning"], track["capo"]) != (clip.tuning, clip.capo):
        raise ValueError("draft instrument does not match the frozen recording tuning/capo")
    store = Projects(work)
    state = store.create(score, data, case.id, "benchmark.gp")
    state.update(selected_track=track_index, fret_count=clip.fret_count)
    asset_id = str(uuid4())
    directory = store.directory(state["id"]) / "assets" / asset_id
    directory.mkdir()
    copied = directory / "original.mp4"
    shutil.copyfile(source, copied)
    asset = prepare_media(copied, directory, cancel, quiet)
    if asset["source_sha256"] != clip.source.sha256 or asset["duration_us"] != clip.source.duration_us:
        raise ValueError("decoded input differs from the frozen source")
    asset.update(id=asset_id, status="ready", source_file=copied.name)
    state["assets"] = [asset]
    for cal in case.calibrations:
        values = cal.model_dump()
        values.update(asset_id=asset_id, track=track_index)
        save_calibration(state, values)
    return store, state, asset


def predictions_from(case_id, source, observations, phrase=None):
    by_id = {o["id"]: o for o in observations}
    items = observations if phrase is None else phrase["notes"]
    events, issues = [], []
    for item in items:
        identity = item["id"] if phrase is None else item["observation_id"]
        onset, measured_end = item["onset_us"], min(item["offset_us"], source.duration_us)
        if not 0 <= onset < source.duration_us:
            continue
        offset = measured_end if measured_end > onset else None
        if offset is None:
            issues.append(DurationIssue(event_id=identity, onset_us=onset, measured_offset_us=measured_end))
        obs = by_id[identity]
        events.append(
            Prediction(
                id=identity,
                onset_us=onset,
                offset_us=offset,
                midi=float(item["midi"]),
                string=item.get("string"),
                fret=item.get("fret"),
                candidates=[float(n) for n in obs["alternatives"]],
            )
        )
    return PredictedClip(id=case_id, source_sha256=source.sha256, events=events, duration_issues=issues)


def pending_proposals(comparison):
    if comparison is None:
        return None
    pending = [p for p in comparison["proposals"] if p["status"] == "pending"]
    return dict(Counter(p["kind"] for p in pending))


def mode_result(case, clip, observations, phrase, seconds, comparison=None):
    points = review_points(phrase) if phrase is not None else None
    predicted = predictions_from(case.id, clip.source, observations, phrase)
    return {
        "predictions": predicted.model_dump(),
        "analysis_seconds": round(seconds, 4),
        "phrase_review_points": len(points) if points is not None else None,
        "review_reasons": dict(Counter(reason for p in points for reason in p["reasons"]))
        if points is not None
        else None,
        "pending_draft_proposals": pending_proposals(comparison),
        "excluded": dict(Counter(n["reason"] for n in phrase["excluded"])) if phrase is not None else None,
        "visible_selected_notes": sum(n["visual"]["weight"] > 0 for n in phrase["notes"])
        if phrase is not None
        else None,
    }


def run_recording(case, clip, root, work):
    cancel = Event()
    source = (root / clip.source.relative_path).resolve(strict=True)
    config = AnalysisConfig(fmin=instrument_fmin(clip.tuning))
    duration = clip.source.duration_us
    neutral = neutral_state(clip)
    empty = {"matches": [], "alignment": {"mode": "order"}}
    timings = {}
    features, timings["audio"] = timed(extract_audio, source, config, duration, cancel)
    observations = features["observations"]
    modes = {
        "audio_observations": mode_result(case, clip, observations, None, timings["audio"]),
    }

    def transcribe(state, comparison, mode, base_seconds, settings, fusion=None):
        phrase, elapsed = timed(
            recording_phrase, state, features, comparison, settings, cancel, 0, duration, fusion
        )
        modes[mode] = mode_result(
            case,
            clip,
            observations,
            phrase,
            base_seconds + elapsed,
            comparison if mode.endswith("_draft") else None,
        )

    transcribe(neutral, empty, "audio_only", timings["audio"], config)
    comparison = None
    if case.draft_gp or case.calibrations:
        (store, state, asset), timings["preparation"] = timed(
            prepare_project, case, clip, source, root, work, cancel
        )
    if case.draft_gp:
        comparison, timings["alignment"] = timed(compare_draft, state, features, config, 0, duration, cancel)
        transcribe(state, comparison, "audio_draft", timings["audio"] + timings["alignment"], config)
    video_summary = None
    if case.calibrations:
        tracking, timings["tracking"] = timed(
            run_tracking,
            store,
            state,
            asset["id"],
            case.tracking_config,
            0,
            duration,
            str(uuid4()),
            cancel,
            quiet,
        )
        automatic, timings["hand"] = timed(
            analyze_hand, store.directory(state["id"]), state, tracking, cancel, quiet
        )
        if tracking["cache_hit"] or automatic["cache_hit"]:
            raise ValueError("cold measurement unexpectedly reused a visual cache")
        video_summary = {"tracking": tracking["summary"], "hand": automatic["summary"]}
        settings = config.model_copy(update={"fusion": "auto", "tracking_id": tracking["id"]})
        video_seconds = timings["audio"] + timings["tracking"] + timings["hand"]
        transcribe(
            neutral,
            empty,
            "audio_video_only",
            video_seconds,
            settings,
            {"segments": [], "automatic_hand": automatic},
        )
        if comparison is not None:
            video_comparison = deepcopy(comparison)
            fusion, timings["fusion"] = timed(
                combine, state, features, video_comparison, settings, tracking, cancel, 0, duration, automatic
            )
            transcribe(
                state,
                video_comparison,
                "audio_video_draft",
                video_seconds + timings["alignment"] + timings["fusion"],
                settings,
                fusion,
            )
    if set(modes) != set(available_modes(case)):
        raise ValueError("an applicable recognition mode did not produce a result")
    return {
        "id": case.id,
        "purpose": case.purpose,
        "source_duration_us": duration,
        "config": config.model_dump(),
        "tracking_config": case.tracking_config.model_dump() if case.calibrations else None,
        "timings_seconds": {k: round(v, 4) for k, v in timings.items()},
        "process_peak_working_set_bytes": peak_memory(),
        "video_summary": video_summary,
        "attack_diagnostics": dict(
            Counter(item.get("reason", item["status"]) for item in features.get("attack_candidates", []))
        ),
        "modes": modes,
    }


def slice_prediction(clip, full):
    events = [
        p.model_copy(update={"offset_us": min(p.offset_us, clip.end_us) if p.offset_us is not None else None})
        for p in full.events
        if clip.start_us <= p.onset_us < clip.end_us
    ]
    identities = {p.id for p in events}
    return PredictedClip(
        id=clip.id,
        source_sha256=full.source_sha256,
        events=events,
        duration_issues=[issue for issue in full.duration_issues if issue.event_id in identities],
    )


def partial_diagnostics(clip, prediction):
    """Matching reviewed attacks only. Unknown attacks preclude precision/F1."""
    known = [
        note
        for note in clip.notes
        if note.kind == "attack"
        and note.onset_us is not None
        and note.midi is not None
        and note.onset_uncertainty_us is not None
        and note.onset_uncertainty_us <= ONSET_US
    ]
    events = prediction.events
    return {
        "id": clip.id,
        "reviewed_attacks": len(known),
        "onset_matches": len(match(events, known, lambda p, t: True)),
        "pitch_onset_matches": len(
            match(events, known, lambda p, t: p.midi is not None and abs(p.midi - t.midi) <= PITCH_SEMITONES)
        ),
        "predicted_attacks": len(events),
    }


def score_recordings(dataset, inputs, results, output):
    # All modes are scored on identical complete fragments where applicable.
    source_cases = {case.source_sha256: case for case in inputs.cases}
    reports = {}
    rows_by_mode = {}
    for mode in MODES:
        applicable = [c for c in dataset.clips if mode in available_modes(source_cases[c.source.sha256])]
        if not applicable:
            reports[mode] = {"status": "not_applicable"}
            continue
        subset = Dataset(clips=applicable)
        dataset_path = output / f"{mode}-dataset.json"
        write_new(dataset_path, subset.model_dump())
        subset_hash = digest(dataset_path)
        predictions = []
        for clip in applicable:
            case = source_cases[clip.source.sha256]
            full = PredictedClip.model_validate(results[case.id]["modes"][mode]["predictions"])
            predictions.append(slice_prediction(clip, full))
        bundle = Predictions(
            dataset_sha256=subset_hash,
            mode=mode,
            algorithm=f"{AUDIO_VERSION}/{TRANSCRIPTION_VERSION}",
            clips=predictions,
        )
        write_new(output / f"{mode}-predictions.json", bundle.model_dump())
        report = evaluate(subset, bundle, subset_hash)
        rows = report["clips"]
        rows_by_mode[mode] = rows
        case_ids = sorted({source_cases[c.source.sha256].id for c in applicable})
        purposes = {c.id: source_cases[c.source.sha256].purpose for c in applicable}
        workload = []
        for case_id in case_ids:
            result = results[case_id]
            values = result["modes"][mode]
            workload.append(
                {
                    "id": case_id,
                    "predicted_attacks": len(values["predictions"]["events"]),
                    **{key: value for key, value in values.items() if key != "predictions"},
                }
            )
        reports[mode] = {
            "status": "measured",
            "dataset_sha256": subset_hash,
            "summary": report["summary"],
            "by_purpose": {
                purpose: summarize([r for r in rows if purposes[r["id"]] == purpose])
                for purpose in ("development", "regression", "held_out")
            },
            "clips": rows,
            "partial_fragments": [
                partial_diagnostics(c, p)
                for c, p in zip(applicable, predictions, strict=True)
                if c.annotation == "partial"
            ],
            "input_diagnostics": report["input_diagnostics"],
            "workload": workload,
            "unavailable_recordings": [
                {
                    "id": c.id,
                    "reason": "no_draft" if mode.endswith("_draft") and not c.draft_gp else "no_calibration",
                }
                for c in inputs.cases
                if mode not in available_modes(c)
            ],
        }
    if rows_by_mode:
        common = set.intersection(*({row["id"] for row in rows} for rows in rows_by_mode.values()))
    else:
        common = set()
    paired = {mode: summarize([r for r in rows if r["id"] in common]) for mode, rows in rows_by_mode.items()}
    return reports, {"clip_ids": sorted(common), "modes": paired}


def environment_receipt():
    ffmpeg, _ = binaries()
    return {
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "recognition_versions": VERSIONS,
        "runner_sha256": digest(Path(__file__)),
        "audio_source_sha256": {
            name: digest(Path(__file__).resolve().parents[1] / "src" / "tab_refiner" / name)
            for name in (
                "audio.py",
                "attack_notes.py",
                "alignment.py",
                "note_gaps.py",
                "fusion.py",
                "synchronization.py",
                "audio_draft.py",
                "phrase_preview.py",
            )
        },
        "evaluator_sha256": digest(Path(__file__).with_name("multimodal_evaluation.py")),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "av", "opencv-python-headless")},
        "ffmpeg": run_process([ffmpeg, "-version"], Event()).decode(errors="replace").splitlines()[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new private output directory")
    args = parser.parse_args()
    root = args.media_root.resolve(strict=True)
    dataset = Dataset.model_validate(read_json(args.dataset))
    inputs = Inputs.model_validate(read_json(args.inputs))
    dataset_hash, inputs_hash = digest(args.dataset), digest(args.inputs)
    groups = validate_inputs(dataset, inputs, root, dataset_hash)
    receipt = environment_receipt()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    # One fresh process per recording gives a cold per-source peak, including
    # prepared media, recognition, tracking and hand analysis. Each mode's wall
    # time includes only the stages that mode needs, with shared stages measured once.
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for case in inputs.cases:
            print(f"Running {case.id}", flush=True)
            clip = groups[case.source_sha256][0]
            recording = RecordingSpec(clip.source, clip.tuning, clip.capo, clip.fret_count)
            result = pool.apply(run_recording, (case, recording, root, output / "work" / case.id))
            write_new(output / f"{case.id}-run.json", result)
            results[case.id] = result
            print(f"Completed {case.id}: {result['timings_seconds']}", flush=True)
    validate_inputs(dataset, inputs, root, dataset_hash)
    if digest(args.dataset) != dataset_hash or digest(args.inputs) != inputs_hash:
        raise ValueError("frozen evaluation inputs changed during the run")
    reports, paired = score_recordings(dataset, inputs, results, output)
    public = {
        "schema_version": "recording-recognition-baseline.v1",
        "dataset_sha256": dataset_hash,
        "inputs_sha256": inputs_hash,
        "environment": receipt,
        "recordings": len(inputs.cases),
        "fragments": len(dataset.clips),
        "complete_fragments": sum(c.annotation == "complete" for c in dataset.clips),
        "recorded_seconds": sum(clips[0].source.duration_us for clips in groups.values()) / 1e6,
        "complete_annotation_seconds": sum(
            c.end_us - c.start_us for c in dataset.clips if c.annotation == "complete"
        )
        / 1e6,
        "independent_acceptance": "not_assessed",
        "comparable_fragments_all_modes": paired,
        "modes": reports,
        "recording_costs": [
            {key: value for key, value in result.items() if key != "modes"} for result in results.values()
        ],
        "measurement_scope": {
            "runtime": "Cold stages, common audio/tracking reused; each mode includes its own applicable stages. Excludes preparation, GP import/export, browser and human review. Preparation separately measured.",
            "memory": "Peak working set of one fresh Python process per recording, all applicable modes. Excludes child decoder and Node process peaks.",
            "manual_review": "Number of pending review points/proposals in unedited output. Actual musician decisions and time remain unmeasured.",
            "no_draft": "Recording phrase with empty draft score and no reference GP. Video-only core modes use saved geometry plus automatic hand evidence.",
            "partial": "Only verified attack matches; no precision or F1 for incomplete fragments.",
        },
    }
    write_new(output / "report.json", public)
    print(
        f"Report written. {len(results)} recordings, {public['complete_fragments']} complete fragments.",
        flush=True,
    )


if __name__ == "__main__":
    main()
