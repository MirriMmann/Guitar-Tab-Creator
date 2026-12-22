"""Prepare and compare the local Hand Landmarker experiment (Issue #8)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from threading import Event
from uuid import uuid4

from benchmarks.librosa_comparison import digest, read, write
from benchmarks.mediapipe_runtime import PROTOCOL, PROTOCOL_PATH, fetch, infer


def frozen_tracking(case, clip, run):
    """Read the matching isolated Issue #6 tracking and hand cache, without modifying it."""
    from tab_refiner.automatic_hand import ALGORITHM as HAND_ALGORITHM
    from tab_refiner.automatic_hand import valid_cache
    from tab_refiner.vision import ALGORITHM as TRACKING_ALGORITHM
    from tab_refiner.vision import vision_fingerprint

    paths = list((run / "work" / case.id).glob("*/vision-tracks/*.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one frozen tracking for {case.id}")
    path = paths[0]
    tracking = read(path)
    asset_id = tracking["asset_id"]
    track_index = case.draft_track if case.draft_gp else 0
    calibrations = sorted(
        ({**cal.model_dump(), "asset_id": asset_id, "track": track_index} for cal in case.calibrations),
        key=lambda cal: cal["source_pts_us"],
    )
    asset = {
        "id": asset_id,
        "status": "ready",
        "has_video": True,
        "source_sha256": clip.source.sha256,
        "offset_us": 0,
        "scale": 1.0,
    }
    state = {
        "selected_track": track_index,
        "fret_count": clip.fret_count,
        "score": {"tracks": [{"index": track_index, "tuning": clip.tuning}]},
        "assets": [asset],
        "vision": {"calibrations": calibrations},
    }
    if (
        tracking["algorithm"] != TRACKING_ALGORITHM
        or tracking["source_sha256"] != clip.source.sha256
        or tracking["range"] != {"start_us": 0, "end_us": clip.source.duration_us}
        or tracking["config"] != case.tracking_config.model_dump()
        or tracking["calibrations"] != calibrations
        or tracking["input_fingerprint"] != vision_fingerprint(state, asset_id)
    ):
        raise ValueError(f"Frozen tracking differs from current geometry inputs: {case.id}")
    directory = path.parent.parent / "assets" / asset_id
    copied = directory / "original.mp4"
    if digest(copied) != clip.source.sha256:
        raise ValueError("Frozen tracking source changed")
    inputs = {
        "algorithm": HAND_ALGORITHM,
        "source_sha256": tracking["source_sha256"],
        "frames": tracking["frames"],
        "calibrations": tracking["calibrations"],
    }
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    automatic = read(directory / "auto-hand-cache" / f"{key}.json")
    if not valid_cache(automatic, key, tracking["frames"]):
        raise ValueError(f"Classical hand cache differs from frozen tracking: {case.id}")
    receipt = read(run / f"{case.id}-run.json")["video_summary"]
    if receipt["tracking"] != tracking["summary"] or receipt["hand"] != automatic["summary"]:
        raise ValueError("Frozen result summaries changed")
    return tracking, automatic, digest(path)


def fresh_tracking(case, clip, root, output, cancel):
    from benchmarks.recording_evaluation import prepare_project, quiet
    from tab_refiner.automatic_hand import analyze_hand
    from tab_refiner.vision import run_tracking, tracking_path

    store, state, asset = prepare_project(case, clip, root / clip.source.relative_path, root, output, cancel)
    tracking = run_tracking(
        store,
        state,
        asset["id"],
        case.tracking_config,
        0,
        clip.source.duration_us,
        str(uuid4()),
        cancel,
        quiet,
    )
    directory = store.directory(state["id"])
    automatic = analyze_hand(directory, state, tracking, cancel, quiet)
    return tracking, automatic, digest(tracking_path(directory, tracking["id"]))


def video_metadata(source, cancel):
    from tab_refiner.media import binaries, run_process

    _, ffprobe = binaries()
    metadata = json.loads(
        run_process(
            [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(source)], cancel, 20
        )
    )
    stream = next(s for s in metadata["streams"] if s["codec_type"] == "video")
    return {
        "width": stream["width"],
        "height": stream["height"],
        "source_start_us": round(float(metadata["format"].get("start_time", 0)) * 1e6),
        "duration_us": round(float(metadata["format"]["duration"]) * 1e6),
    }


def prepare(args):
    from benchmarks.mediapipe_geometry import NeckProjection
    from benchmarks.multimodal_evaluation import Dataset
    from benchmarks.recording_evaluation import Inputs, validate_inputs
    from tab_refiner.automatic_hand import ALGORITHM as HAND_ALGORITHM
    from tab_refiner.vision import ALGORITHM as TRACKING_ALGORITHM
    from tab_refiner.vision import Calibration, fit_geometry

    dataset_hash, inputs_hash = digest(args.dataset), digest(args.inputs)
    dataset = Dataset.model_validate(read(args.dataset))
    inputs = Inputs.model_validate(read(args.inputs))
    root = args.media_root.resolve(strict=True)
    groups = validate_inputs(dataset, inputs, root, dataset_hash)
    tracking_run = args.tracking_run
    if tracking_run is not None:
        previous = read(tracking_run / "report.json")
        versions = previous["environment"]["recognition_versions"]
        if (
            (previous["dataset_sha256"], previous["inputs_sha256"]) != (dataset_hash, inputs_hash)
            or versions["tracking"] != TRACKING_ALGORITHM
            or versions["hand"] != HAND_ALGORITHM
        ):
            raise ValueError("Previous run differs from frozen inputs or current classical detectors")
    args.output.mkdir(parents=True, exist_ok=False)
    recordings = []
    cancel = Event()
    for case in inputs.cases:
        clip = groups[case.source_sha256][0]
        if not case.calibrations or clip.source.duration_us > PROTOCOL["max_source_duration_us"]:
            raise ValueError("This experiment needs calibrated videos up to 120 seconds")
        metadata = video_metadata(root / clip.source.relative_path, cancel)
        if (
            metadata["duration_us"] != clip.source.duration_us
            or metadata["width"] * metadata["height"] > PROTOCOL["max_frame_pixels"]
        ):
            raise ValueError("Video duration or resolution differs from the experiment input")
        tracking, automatic, tracking_sha = (
            frozen_tracking(case, clip, tracking_run)
            if tracking_run is not None
            else fresh_tracking(case, clip, root, args.output / "work" / case.id, cancel)
        )
        width, height = metadata["width"], metadata["height"]
        tracking_width = min(width, case.tracking_config.max_width)
        tracking_height = max(2, round(height * tracking_width / width))
        ratio = width / tracking_width
        keys = {c["id"]: c for c in tracking["calibrations"]}
        calibration_errors = {}
        for identity, cal in keys.items():
            quality = fit_geometry(
                Calibration.model_validate(cal), tracking_width, tracking_height, clip.fret_count
            )
            if not quality["valid"]:
                raise ValueError("Frozen calibration is invalid")
            calibration_errors[identity] = max(
                quality["fit_rms_px"], max(quality["check_errors_px"], default=0.0)
            )
        frames = []
        for f in tracking["frames"]:
            frame = {
                key: f.get(key)
                for key in (
                    "source_pts_us",
                    "time_us",
                    "valid_until_us",
                    "valid",
                    "matrix",
                    "calibration_id",
                    "plane_taper",
                    "reprojection_px",
                )
            }
            if frame["time_us"] != frame["source_pts_us"]:
                raise ValueError("Expected original-time tracking in the frozen benchmark")
            if frame["valid"] and frame["matrix"] is not None:
                frame["geometry_error_px"] = max(
                    PROTOCOL["geometry_error_floor_px"],
                    ratio * (calibration_errors[frame["calibration_id"]] + frame["reprojection_px"]),
                )
                projection = NeckProjection(frame, keys[frame["calibration_id"]], width, height)
                frame["roi"] = projection.roi()
            frames.append(frame)
        recordings.append(
            {
                "id": case.id,
                "purpose": case.purpose,
                "source_sha256": clip.source.sha256,
                "relative_path": clip.source.relative_path,
                **metadata,
                "tuning": clip.tuning,
                "capo": clip.capo,
                "fret_count": clip.fret_count,
                "frames": frames,
                "calibrations": tracking["calibrations"],
                "classical_hand": automatic,
                "tracking_sha256": tracking_sha,
                "tracking_fingerprint": tracking["input_fingerprint"],
                "tracking_summary": tracking["summary"],
                "classical_cache_key": automatic["cache_key"],
            }
        )
        print(
            case.id,
            len(frames),
            "tracked frames",
            automatic["summary"]["visible_frames"],
            "classical hand frames",
            flush=True,
        )
    validate_inputs(dataset, inputs, root, dataset_hash)
    if digest(args.dataset) != dataset_hash or digest(args.inputs) != inputs_hash:
        raise ValueError("Frozen evaluation corpus changed")
    write(
        args.output / "prepared.json",
        {
            "dataset_sha256": dataset_hash,
            "inputs_sha256": inputs_hash,
            "protocol_sha256": digest(PROTOCOL_PATH),
            "tracking_algorithm": TRACKING_ALGORITHM,
            "classical_hand_algorithm": HAND_ALGORITHM,
            "reused_tracking": tracking_run is not None,
            "recordings": recordings,
        },
    )


def score(args):
    from benchmarks.mediapipe_metrics import score_experiment

    score_experiment(args)


def main():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    actions = {"fetch": fetch, "prepare": prepare, "infer": infer, "score": score}
    for name, fields in (
        ("fetch", ()),
        ("prepare", ("dataset", "inputs", "media-root")),
        ("infer", ("prepared", "media-root", "model")),
        ("score", ("dataset", "inputs", "media-root", "prepared", "inference")),
    ):
        command = commands.add_parser(name)
        for field in (*fields, "output"):
            command.add_argument("--" + field, type=Path, required=True)
        if name == "prepare":
            command.add_argument(
                "--tracking-run", type=Path, help="Reuse a validated isolated recognition benchmark run"
            )
        if name == "score":
            command.add_argument(
                "--evidence-output", type=Path, help="Private per-frame and per-attack candidates"
            )
        command.set_defaults(action=actions[name])
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
