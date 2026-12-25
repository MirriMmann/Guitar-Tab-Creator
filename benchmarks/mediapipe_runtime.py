"""Isolated MediaPipe Tasks inference on exact original video frames."""

import hashlib
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from threading import Event
from time import perf_counter
from urllib.request import urlopen

from benchmarks.librosa_comparison import digest, read, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tab_refiner.hand_detector import (  # noqa: F401
    MODEL_BYTES,
    PROTOCOL,
    PROTOCOL_PATH,
    HandDetector,
    check_memory,
    model_bytes,
    normalise_landmarks,
)


def fetch(args):
    with urlopen(PROTOCOL["model_url"], timeout=60) as response:
        data = response.read(MODEL_BYTES + 1)
    if len(data) != MODEL_BYTES or hashlib.sha256(data).hexdigest() != PROTOCOL["model_sha256"]:
        raise ValueError("Downloaded Hand Landmarker checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "hand_landmarker.task").write_bytes(data)


def checked_source(root, item):
    path = (root / item["relative_path"]).resolve(strict=True)
    if not path.is_relative_to(root) or digest(path) != item["source_sha256"]:
        raise ValueError("Frozen video changed or leaves the media root")
    return path


def infer(args, cancel=None, progress=None, profiles=None):
    profiles = tuple(PROTOCOL["profiles"] if profiles is None else profiles)
    if not profiles or not set(profiles) <= set(PROTOCOL["profiles"]):
        raise ValueError("Invalid MediaPipe profile")
    # The isolated interpreter imports only the dependency-light shared PTS decoder.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tab_refiner.errors import Cancelled
    from tab_refiner.video_frames import iter_indexed_frames

    cancel = cancel if cancel is not None else Event()
    if cancel.is_set():
        raise Cancelled("MediaPipe cancelled")
    prepared_path = args.prepared / "prepared.json"
    prepared = read(prepared_path)
    if prepared["protocol_sha256"] != digest(PROTOCOL_PATH):
        raise ValueError("Prepared geometry belongs to a different protocol")
    root = args.media_root.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    results = []
    with HandDetector(args.model) as detector:
        setup_seconds = perf_counter() - started
        for index, item in enumerate(prepared["recordings"]):
            frames = item["frames"]
            by_pts = {f["source_pts_us"]: f for f in frames}
            width, height = item["width"], item["height"]
            if (
                not frames
                or len(frames) != len(by_pts)
                or len(frames) > PROTOCOL["max_sampled_frames"]
                or min(width, height) <= 0
                or width * height > PROTOCOL["max_frame_pixels"]
                or max(by_pts) - min(by_pts) > PROTOCOL["max_source_duration_us"]
            ):
                raise ValueError("Oversized or invalid MediaPipe input")
            source = checked_source(root, item)
            records = {}
            seconds = {profile: 0.0 for profile in profiles}
            started = perf_counter()
            for pts, rgb in iter_indexed_frames(
                source, item["source_start_us"], min(by_pts), max(by_pts), by_pts, cancel
            ):
                frame = by_pts[pts]
                record = {"source_pts_us": pts, "decoded": rgb.shape == (height, width, 3), "hands": {}}
                if record["decoded"] and frame["valid"] and frame["matrix"] is not None:
                    for profile in profiles:
                        if cancel.is_set():
                            raise Cancelled("MediaPipe cancelled")
                        crop = (0, 0, width, height) if profile == "full" else frame["roi"]
                        tick = perf_counter()
                        record["hands"][profile] = detector.detect(rgb, crop)
                        seconds[profile] += perf_counter() - tick
                        check_memory()
                records[pts] = record
                check_memory()
                if progress is not None:
                    progress(item["id"], pts, len(records))
                if cancel.is_set():
                    raise Cancelled("MediaPipe cancelled")
            checked_source(root, item)
            ordered = [
                records.get(
                    f["source_pts_us"], {"source_pts_us": f["source_pts_us"], "decoded": False, "hands": {}}
                )
                for f in frames
            ]
            filename = f"landmarks-{index:02d}.json"
            path = args.output / filename
            if cancel.is_set():
                raise Cancelled("MediaPipe cancelled")
            write(path, {"id": item["id"], "source_sha256": item["source_sha256"], "frames": ordered})
            results.append(
                {
                    "id": item["id"],
                    "source_sha256": item["source_sha256"],
                    "file": filename,
                    "sha256": digest(path),
                    "decoded_frames": sum(f["decoded"] for f in ordered),
                    "seconds": seconds,
                    "total_seconds": perf_counter() - started,
                    "peak_working_set_bytes": check_memory(),
                }
            )
            print(
                item["id"],
                "decoded",
                results[-1]["decoded_frames"],
                "inference seconds",
                {k: round(v, 2) for k, v in seconds.items()},
                flush=True,
            )
    if cancel.is_set():
        raise Cancelled("MediaPipe cancelled")
    write(
        args.output / "inference.json",
        {
            "prepared_sha256": digest(prepared_path),
            "protocol_sha256": digest(PROTOCOL_PATH),
            "model_sha256": PROTOCOL["model_sha256"],
            "packages": {
                name: version(name) for name in ("mediapipe", "opencv-contrib-python", "numpy", "av")
            },
            "setup_seconds": setup_seconds,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "recordings": results,
        },
    )
