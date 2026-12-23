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
from benchmarks.process_memory import peak_memory

PROTOCOL_PATH = Path(__file__).with_name("protocol-issue8.json")
PROTOCOL = read(PROTOCOL_PATH)
MODEL_BYTES = 7_819_105


def model_bytes(path):
    with Path(path).open("rb") as stream:
        data = stream.read(MODEL_BYTES + 1)
    if len(data) != MODEL_BYTES or hashlib.sha256(data).hexdigest() != PROTOCOL["model_sha256"]:
        raise ValueError("Hand Landmarker differs from the pinned official model")
    return data


def fetch(args):
    with urlopen(PROTOCOL["model_url"], timeout=60) as response:
        data = response.read(MODEL_BYTES + 1)
    if len(data) != MODEL_BYTES or hashlib.sha256(data).hexdigest() != PROTOCOL["model_sha256"]:
        raise ValueError("Downloaded Hand Landmarker checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "hand_landmarker.task").write_bytes(data)


def check_memory():
    peak = peak_memory()
    if peak > PROTOCOL["memory_budget_bytes"]:
        raise MemoryError("MediaPipe experiment exceeded its process working-set budget")
    return peak


def normalise_landmarks(landmarks, crop, width, height):
    """Map crop-normalised MediaPipe output to the original image coordinate system."""
    import numpy as np

    left, top, right, bottom = crop
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (21, 2) or not np.isfinite(points).all():
        raise ValueError("Invalid MediaPipe landmarks")
    in_input = np.all((points >= 0) & (points <= 1), axis=1)
    original = (points * [right - left, bottom - top] + [left, top]) / [width, height]
    return original.tolist(), in_input.tolist()


class HandDetector:
    def __init__(self, model):
        data = model_bytes(model)
        try:
            import cv2
            import mediapipe as mp
        except ImportError as error:
            raise RuntimeError("Install the separate MediaPipe benchmark environment") from error
        if version("mediapipe") != PROTOCOL["model_version"]:
            raise ValueError("Unexpected MediaPipe version")
        cv2.setNumThreads(1)
        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=data, delegate=mp.tasks.BaseOptions.Delegate.CPU
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=PROTOCOL["num_hands"],
            min_hand_detection_confidence=PROTOCOL["min_detection_confidence"],
            min_hand_presence_confidence=PROTOCOL["min_presence_confidence"],
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        try:
            check_memory()
        except Exception:
            self.detector.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detector.close()

    def detect(self, rgb, crop):
        import numpy as np

        height, width = rgb.shape[:2]
        left, top, right, bottom = crop
        if (
            rgb.dtype != np.uint8
            or rgb.shape != (height, width, 3)
            or not 0 <= left < right <= width
            or not 0 <= top < bottom <= height
        ):
            raise ValueError("Invalid original RGB frame or ROI")
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb[top:bottom, left:right]),
        )
        result = self.detector.detect(image)
        hands = []
        for points, handedness in zip(result.hand_landmarks, result.handedness, strict=True):
            xy, in_input = normalise_landmarks([(p.x, p.y) for p in points], crop, width, height)
            category = handedness[0] if handedness else None
            score = float(category.score) if category else 0.0
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid MediaPipe handedness score")
            hands.append(
                {
                    "points": xy,
                    "in_input": in_input,
                    "label": category.category_name if category else "unknown",
                    "label_score": score,
                }
            )
        if len(hands) > PROTOCOL["num_hands"]:
            raise ValueError("Unexpected number of MediaPipe hands")
        return hands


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
