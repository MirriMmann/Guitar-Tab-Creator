"""Pinned, offline MediaPipe hand detector for full frames or pre-cropped RGB."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from .process_memory import peak_memory

PROTOCOL_PATH = Path(__file__).with_name("protocol-issue8.json")
PROTOCOL = json.loads(PROTOCOL_PATH.read_text(encoding="utf8"))
MODEL_BYTES = 7_819_105


def model_bytes(path):
    with Path(path).open("rb") as stream:
        data = stream.read(MODEL_BYTES + 1)
    if len(data) != MODEL_BYTES or hashlib.sha256(data).hexdigest() != PROTOCOL["model_sha256"]:
        raise ValueError("Hand Landmarker differs from the pinned official model")
    return data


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
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from mediapipe.tasks.python.vision import hand_landmarker
            from mediapipe.tasks.python.vision.core import image as mp_image
            from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
        except ImportError as error:
            raise RuntimeError("Missing MediaPipe Tasks runtime") from error
        if version("mediapipe") != PROTOCOL["model_version"]:
            raise ValueError("Unexpected MediaPipe version")
        self.mp = mp_image
        options = hand_landmarker.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=data, delegate=BaseOptions.Delegate.CPU),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=PROTOCOL["num_hands"],
            min_hand_detection_confidence=PROTOCOL["min_detection_confidence"],
            min_hand_presence_confidence=PROTOCOL["min_presence_confidence"],
        )
        self.detector = hand_landmarker.HandLandmarker.create_from_options(options)
        try:
            check_memory()
        except Exception:
            self.detector.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detector.close()

    def detect(self, rgb, crop, *, original=None):
        import numpy as np

        height, width = rgb.shape[:2] if original is None else original
        left, top, right, bottom = crop
        if (
            rgb.dtype != np.uint8
            or rgb.shape != ((height, width, 3) if original is None else (bottom - top, right - left, 3))
            or not 0 <= left < right <= width
            or not 0 <= top < bottom <= height
        ):
            raise ValueError("Invalid original RGB frame or ROI")
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb[top:bottom, left:right] if original is None else rgb),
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
