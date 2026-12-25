"""Bounded streaming transport for offline inference. All media decoding stays in the existing decoder."""

import json
import os
import sys
from pathlib import Path
from threading import Event, Thread

import numpy as np

from .model_worker import FRAME
from .process_io import capture_process
from .video_frames import iter_indexed_frames


def invoke(runtime, name, chunks, cancel):
    python, weights = runtime
    worker = Path(__file__).with_name("model_worker.py")
    args = [str(python), "-I", "-B", "-X", "utf8"]
    installed = python == Path(sys.executable).resolve() and weights.parent.parent.name == "optional"
    if installed:
        args.append("-S")
    args.extend([str(worker), name, str(weights)])
    errors = []
    stopped = Event()

    class Stop:
        @staticmethod
        def is_set():
            return stopped.is_set() or (cancel is not None and cancel.is_set())

    read_fd, write_fd = os.pipe()

    def feed():
        try:
            with os.fdopen(write_fd, "wb") as stream:
                for data in chunks(Stop):
                    if Stop.is_set():
                        break
                    stream.write(data)
        except BrokenPipeError:
            pass
        except Exception as error:  # noqa: BLE001 - propagate producer exceptions to the caller
            errors.append(error)

    with os.fdopen(read_fd, "rb") as source:
        writer = Thread(target=feed, daemon=True)
        writer.start()
        try:
            result = capture_process(
                args,
                input_file=source,
                cancel=cancel,
                timeout=120 if name == "audio" else 360,
                cwd=worker.parent,
                windows_commit_limit=1536 * 1024**2 if installed else None,
            )
        finally:
            stopped.set()
            source.close()
            writer.join(timeout=5)
    if errors:
        raise errors[0]
    if writer.is_alive() or result.returncode:
        raise ValueError("Сбой процесса модели " + name + " " + result.stderr.decode(errors="replace")[-160:])
    return result.stdout


def audio_inference(runtime, pcm, cancel):
    from .basic_pitch_onnx import FPS, NOTE_BINS, PROFILES, RATE, note_candidates, validate_pcm

    validate_pcm(pcm)
    data = invoke(runtime, "audio", lambda _: [pcm.astype("<f4", copy=False).tobytes()], cancel)
    values = np.frombuffer(data, dtype="<f4").reshape(2, len(pcm) * FPS // RATE, NOTE_BINS)
    if not np.isfinite(values).all():
        raise ValueError("Invalid Basic Pitch output")
    activations = {"note": values[0], "onset": values[1]}
    duration = round(len(pcm) / RATE * 1e6)
    profiles = {
        key: note_candidates(activations, duration, settings, cancel) for key, settings in PROFILES.items()
    }
    return activations, profiles


def hand_inference(runtime, source, item, cancel, progress):
    from .hand_detector import PROTOCOL

    frames = item["frames"]
    width, height = item["width"], item["height"]
    by_pts = {f["source_pts_us"]: f for f in frames}
    if (
        not frames
        or len(by_pts) != len(frames)
        or len(frames) > PROTOCOL["max_sampled_frames"]
        or min(width, height) <= 0
        or width * height > PROTOCOL["max_frame_pixels"]
        or max(by_pts) - min(by_pts) > PROTOCOL["max_source_duration_us"]
    ):
        raise ValueError("Invalid hand model input")
    selected = {t for t, f in by_pts.items() if f["valid"] and f["matrix"] is not None}
    sent = []

    def chunks(stop):
        for pts, rgb in iter_indexed_frames(
            source, item["source_start_us"], min(selected), max(selected), selected, stop
        ):
            if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
                raise ValueError("Unexpected frame size")
            left, top, right, bottom = by_pts[pts]["roi"]
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError("Invalid crop")
            yield FRAME.pack(pts, width, height, left, top, right, bottom)
            yield rgb[top:bottom, left:right].tobytes()
            sent.append(pts)
            progress("model_hand", "Анализ области грифа", len(sent), len(selected))

    received = {}
    if selected:
        raw = json.loads(invoke(runtime, "hand", chunks, cancel))
        for expected, (pts, hands) in zip(sent, raw, strict=True):
            if pts != expected or not isinstance(hands, list) or len(hands) > PROTOCOL["num_hands"]:
                raise ValueError("Invalid hand model response")
            received[pts] = hands
        if not received:
            raise ValueError("Нет декодированных кадров с действующей сеткой")
    return {
        "frames": [
            {"source_pts_us": pts, "decoded": pts in received, "hands": {"roi": received.get(pts, [])}}
            for pts in by_pts
        ]
    }
