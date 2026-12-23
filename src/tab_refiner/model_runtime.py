"""Opt-in local model adapters, with the established classical path as fallback."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from scipy.signal import resample_poly

from .audio import check_cancel, decode_pcm
from .gp import ROOT
from .media import Cancelled, run_process
from .vision import Calibration, fit_geometry

AUDIO_MODEL_SHA = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
HAND_MODEL_SHA = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
AUDIO_MODEL_VERSION = "basic-pitch-0.4.0"
HAND_MODEL_VERSION = "mediapipe-hand-0.10.32"
MODEL_EVIDENCE_VERSION = "local-model-evidence-9.2"
HAND_PROFILE = "roi"


def model_manifest():
    path = Path(os.environ.get("TAB_REFINER_MODELS_CONFIG", ROOT / ".local" / "local-models.json"))
    try:
        value = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(value, dict):
            return {}
        return value
    except (OSError, ValueError):
        return {}


def configured_model(name):
    config = model_manifest().get(name, {})
    if not isinstance(config, dict):
        return None
    try:
        python, weights = ((ROOT / Path(config[key])).resolve(strict=True) for key in ("python", "weights"))
        if not python.is_file() or not weights.is_file():
            return None
    except (KeyError, OSError, TypeError):
        return None
    if not (ROOT / "benchmarks" / "local_inference.py").is_file():
        return None
    return python, weights


def model_availability():
    return {name: configured_model(name) is not None for name in ("audio", "hand")}


def missing(name):
    return {"status": "unavailable", "reason": f"Локальная модель {name} не настроена"}


def model_error(name, error):
    return {"status": "unavailable", "reason": f"Локальная модель {name} недоступна: {str(error)[:240]}"}


def digest_file(path, cancel):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            check_cancel(cancel)
            result.update(chunk)
    return result.hexdigest()


def cache_key(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cached_report(path, identity, model_sha, collections):
    from .cache import read_cache

    result = read_cache(
        path, {"status", "cache_key", "algorithm", "model_sha256", *collections}, list_fields=collections
    )
    if (
        result is not None
        and result["cache_key"] == identity
        and result["algorithm"] == MODEL_EVIDENCE_VERSION
        and result["model_sha256"] == model_sha
        and result["status"] == "ready"
    ):
        return {**result, "cache_hit": True}
    return None


def save_report(path, result, cancel):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4()}.tmp")
    try:
        temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
        check_cancel(cancel)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def audio_model(samples, features, cancel, progress, *, time_scale=1.0, pitch_scale=1.0):
    """Use the same chosen channel and normalization as the classical engine."""
    runtime = configured_model("audio")
    if runtime is None:
        return missing("Basic Pitch")
    python, weights = runtime
    try:
        if digest_file(weights, cancel) != AUDIO_MODEL_SHA:
            raise ValueError("Контрольная сумма весов Basic Pitch не совпадает")
        channel = features["channel"]["selected"]
        mono = (
            samples
            if samples.ndim == 1
            else samples.mean(axis=1)
            if channel == "sum"
            else samples[:, channel]
        )
        pre = features["preprocess"]
        pcm = resample_poly((mono - pre["dc"]) * pre["gain"], 1, 2).astype(np.float32)
        progress("model_audio", "Локальная модель анализирует звук", 0, None)
        with TemporaryDirectory(prefix="gtr-audio-model-") as temporary:
            folder = Path(temporary)
            np.save(folder / "pcm.npy", pcm, allow_pickle=False)
            run_process(
                [
                    str(python),
                    str(ROOT / "benchmarks" / "local_inference.py"),
                    "--pcm",
                    str(folder / "pcm.npy"),
                    "--model",
                    str(weights),
                    "--output",
                    str(folder),
                ],
                cancel,
                timeout=120,
            )
            receipt = json.loads((folder / "result.json").read_text(encoding="utf8"))
            if receipt["model_sha256"] != AUDIO_MODEL_SHA:
                raise ValueError("Повреждён результат модели Basic Pitch")
            from .model_audio import summarize_model

            with np.load(folder / "activations.npz", allow_pickle=False) as arrays:
                result = summarize_model(
                    pcm,
                    dict(arrays),
                    receipt["profiles"],
                    features,
                    time_scale=time_scale,
                    pitch_scale=pitch_scale,
                    cancel=cancel,
                )
        return {
            **result,
            "status": "ready",
            "model": AUDIO_MODEL_VERSION,
            "model_sha256": AUDIO_MODEL_SHA,
            "algorithm": MODEL_EVIDENCE_VERSION,
            "cache_hit": False,
        }
    except Cancelled:
        raise
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
        return model_error("Basic Pitch", error)


def asset_audio_model(source, asset, features, config, start_us, end_us, cancel, progress):
    if configured_model("audio") is None:
        return missing("Basic Pitch")
    scale, offset = asset["scale"], asset["offset_us"]
    source_start = max(0.0, (start_us - offset) / scale / 1e6)
    source_end = min(asset["duration_us"] / 1e6, (end_us - offset) / scale / 1e6)
    pitch_scale = 1 / scale if config.speed_pitch == "changed" else 1.0
    key = cache_key(MODEL_EVIDENCE_VERSION, AUDIO_MODEL_SHA, features["cache_key"])
    path = source.parent / "model-evidence-cache" / f"audio-{key}.json"
    result = cached_report(path, key, AUDIO_MODEL_SHA, ("events", "attacks"))
    if result is not None:
        return result
    try:
        if digest_file(source, cancel) != asset["source_sha256"]:
            raise ValueError("Исходный звук изменился")
        samples = decode_pcm(
            source,
            asset["channels"],
            cancel,
            duration_seconds=source_end - source_start,
            start_seconds=source_start,
        )
        if digest_file(source, cancel) != asset["source_sha256"]:
            raise ValueError("Исходный звук изменился во время подготовки модели")
    except Cancelled:
        raise
    except (ValueError, OSError) as error:
        return model_error("Basic Pitch", error)
    result = audio_model(samples, features, cancel, progress, time_scale=scale, pitch_scale=pitch_scale)
    if result["status"] == "ready":
        result["cache_key"] = key
        save_report(path, result, cancel)
    return result


def hand_model(directory, state, tracking, cancel, progress):
    runtime = configured_model("hand")
    if runtime is None:
        return missing("MediaPipe")
    python, weights = runtime
    try:
        from benchmarks.mediapipe_geometry import NeckProjection, project_recording
        from benchmarks.mediapipe_runtime import PROTOCOL, PROTOCOL_PATH

        from .vision import video_asset

        if digest_file(weights, cancel) != HAND_MODEL_SHA:
            raise ValueError("Контрольная сумма весов MediaPipe не совпадает")
        asset = video_asset(state, tracking["asset_id"])
        source = directory / "assets" / asset["id"] / asset["source_file"]
        key = cache_key(
            MODEL_EVIDENCE_VERSION,
            HAND_MODEL_SHA,
            HAND_PROFILE,
            tracking["input_fingerprint"],
            tracking["frames"],
            tracking["calibrations"],
        )
        path = source.parent / "model-evidence-cache" / f"hand-{key}.json"
        result = cached_report(path, key, HAND_MODEL_SHA, ("frames",))
        if result is not None:
            cached = result["frames"]
            if len(cached) == len(tracking["frames"]) and all(
                isinstance(observation, dict)
                and observation.get("source_pts_us") == frame["source_pts_us"]
                and observation.get("time_us") == frame["time_us"]
                and observation.get("valid_until_us") == frame["valid_until_us"]
                and "contact" in observation
                and "status" in observation
                and "weight" in observation
                and (frame["valid"] or not observation["weight"])
                for observation, frame in zip(cached, tracking["frames"], strict=True)
            ):
                return result
        width, height = asset["width"], asset["height"]
        tracking_width = min(width, tracking["config"]["max_width"])
        tracking_height = max(2, round(height * tracking_width / width))
        ratio = width / tracking_width
        keys = {c["id"]: c for c in tracking["calibrations"]}
        errors = {}
        for identity, calibration in keys.items():
            quality = fit_geometry(
                Calibration.model_validate(calibration), tracking_width, tracking_height, state["fret_count"]
            )
            if not quality["valid"]:
                raise ValueError("Калибровка для модели недействительна")
            errors[identity] = max(quality["fit_rms_px"], max(quality["check_errors_px"], default=0.0))
        frames = []
        for original in tracking["frames"]:
            check_cancel(cancel)
            frame = dict(original)
            if frame["valid"] and frame["matrix"] is not None:
                frame["geometry_error_px"] = max(
                    PROTOCOL["geometry_error_floor_px"],
                    ratio * (errors[frame["calibration_id"]] + frame["reprojection_px"]),
                )
                frame["roi"] = NeckProjection(frame, keys[frame["calibration_id"]], width, height).roi()
            frames.append(frame)
        item = {
            "id": asset["id"],
            "relative_path": source.name,
            "source_sha256": asset["source_sha256"],
            "width": width,
            "height": height,
            "source_start_us": asset["source_start_us"],
            "frames": frames,
            "calibrations": tracking["calibrations"],
        }
        progress("model_hand", "Локальная модель определяет положение пальцев по исходным кадрам", 0, len(frames))
        with TemporaryDirectory(prefix="gtr-hand-model-") as temporary:
            folder = Path(temporary)
            prepared = folder / "prepared.json"
            prepared.write_text(
                json.dumps(
                    {
                        "protocol_sha256": digest_file(PROTOCOL_PATH, cancel),
                        "recordings": [item],
                    },
                    allow_nan=False,
                ),
                encoding="utf8",
            )
            destination = folder / "inference"
            run_process(
                [
                    str(python),
                    str(ROOT / "benchmarks" / "local_hand_inference.py"),
                    "--prepared",
                    str(folder),
                    "--media-root",
                    str(source.parent),
                    "--model",
                    str(weights),
                    "--output",
                    str(destination),
                    "--profile",
                    HAND_PROFILE,
                ],
                cancel,
                timeout=360,
            )
            receipt = json.loads((destination / "inference.json").read_text(encoding="utf8"))
            if receipt["model_sha256"] != HAND_MODEL_SHA or receipt["prepared_sha256"] != digest_file(
                prepared, cancel
            ):
                raise ValueError("Повреждён результат модели MediaPipe")
            recording = receipt["recordings"][0]
            landmark_path = destination / recording["file"]
            if (
                landmark_path.parent != destination
                or digest_file(landmark_path, cancel) != recording["sha256"]
            ):
                raise ValueError("Наблюдения MediaPipe повреждены")
            landmarks = json.loads(landmark_path.read_text(encoding="utf8"))
            projected = project_recording(item, landmarks, HAND_PROFILE)
        result = {
            **projected,
            "status": "ready",
            "model": HAND_MODEL_VERSION,
            "model_sha256": HAND_MODEL_SHA,
            "algorithm": MODEL_EVIDENCE_VERSION,
            "cache_key": key,
            "cache_hit": False,
            "detector": "mediapipe",
            "warnings": ["Положение пальцев используется для оценки расположения руки и ладов."],
            "summary": {
                "frames": len(frames),
                "visible_frames": sum(f["weight"] > 0 for f in projected["frames"]),
                "contact_possible_frames": sum(
                    f["contact"]["status"] == "possible" for f in projected["frames"]
                ),
                "contact_confirmed_frames": 0,
            },
        }
        save_report(path, result, cancel)
        return result
    except Cancelled:
        raise
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        KeyError,
        TypeError,
        np.linalg.LinAlgError,
    ) as error:
        return model_error("MediaPipe", error)
