"""Opt-in local model adapters, with the established classical path as fallback."""

import hashlib
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.signal import resample_poly

from . import model_pack
from .audio import check_cancel, decode_pcm
from .gp import ROOT
from .media import Cancelled
from .model_transport import audio_inference, hand_inference
from .vision import Calibration, fit_geometry

AUDIO_MODEL_SHA = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
HAND_MODEL_SHA = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
AUDIO_MODEL_VERSION = "basic-pitch-0.4.0"
HAND_MODEL_VERSION = "mediapipe-hand-0.10.32"
MODEL_EVIDENCE_VERSION = "local-model-evidence-17.1"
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


def resolve_model(name):
    if (ROOT / "runtime/python/python.exe").is_file() or os.environ.get(
        "TAB_REFINER_DECODER_APPCONTAINER"
    ) == "1":
        if Path(sys.executable).resolve() != ROOT / "runtime/python/python.exe":
            raise ValueError("Нужен встроенный Python")
        model_pack.ordinary(model_pack.HOME)
        folder = model_pack.HOME / name
        if not folder.exists():
            raise ValueError("Пакет не установлен")
        try:
            return Path(sys.executable).resolve(), model_pack.verify(name, folder)
        except OSError as exc:
            raise ValueError("Пакет модели повреждён или неполон") from exc
    config = model_manifest().get(name)
    if not isinstance(config, dict) or not config:
        raise ValueError("Локальная модель не настроена")
    try:
        python, weights = ((ROOT / Path(config[key])).resolve(strict=True) for key in ("python", "weights"))
        if not python.is_file() or not weights.is_file():
            raise ValueError("Нет среды или весов модели")
        if digest_file(weights, None) != model_pack.COMPONENTS[name][-1]:
            raise ValueError("Контрольная сумма весов не совпадает")
        return python, weights
    except (KeyError, OSError, TypeError, RuntimeError) as exc:
        raise ValueError("Проверьте настройку локальной модели") from exc


def configured_model(name):
    try:
        return resolve_model(name)
    except (OSError, ValueError):
        return None


def model_availability():
    result = {"reasons": {}}
    for name in model_pack.COMPONENTS:
        try:
            resolve_model(name)
            result[name] = True
        except (OSError, ValueError) as exc:
            result[name] = False
            result["reasons"][name] = str(exc)
    return result


def model_error(name, error):
    return {"status": "unavailable", "reason": f"Локальная модель {name} недоступна: {str(error)[:240]}"}


def digest_file(path, cancel):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            if cancel is not None:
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
    try:
        runtime = resolve_model("audio")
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
        from .model_audio import summarize_model

        activations, profiles = audio_inference(runtime, pcm, cancel)
        result = summarize_model(
            pcm,
            activations,
            profiles,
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
    try:
        resolve_model("audio")
    except (OSError, ValueError) as exc:
        return model_error("Basic Pitch", exc)
    scale, offset = asset["scale"], asset["offset_us"]
    source_start = max(0.0, (start_us - offset) / scale / 1e6)
    source_end = min(asset["duration_us"] / 1e6, (end_us - offset) / scale / 1e6)
    pitch_scale = 1 / scale if config.speed_pitch == "changed" else 1.0
    key = cache_key(
        MODEL_EVIDENCE_VERSION, "spectral-attacks-joint-v2", AUDIO_MODEL_SHA, features["cache_key"]
    )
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


def hand_model(directory, state, tracking, cancel, progress, *, observations=(), fallback=None):
    try:
        from .attack_motion import VERSION, motion_frames
        from .attack_sampling import ambiguous_attacks, extra_frames, uncertain_windows

        events = ambiguous_attacks(state, observations) if observations else []
        runtime = resolve_model("hand")
        from .hand_detector import PROTOCOL
        from .mediapipe_geometry import NeckProjection, project_recording
        from .vision import video_asset

        asset = video_asset(state, tracking["asset_id"])
        source = directory / "assets" / asset["id"] / asset["source_file"]
        key = cache_key(
            MODEL_EVIDENCE_VERSION,
            HAND_MODEL_SHA,
            HAND_PROFILE,
            VERSION,
            events,
            fallback.get("cache_key") if fallback else None,
            tracking["input_fingerprint"],
            tracking["frames"],
            tracking["calibrations"],
        )
        path = source.parent / "model-evidence-cache" / f"hand-{key}.json"
        result = cached_report(path, key, HAND_MODEL_SHA, ("frames",))
        if (
            result is not None
            and result.get("motion_version") == VERSION
            and isinstance(result.get("motion"), dict)
            and isinstance(result["motion"].get("base"), list)
            and len(result["motion"]["base"]) == len(tracking["frames"])
            and isinstance(result["motion"].get("dense", []), list)
        ):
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
            "source_sha256": asset["source_sha256"],
            "width": width,
            "height": height,
            "source_start_us": asset["source_start_us"],
            "frames": frames,
            "calibrations": tracking["calibrations"],
        }
        progress(
            "model_hand", "Локальная модель определяет положение пальцев по исходным кадрам", 0, len(frames)
        )
        if digest_file(source, cancel) != asset["source_sha256"]:
            raise ValueError("Исходное видео изменилось")
        landmarks = hand_inference(runtime, source, item, cancel, progress)
        projected = project_recording(item, landmarks, HAND_PROFILE)
        projected["detector"] = "mediapipe"
        motion = {}
        motion_complete = False
        warnings = ["Положение пальцев используется для оценки расположения руки и ладов."]
        try:
            motion["base"] = motion_frames(item, landmarks, projected, HAND_PROFILE)
            windows = uncertain_windows(projected, fallback, events)
            extra = extra_frames(item, asset.get("frames_us", []), windows) if windows else []
            if extra:
                focused = {**item, "frames": extra}
                progress("model_hand", "Проверка движения пальцев около спорных атак", 0, len(extra))
                dense = hand_inference(runtime, source, focused, cancel, progress)
                details = project_recording(focused, dense, HAND_PROFILE)
                motion["dense"] = motion_frames(focused, dense, details, HAND_PROFILE)
            motion_complete = True
        except Cancelled:
            raise
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, np.linalg.LinAlgError):
            warnings.append("Дополнительные кадры недоступны. Использована основная выборка.")
        projected.update(motion=motion, motion_version=VERSION)
        result = {
            **projected,
            "status": "ready",
            "model": HAND_MODEL_VERSION,
            "model_sha256": HAND_MODEL_SHA,
            "algorithm": MODEL_EVIDENCE_VERSION,
            "cache_key": key,
            "cache_hit": False,
            "detector": "mediapipe",
            "warnings": warnings,
            "summary": {
                "frames": len(frames),
                "visible_frames": sum(f["weight"] > 0 for f in projected["frames"]),
                "contact_possible_frames": sum(
                    f["contact"]["status"] == "possible" for f in projected["frames"]
                ),
                "contact_confirmed_frames": 0,
            },
        }
        if motion_complete:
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
