"""Local colour/geometry evidence. A visible hand is never proof of string contact."""

import hashlib
import json
from bisect import bisect_right
from collections import deque
from uuid import uuid4

import cv2
import numpy as np

from .audio import check_cancel
from .finger_contact import contact_observation, contact_pairs, fingertip_locations, source_resolution
from .vision import TrackingConfig, iter_video, video_asset

ALGORITHM = "visible-hand-range-6.17.3"
NECK_MARGIN = 0.6


def unknown(reason):
    return {
        "status": "unknown",
        "weight": 0.0,
        "reason": reason,
        "contact": contact_observation(),
    }


def detect_hand(rectified, min_fret, max_fret, string_positions):
    """Fixed, deliberately narrow skin-colour heuristic, not a universal hand detector.

    Reject broad, tiny, disconnected or edge-cut regions. Never use audio or GP.
    The thresholds are development heuristics and can miss skin/lighting conditions.
    """
    if rectified.ndim != 3 or rectified.shape[2] != 3 or min_fret >= max_fret:
        return unknown("Нет цветного изображения размеченного грифа")
    b, g, r = cv2.split(rectified.astype(np.float32))
    colour = cv2.cvtColor(rectified, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(colour)
    mask = (
        (y > max(45.0, float(np.median(y)) + 15.0))
        & (cr >= 133)
        & (cr <= 180)
        & (cb >= 75)
        & (cb <= 130)
        & (r > g)
        & (r > b * 1.05)
        & (r - b > 12)
    ).astype(np.uint8)
    return hand_from_mask(mask, min_fret, max_fret, string_positions)


def edge_skin_mask(rectified):
    """Local chroma change against each row of the board."""

    rows = len(rectified)
    top = round(NECK_MARGIN / (1 + 2 * NECK_MARGIN) * (rows - 1))
    bottom = rows - top
    lab = cv2.cvtColor(cv2.GaussianBlur(rectified, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    light, red, yellow = cv2.split(lab)
    # Relative red chroma distinguishes fingers from a yellow maple board even
    # when the board is brighter. Estimate the board separately for each row.
    chroma = red - 0.35 * (yellow - 128)
    band = chroma[top:bottom]
    value = np.median(band, axis=1)
    spread = np.median(np.abs(band - value[:, None]), axis=1)
    threshold = np.pad(value + np.maximum(4.0, 3 * spread), (top, rows - bottom), mode="edge")
    mask = ((chroma >= threshold[:, None]) & (red >= 133) & (light >= 40)).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8)), top, bottom


def detect_edge_hand(rectified, min_fret, max_fret, string_positions, *, skin=None):
    """Look for a local chroma change that crosses a tracked edge of the neck."""
    mask, top, bottom = edge_skin_mask(rectified) if skin is None else skin
    _, labels = cv2.connectedComponents(mask)
    # A similar-coloured patch beside the instrument is insufficient. A connected
    # region must extend from just outside a neck edge into the string band.
    above = np.intersect1d(np.unique(labels[top - 10]), np.unique(labels[top + 9]))
    below = np.intersect1d(np.unique(labels[bottom - 10]), np.unique(labels[bottom + 9]))
    crossing = np.union1d(above, below)
    crossing = crossing[crossing > 0]
    if not len(crossing):
        return unknown("Не видно области руки, пересекающей край грифа")
    match = np.isin(labels[top:bottom], crossing).astype(np.uint8)
    estimate = hand_from_mask(match, min_fret, max_fret, string_positions)
    if estimate["status"] == "candidate":
        estimate.update(view="edge", reason="Локальное отличие цвета пересекает край грифа")
    return estimate


def hand_from_mask(mask, min_fret, max_fret, string_positions):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area = mask.size
    parts = sorted(range(1, count), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), reverse=True)
    parts = [i for i in parts if stats[i, cv2.CC_STAT_AREA] >= area * 0.003]
    if not parts:
        return unknown("Видимая область руки не выделена")
    chosen = [parts[0]]
    remaining = parts[1:]
    # Neighbouring finger silhouettes may be disconnected inside the neck ROI.
    # Merge only near components; distant competing regions remain unknown.
    for _ in range(len(parts)):
        left = min(stats[i, cv2.CC_STAT_LEFT] for i in chosen)
        right = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in chosen)
        nearby = [
            i
            for i in remaining
            if stats[i, cv2.CC_STAT_LEFT] <= right + 20
            and stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] >= left - 20
        ]
        if not nearby:
            break
        chosen.extend(nearby)
        remaining = [i for i in remaining if i not in nearby]
    pixels = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in chosen)
    if remaining and stats[remaining[0], cv2.CC_STAT_AREA] > pixels * 0.35:
        return unknown("Несколько несвязанных областей похожего цвета")
    component = np.isin(labels, chosen)
    ys, xs = np.nonzero(component)
    x, width, height = int(xs.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    rows, columns = mask.shape
    coverage = pixels / area
    if not 0.015 <= coverage <= 0.45 or width > columns * 0.45 or height < rows * 0.2:
        return unknown("Область слишком широка или мала; цвет грифа может быть похож на кожу")
    if x <= 2 or x + width >= columns - 2:
        return unknown("Рука выходит за размеченные лады")
    x0, x1 = 1 - 2 ** (-min_fret / 12), 1 - 2 ** (-max_fret / 12)

    def fret(column):
        return float(-12 * np.log2(1 - (x0 + column / (columns - 1) * (x1 - x0))))

    lo, hi = max(min_fret, int(np.floor(fret(x))) - 1), min(max_fret, int(np.ceil(fret(x + width - 1))) + 1)
    if hi - lo > 8:
        return unknown("Слишком широкий диапазон ладов для полезного ограничения")
    occluded = []
    for string, position in enumerate(string_positions, 1):
        row = round(position * (rows - 1))
        if component[max(0, row - 2) : min(rows, row + 3)].sum() >= width * 0.25:
            occluded.append(string)
    return {
        "status": "candidate",
        "weight": 0.0,
        "min_fret": lo,
        "max_fret": hi,
        "coverage": round(coverage, 4),
        "reason": "Видимая область похожего на кожу цвета; нужна проверка",
        "contact": contact_observation(occluded),
    }


class TemporalHand:
    """Causal agreement with faster reacquisition after one missing hand sample."""

    def __init__(self):
        self.history = deque(maxlen=3)
        self.previous = None
        self.resume_from = None

    @staticmethod
    def agrees(left, right):
        return all(abs(left[key] - right[key]) <= 2 for key in ("min_fret", "max_fret"))

    def update(self, estimate, frame):
        previous = self.previous
        self.previous = frame
        continuous = previous is not None and (
            previous.get("calibration_id") == frame.get("calibration_id")
            and 0 < frame["source_pts_us"] - previous["source_pts_us"] <= 150000
            and previous["valid_until_us"] >= frame["time_us"]
        )
        geometry_valid = frame["valid"] and frame["matrix"] is not None
        if not continuous or not geometry_valid:
            self.history.clear()
            self.resume_from = None
        if not geometry_valid or estimate["status"] != "candidate":
            self.resume_from = (
                self.history[-1] if continuous and geometry_valid and len(self.history) == 3 else None
            )
            self.history.clear()
            return unknown(estimate["reason"] if geometry_valid else "Потеря геометрии грифа")
        if self.history and not self.agrees(estimate, self.history[-1]):
            self.history.clear()
            self.resume_from = None
        if self.resume_from is not None and not self.agrees(estimate, self.resume_from):
            self.resume_from = None
        self.history.append(estimate)
        required = 2 if self.resume_from is not None else 3
        if len(self.history) < required:
            return unknown("Рука пока не подтверждена в последовательных кадрах")
        self.resume_from = None
        lo = min(e["min_fret"] for e in self.history)
        hi = max(e["max_fret"] for e in self.history)
        if hi - lo > 8:
            self.history.clear()
            return unknown("Смена позиции руки")
        # A possible fingertip must recur in two fresh observations. Missing
        # samples, a change of position and a lost calibration empty history.
        older, latest = self.history[-2]["contact"], estimate["contact"]
        pairs = contact_pairs(older) & contact_pairs(latest)
        reason = (
            "Положение кончика ещё не подтверждено в соседнем кадре"
            if latest["status"] == "possible"
            else latest["reason"]
        )
        contact = contact_observation(latest["occluded_strings"], pairs, reason)
        return {
            **estimate,
            "status": "visible_range",
            "weight": 0.5,
            "min_fret": lo,
            "max_fret": hi,
            "reason": f"Автоматическая область физических ладов {lo}–{hi}",
            "contact": contact,
        }


def automatic_range_evidence(report, start_us, end_us, *, min_samples=1, times=None):
    frames = report["frames"]
    index = bisect_right(times if times is not None else [f["time_us"] for f in frames], start_us) - 1
    if index < 0 or end_us <= start_us:
        return unknown("До первого наблюдения руки")
    until, selected = start_us, []
    for i in range(index, len(frames)):
        frame = frames[i]
        if frame["time_us"] >= end_us:
            break
        if frame["time_us"] > until or frame["status"] != "visible_range":
            return unknown(
                frame["reason"] if frame["status"] != "visible_range" else "Разрыв видеонаблюдений"
            )
        until = max(until, frame["valid_until_us"])
        selected.append(frame)
    if until < end_us or not selected:
        return unknown("За пределами наблюдений руки")
    if len(selected) < min_samples:
        return unknown("Недостаточно наблюдений руки около атаки")
    if len({f["calibration_id"] for f in selected}) != 1:
        return unknown("Смена ключа внутри звука")
    if (
        max(f["min_fret"] for f in selected) - min(f["min_fret"] for f in selected) > 2
        or max(f["max_fret"] for f in selected) - min(f["max_fret"] for f in selected) > 2
    ):
        return unknown("Смена позиции руки внутри звука")
    lo, hi = min(f["min_fret"] for f in selected), max(f["max_fret"] for f in selected)
    if hi - lo > 8:
        return unknown("Неопределённый диапазон руки")
    # Report the earliest actual frame in this audio interval with a recurring
    # tip so callers can distinguish observations near the attack from later ones.
    observed = next(
        (f for f in selected if f["time_us"] >= start_us and f["contact"]["status"] == "possible"),
        None,
    )
    occluded = sorted(set.intersection(*(set(f["contact"]["occluded_strings"]) for f in selected)))
    contact = contact_observation(occluded)
    if observed is not None:
        contact = {**observed["contact"], "time_us": observed["time_us"]}
    return {
        "weight": 0.5,
        "source": "automatic_visible_range",
        "min_fret": lo,
        "max_fret": hi,
        "reason": f"Автоматическая область физических ладов {lo}–{hi}",
        "contact": contact,
    }


def valid_cache(result, key, frames):
    if not isinstance(result, dict) or result.get("algorithm") != ALGORITHM or result.get("cache_key") != key:
        return False
    cached = result.get("frames")
    if not isinstance(cached, list) or len(cached) != len(frames):
        return False
    for a, b in zip(cached, frames):
        if not isinstance(a, dict) or any(
            a.get(k) != b.get(k) for k in ("time_us", "source_pts_us", "valid_until_us", "calibration_id")
        ):
            return False
        if a.get("status") not in ("unknown", "visible_range"):
            return False
        visible = a["status"] == "visible_range"
        if a.get("weight") != (0.5 if visible else 0.0) or not isinstance(a.get("reason"), str):
            return False
        if visible and (
            not b["valid"]
            or b["matrix"] is None
            or not 0 <= a.get("min_fret", -1) <= a.get("max_fret", -1) <= 36
            or a["max_fret"] - a["min_fret"] > 8
        ):
            return False
        contact = a.get("contact", {})
        if not isinstance(contact, dict):
            return False
        if contact.get("status") not in ("unknown", "possible") or not isinstance(
            contact.get("occluded_strings"), list
        ):
            return False
        if any(type(s) is not int or not 1 <= s <= 6 for s in contact["occluded_strings"]):
            return False
        candidates = contact.get("candidates")
        possible = contact["status"] == "possible"
        if (
            not isinstance(candidates, list)
            or len(candidates) > 6
            or bool(candidates) != possible
            or (possible and not visible)
            or not isinstance(contact.get("reason"), str)
        ):
            return False
        for candidate in candidates:
            if not isinstance(candidate, dict) or set(candidate) != {"string", "physical_fret"}:
                return False
            string, fret = candidate["string"], candidate["physical_fret"]
            if type(string) is not int or type(fret) is not int:
                return False
            if not 1 <= string <= 6 or not max(1, a["min_fret"]) <= fret <= a["max_fret"]:
                return False
        if len(contact_pairs(contact)) != len(candidates):
            return False
    summary = result.get("summary", {})
    if not isinstance(summary, dict):
        return False
    return (
        summary.get("frames") == len(frames)
        and summary.get("contact_confirmed_frames") == 0
        and summary.get("visible_frames") == sum(f["weight"] > 0 for f in cached)
        and summary.get("contact_possible_frames")
        == sum(f["contact"]["status"] == "possible" for f in cached)
        and isinstance(result.get("warnings"), list)
    )


def observe_hand(image, frame, calibration):
    from .fusion import rectify_neck

    fit = [line["fret"] for line in calibration["frets"] if line["role"] == "fit"]
    lo, hi = min(fit), max(fit)
    positions = calibration["string_positions"]
    inputs = (image, frame["matrix"], lo, hi, frame.get("plane_taper", 0), calibration.get("exclusions", []))
    core = rectify_neck(*inputs)
    estimate = {**detect_hand(core, lo, hi, positions), "view": "strings"}
    # Keep the previous wide search on darker boards to preserve range coverage.
    if estimate["status"] != "candidate" and np.median(cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)) < 145:
        surroundings = rectify_neck(*inputs, vertical_margin=1.5)
        estimate = {
            **detect_hand(surroundings, lo, hi, [(p + 1.5) / 4 for p in positions]),
            "view": "surroundings",
        }
    edge = rectify_neck(*inputs, vertical_margin=NECK_MARGIN)
    skin = edge_skin_mask(edge)
    if estimate["status"] != "candidate":
        estimate = detect_edge_hand(edge, lo, hi, positions, skin=skin)
    if estimate["status"] != "candidate":
        return estimate
    pairs = set()
    low_resolution = False
    mask, top, bottom = skin
    for string, fret in fingertip_locations(edge, mask, top, bottom, positions, lo, hi):
        if not estimate["min_fret"] <= fret <= estimate["max_fret"]:
            continue
        position = positions[string - 1]
        nearest = min((p for p in positions if p != position), key=lambda p: abs(p - position))
        if source_resolution(image.shape, frame, fret, position, nearest):
            pairs.add((string, fret))
        else:
            low_resolution = True
    reason = (
        "Струны или границы лада слишком близки в исходном кадре"
        if low_resolution
        else "Кончик пальца и линия струны не различимы вместе"
    )
    occluded = estimate["contact"]["occluded_strings"]
    estimate["contact"] = contact_observation(occluded, pairs if len(pairs) <= 6 else (), reason)
    return estimate


def analyze_hand(directory, state, tracking, cancel, progress):
    """Stream original colour frames; cache depends on source, geometry and detector version."""
    asset = video_asset(state, tracking["asset_id"])
    source = directory / "assets" / asset["id"] / asset["source_file"]
    stat = source.stat()
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            check_cancel(cancel)
            digest.update(chunk)
    if digest.hexdigest() != asset["source_sha256"]:
        raise ValueError("Исходное видео изменилось")
    frames = tracking["frames"]
    if not frames or frames[-1]["source_pts_us"] - frames[0]["source_pts_us"] > 120000000:
        raise ValueError("Автоматическая область ограничена 120 секундами трекинга")
    inputs = {
        "algorithm": ALGORITHM,
        "source_sha256": asset["source_sha256"],
        "frames": frames,
        "calibrations": tracking["calibrations"],
    }
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    cache = source.parent / "auto-hand-cache" / (key + ".json")
    check_cancel(cancel)
    if cache.is_file():
        try:
            result = json.loads(cache.read_text(encoding="utf8"))
            if valid_cache(result, key, frames):
                progress("auto_hand", "Готовая область руки из кэша", len(frames), len(frames))
                return {**result, "cache_hit": True}
        except (ValueError, KeyError, TypeError):
            pass
    by_pts = {f["source_pts_us"]: f for f in frames}
    keys = {c["id"]: c for c in tracking["calibrations"]}
    records, temporal = {}, TemporalHand()
    progress("auto_hand", "Автоматическая оценка видимой области руки", 0, len(frames))
    for pts, image in iter_video(
        source,
        asset,
        min(by_pts),
        max(by_pts),
        TrackingConfig.model_validate(tracking["config"]),
        set(by_pts),
        cancel,
        pixel_format="bgr24",
    ):
        frame = by_pts.get(pts)
        if frame is None:
            continue
        estimate = unknown("Нет валидной геометрии грифа")
        if frame["valid"] and frame["matrix"] is not None and frame.get("calibration_id") in keys:
            estimate = observe_hand(image, frame, keys[frame["calibration_id"]])
        records[pts] = {
            **temporal.update(estimate, frame),
            **{k: frame.get(k) for k in ("time_us", "source_pts_us", "valid_until_us", "calibration_id")},
        }
        if len(records) % 15 == 0 or len(records) == len(frames):
            progress("auto_hand", "Автоматическая оценка видимой области руки", len(records), len(frames))
    result_frames = [
        {
            **unknown("Кадр не декодирован"),
            **{k: f.get(k) for k in ("time_us", "source_pts_us", "valid_until_us", "calibration_id")},
            **records.get(f["source_pts_us"], {}),
        }
        for f in frames
    ]
    if source.stat().st_size != stat.st_size or source.stat().st_mtime_ns != stat.st_mtime_ns:
        raise ValueError("Видео изменилось во время анализа")
    result = {
        "algorithm": ALGORITHM,
        "cache_key": key,
        "cache_hit": False,
        "frames": result_frames,
        "summary": {
            "frames": len(frames),
            "visible_frames": sum(f["weight"] > 0 for f in result_frames),
            "contact_confirmed_frames": 0,
            "contact_possible_frames": sum(f["contact"]["status"] == "possible" for f in result_frames),
        },
        "warnings": [
            "Область руки оценивается по цвету и краям грифа. Освещение, перекрытия и похожий фон могут исказить диапазон."
        ],
    }
    check_cancel(cancel)
    cache.parent.mkdir(exist_ok=True)
    temporary = cache.with_suffix(f".{uuid4()}.tmp")
    try:
        temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
        check_cancel(cancel)
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)
    return result
