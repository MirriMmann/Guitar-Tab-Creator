"""Manual fretboard geometry and conservative, non-neural LK/RANSAC tracking.

Points and homographies use normalised source-image coordinates. Frets use
equal-tempered physical distances, never equal image-space spacing.
"""

import hashlib
import itertools
import json
import math
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import cv2
import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import least_squares

from .audio import check_cancel
from .domain import StrictModel
from .errors import Cancelled
from .project import Conflict, utc_now
from .video_frames import iter_indexed_frames

ALGORITHM = "fretboard-lk-3.3"
cv2.setNumThreads(1)


class Point(StrictModel):
    x: float = Field(ge=0, le=1, allow_inf_nan=False)
    y: float = Field(ge=0, le=1, allow_inf_nan=False)


class FretLine(StrictModel):
    fret: int = Field(ge=0, le=36)
    first: Point
    last: Point
    role: Literal["fit", "check"] = "fit"


class MaskRect(StrictModel):
    left: float = Field(ge=0, le=1, allow_inf_nan=False)
    top: float = Field(ge=0, le=1, allow_inf_nan=False)
    right: float = Field(ge=0, le=1, allow_inf_nan=False)
    bottom: float = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered(self):
        if self.left >= self.right or self.top >= self.bottom:
            raise ValueError("Область исключения должна иметь положительную площадь")
        return self


class Calibration(StrictModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    asset_id: str
    track: int = Field(ge=0)
    source_pts_us: int = Field(ge=0)
    string_count: int = Field(ge=4, le=6)
    mirrored: bool = False
    handedness: Literal["right", "left"] = "right"
    frets: list[FretLine] = Field(min_length=2, max_length=20)
    string_positions: list[float] = Field(default_factory=list, max_length=6)
    exclusions: list[MaskRect] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_geometry(self):
        UUID(self.id)
        fit = [f for f in self.frets if f.role == "fit"]
        if len({f.fret for f in fit}) < 2 or len({f.fret for f in self.frets}) != len(self.frets):
            raise ValueError("Нужны две разные ладовые линии; номера линий не повторяются")
        if not self.string_positions:
            self.string_positions = np.linspace(0, 1, self.string_count).tolist()
        p = self.string_positions
        if (
            len(p) != self.string_count
            or p[0] != 0
            or p[-1] != 1
            or not all(np.isfinite(p))
            or any(b - a < 0.025 for a, b in itertools.pairwise(p))
        ):
            raise ValueError("Позиции струн: от 0 до 1, по возрастанию, по числу струн")
        return self


class TrackingConfig(StrictModel):
    sample_fps: int = Field(default=15, ge=5, le=30)
    keyframe_relative: bool = False
    max_width: int = Field(default=960, ge=320, le=1280)
    min_inliers: int = Field(default=12, ge=8, le=40)
    ransac_px: float = Field(default=2.5, ge=1, le=5, allow_inf_nan=False)
    blur_min: float = Field(default=12, ge=0, le=100, allow_inf_nan=False)


def fret_x(fret):
    return 1.0 - 2.0 ** (-np.asarray(fret) / 12.0)


def project_points(matrix, points):
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    v = np.column_stack((p, np.ones(len(p)))) @ np.asarray(matrix).T
    if np.any(np.abs(v[:, 2]) < 1e-8):
        raise ValueError("Геометрия выходит на линию горизонта; уточните точки")
    return v[:, :2] / v[:, 2, None]


def plane_point(fret, position, taper=0.0):
    x = float(fret_x(fret))
    return [x, position * (1 + taper * x)]


def plane_corners(calibration, taper=0.0):
    fit = [f.fret for f in calibration.frets if f.role == "fit"]
    lo, hi = min(fit), max(fit)
    return [
        plane_point(lo, 0, taper),
        plane_point(hi, 0, taper),
        plane_point(hi, 1, taper),
        plane_point(lo, 1, taper),
    ]


def grid(matrix, calibration, fret_count, taper=0.0):
    fit = [f.fret for f in calibration.frets if f.role == "fit"]
    lo, hi = min(fit), min(max(fit), fret_count)
    return {
        "frets": [
            {
                "fret": f,
                "points": project_points(
                    matrix, [plane_point(f, 0, taper), plane_point(f, 1, taper)]
                ).tolist(),
            }
            for f in range(lo, hi + 1)
        ],
        "strings": [
            {
                "string": i + 1,
                "points": project_points(
                    matrix, [plane_point(lo, p, taper), plane_point(hi, p, taper)]
                ).tolist(),
            }
            for i, p in enumerate(calibration.string_positions)
        ],
    }


def fit_geometry(calibration: Calibration, width, height, fret_count):
    if any(f.fret > fret_count for f in calibration.frets):
        raise ValueError("Ладовая линия выше числа ладов инструмента")
    src, dst, checks = [], [], []
    lines = sorted(calibration.frets, key=lambda line: line.fret)
    for line in lines:
        for y, point in ((0, line.first), (1, line.last)):
            a, b = [float(fret_x(line.fret)), y], [point.x, point.y]
            if line.role == "fit":
                src.append(a)
                dst.append(b)
            else:
                checks.append((a, b))
    h, _ = cv2.findHomography(np.asarray(src), np.asarray(dst), 0)
    if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-10:
        raise ValueError("Вырожденная калибровка; отметьте концы разных ладов")
    taper = 0.0
    base = np.asarray(src, dtype=np.float64)

    def tapered(points, value):
        values = np.asarray(points, dtype=np.float64).copy()
        values[:, 1] *= 1 + value * values[:, 0]
        return values

    if len(src) >= 6:
        # Three known frets distinguish perspective from the physical widening
        # of string spacing. Checks are deliberately excluded from fitting.
        initial = np.r_[h.ravel()[:8] / h[2, 2], 0.0]

        def residual(v):
            matrix = np.r_[v[:8], 1.0].reshape(3, 3)
            try:
                return ((project_points(matrix, tapered(base, v[8])) - dst) * [width, height]).ravel()
            except ValueError:
                return np.full(len(dst) * 2, 1e6)

        solution = least_squares(
            residual,
            initial,
            bounds=(np.r_[np.full(8, -np.inf), -0.8], np.r_[np.full(8, np.inf), 4.0]),
            loss="soft_l1",
            f_scale=2,
            max_nfev=250,
        )
        if not solution.success or not np.isfinite(solution.x).all():
            raise ValueError("Не удалось согласовать ладовые линии; проверьте номера и оба конца линий")
        h = np.r_[solution.x[:8], 1.0].reshape(3, 3)
        taper = float(solution.x[8])
    corners = project_points(h, plane_corners(calibration, taper))
    pixel_corners = (corners * [width, height]).astype(np.float32)
    if (
        not cv2.isContourConvex(pixel_corners)
        or abs(cv2.contourArea(pixel_corners)) < 100
        or np.any(corners < -0.02)
        or np.any(corners > 1.02)
    ):
        raise ValueError("Линии пересекаются или гриф слишком мал; проверьте порядок тонкая → толстая")
    widths = [np.linalg.norm((corners[a] - corners[b]) * [width, height]) for a, b in [(0, 3), (1, 2)]]
    if min(widths) < 5 or max(widths) / min(widths) > 8:
        raise ValueError("Слишком узкая или неправдоподобная область грифа")
    errors = np.linalg.norm((project_points(h, tapered(src, taper)) - dst) * [width, height], axis=1)
    check_errors = [
        float(np.linalg.norm((project_points(h, tapered([a], taper))[0] - b) * [width, height]))
        for a, b in checks
    ]
    rms = float(np.sqrt(np.mean(errors**2)))
    threshold = max(3.0, width * 0.004)
    # A robust fit must not silently ignore one badly aligned endpoint among
    # many good lines. Report both ends of every line, including held-out checks.
    line_errors = []
    for line in lines:
        predicted = project_points(h, [plane_point(line.fret, 0, taper), plane_point(line.fret, 1, taper)])
        measured = [[line.first.x, line.first.y], [line.last.x, line.last.y]]
        endpoint_errors = np.linalg.norm((predicted - measured) * [width, height], axis=1)
        line_errors.append({"fret": line.fret, "role": line.role, "errors_px": endpoint_errors.tolist()})
    valid = (
        rms <= threshold
        and float(max(errors)) <= threshold * 2
        and (not check_errors or max(check_errors) <= threshold * 2)
    )
    return {
        "matrix": h.tolist(),
        "grid": grid(h, calibration, fret_count, taper),
        "plane_taper": taper,
        "fit_rms_px": rms,
        "check_errors_px": check_errors,
        "line_errors": line_errors,
        "endpoint_limit_px": threshold * 2,
        "valid": valid,
        "control_checked": bool(check_errors),
        "warnings": (
            []
            if valid
            else ["Сетка расходится с отмеченными ладами; уточните модель или разметку. Трекинг недоступен"]
        )
        + (
            []
            if len(src) >= 6
            else [
                "Две линии дают предварительную сетку. Добавьте видимый промежуточный лад, чтобы уточнить наклон и перспективу"
            ]
        )
        + (
            []
            if checks
            else [
                "Совпадение с опорами не доказывает точность между ними. Независимый контроль необязателен, но рекомендуется"
            ]
        ),
        "corners": corners.tolist(),
    }


def save_calibration(state, payload):
    values = state.setdefault("vision", {}).setdefault("calibrations", [])
    if "remove_id" in payload:
        if not any(c["id"] == payload["remove_id"] for c in values):
            raise ValueError("Ключевой кадр не найден")
        state["vision"]["calibrations"] = [c for c in values if c["id"] != payload["remove_id"]]
        return state
    c = Calibration.model_validate(payload)
    asset = video_asset(state, c.asset_id)
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    if c.track != state["selected_track"] or c.string_count != len(track["tuning"]):
        raise ValueError("Калибровка должна соответствовать выбранной дорожке и числу струн")
    if c.source_pts_us not in asset["frames_us"]:
        raise ValueError("Сохраните точный исходный кадр по PTS перед разметкой")
    fit_geometry(c, asset["width"], asset["height"], state["fret_count"])
    if len(values) >= 100 and not any(v["id"] == c.id for v in values):
        raise ValueError("Не более 100 ключевых кадров на проект")
    existing = next((v for v in values if v["id"] == c.id), None)
    if existing and (existing["asset_id"], existing["track"]) != (c.asset_id, c.track):
        raise ValueError("Ключевой кадр принадлежит другому ресурсу или дорожке")
    if any(
        v["id"] != c.id
        and v["asset_id"] == c.asset_id
        and v["track"] == c.track
        and v["source_pts_us"] == c.source_pts_us
        for v in values
    ):
        raise ValueError("На этом PTS уже есть ключевой кадр; откройте его для изменения")
    state["vision"]["calibrations"] = sorted(
        [v for v in values if v["id"] != c.id] + [c.model_dump()], key=lambda v: v["source_pts_us"]
    )
    return state


def video_asset(state, asset_id):
    asset = next(
        (a for a in state["assets"] if a["id"] == asset_id and a["status"] == "ready" and a.get("has_video")),
        None,
    )
    if asset is None:
        raise ValueError("Выберите подготовленное видео")
    return asset


def vision_fingerprint(state, asset_id):
    asset = video_asset(state, asset_id)
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    data = {
        "algorithm": ALGORITHM,
        "asset": {k: asset[k] for k in ("id", "source_sha256", "offset_us", "scale")},
        "track": track["index"],
        "strings": len(track["tuning"]),
        "frets": state["fret_count"],
        "calibrations": [
            c
            for c in state.get("vision", {}).get("calibrations", [])
            if c["asset_id"] == asset_id and c["track"] == track["index"]
        ],
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def tracking_path(directory: Path, result_id):
    try:
        name = str(UUID(result_id))
    except (ValueError, TypeError, AttributeError) as error:
        raise FileNotFoundError("Трекинг не найден") from error
    return directory / "vision-tracks" / f"{name}.json"


def load_tracking(directory, result_id, state=None):
    result = json.loads(tracking_path(directory, result_id).read_text(encoding="utf8"))
    if state is not None:
        try:
            result["stale"] = result["input_fingerprint"] != vision_fingerprint(state, result["asset_id"])
            asset = video_asset(state, result["asset_id"])
            source = directory / "assets" / asset["id"] / asset["source_file"]
            stat = source.stat()
            result["stale"] |= result.get("source_signature") != {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        except (ValueError, StopIteration, OSError):
            result["stale"] = True
    return result


def export_vision_reports(directory, state):
    return [
        {k: v for k, v in load_tracking(directory, p.stem, state).items() if k != "frames"}
        for p in sorted((directory / "vision-tracks").glob("*.json"))
    ]


def sample_video_pts(asset, start_us, end_us, config, key_pts):
    """Fixed source-time clock, exact keys and both indexed boundary frames (inclusive)."""
    indexed = asset["frames_us"]
    lo, hi = bisect_left(indexed, start_us), bisect_right(indexed, end_us)
    if lo == hi:
        return []
    selected = {indexed[lo], indexed[hi - 1]}
    selected.update(p for p in key_pts if start_us <= p <= end_us)
    ticks = (end_us - start_us) * config.sample_fps // 1000000 + 1
    for tick in range(ticks):
        # ceil avoids floating point drift; forced keys never change this clock.
        due = start_us + (tick * 1000000 + config.sample_fps - 1) // config.sample_fps
        index = bisect_left(indexed, due, lo, hi)
        if index < hi:
            selected.add(indexed[index])
    return sorted(selected)


def iter_video(source, asset, start_us, end_us, config, key_pts, cancel, pixel_format="gray"):
    """Stream selected original PTS, retaining exact keyframes and bounded memory."""
    yield from iter_indexed_frames(
        source,
        asset["source_start_us"],
        start_us,
        end_us,
        sample_video_pts(asset, start_us, end_us, config, key_pts),
        cancel,
        max_width=config.max_width,
        pixel_format=pixel_format,
    )


def feature_mask(shape, matrix, calibration, corners, taper=0.0):
    height, width = shape
    mask = np.zeros(shape, np.uint8)
    board = project_points(matrix, plane_corners(calibration, taper))
    cv2.fillConvexPoly(mask, np.round(board * [width, height]).astype(np.int32), 255)
    base = np.asarray(corners)
    # Exclusions are attached to the keyframe's plane, not the whole image.
    warp, _ = cv2.findHomography(base, board, 0)
    for r in calibration.exclusions:
        polygon = project_points(
            warp, [[r.left, r.top], [r.right, r.top], [r.right, r.bottom], [r.left, r.bottom]]
        )
        cv2.fillConvexPoly(mask, np.round(polygon * [width, height]).astype(np.int32), 0)
    return cv2.erode(mask, np.ones((3, 3), np.uint8))


class BoardTracker:
    def __init__(self, config):
        self.config = config
        self.previous = self.points = self.matrix = self.calibration = None
        self.last_pts = None
        self.loss_reason = "До первого ключевого кадра"

    def reset(self, image, pts, calibration, fret_count):
        height, width = image.shape
        geometry = fit_geometry(calibration, width, height, fret_count)
        self.calibration, self.corners = calibration, geometry["corners"]
        self.matrix = np.asarray(geometry["matrix"])
        self.taper = geometry["plane_taper"]
        mask = feature_mask(image.shape, self.matrix, calibration, self.corners, self.taper)
        self.points = cv2.goodFeaturesToTrack(
            image, maxCorners=400, qualityLevel=0.01, minDistance=4, mask=mask, blockSize=5
        )
        self.previous, self.last_pts = image, pts
        if not geometry["valid"]:
            self.points = None
            self.loss_reason = "Калибровка не прошла проверку"
        elif self.points is None or len(self.points) < self.config.min_inliers:
            self.points = None
            self.loss_reason = "Мало видимых опорных точек; выберите другой кадр или область"
        return {
            "valid": geometry["valid"],
            "status": "keyframe",
            "matrix": geometry["matrix"] if geometry["valid"] else None,
            "reason": "Ручной ключевой кадр" if geometry["valid"] else self.loss_reason,
            "inliers": len(self.points) if self.points is not None else 0,
            "reprojection_px": 0,
            "geometry": geometry,
            "calibration_id": calibration.id,
            "plane_taper": self.taper,
        }

    def update(self, image, pts):
        if self.points is None:
            return self.lost(self.loss_reason)
        if image.shape != self.previous.shape or pts - self.last_pts > 250000:
            return self.lost("Разрыв кадров или смена разрешения")
        if self.config.keyframe_relative:
            # The reference image stays fixed. Each observation must stand on
            # its own, including the first valid one after a rejected pose.
            self.last_pts = pts
        params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }
        new, status, error = cv2.calcOpticalFlowPyrLK(self.previous, image, self.points, None, **params)
        if new is None:
            return self.lost("Optical flow не нашёл соответствий")
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(image, self.previous, new, None, **params)
        if back is None:
            return self.lost("Не пройдена обратная проверка движения")
        keep = (
            (status.ravel() > 0)
            & (reverse.ravel() > 0)
            & (error.ravel() < (25 if self.config.keyframe_relative else 30))
            & (np.linalg.norm(back - self.points, axis=2).ravel() < 1.5)
        )
        old, new = self.points[keep], new[keep]
        if len(new) < self.config.min_inliers:
            return self.lost("Мало опорных точек после проверки движения")
        if self.config.keyframe_relative:
            # Keep the keyframe's perspective. Fitting eight parameters to
            # motion at the narrow end alone makes the other end drift.
            transform, inliers = cv2.estimateAffinePartial2D(
                old,
                new,
                method=cv2.RANSAC,
                ransacReprojThreshold=self.config.ransac_px,
                maxIters=1000,
                confidence=0.995,
            )
            if (
                transform is None
                or abs(transform[0, 1]) > 0.16
                or not 0.9 < np.linalg.norm(transform[0, :2]) < 1.1
            ):
                return self.lost("Не удалось сопоставить гриф с ключевым кадром")
            movement = np.vstack((transform, [0.0, 0.0, 1.0]))
        else:
            movement, inliers = cv2.findHomography(
                old, new, cv2.RANSAC, self.config.ransac_px, maxIters=1000, confidence=0.995
            )
        if movement is None or inliers is None:
            return self.lost("Не удалось оценить плоскость грифа")
        good = inliers.ravel().astype(bool)
        reprojection = float(
            np.median(
                np.linalg.norm(
                    project_points(movement, old.reshape(-1, 2))[good] - new.reshape(-1, 2)[good], axis=1
                )
            )
        )
        height, width = image.shape
        scale = np.diag([width, height, 1.0])
        candidate = np.linalg.inv(scale) @ movement @ scale @ self.matrix
        candidate /= candidate[2, 2]
        # Compare the same calibrated physical rectangle before/after motion.
        plane = plane_corners(self.calibration, self.taper)
        before = project_points(self.matrix, plane) * [width, height]
        if self.config.keyframe_relative:
            left = (before[0] + before[3]) / 2
            axis = (before[1] + before[2]) / 2 - left
            along = (old.reshape(-1, 2)[good] - left) @ axis / max(float(axis @ axis), 1.0)
            if np.count_nonzero(along < 0.28) < 3 or np.count_nonzero(along > 0.72) < 3:
                return self.lost("Недостаточно совпадений по обоим краям грифа")
        try:
            after = project_points(candidate, plane) * [width, height]
        except ValueError:
            return self.lost("Недопустимая перспектива")
        area = abs(cv2.contourArea(after.astype(np.float32)))
        ratio = area / max(1, abs(cv2.contourArea(before.astype(np.float32))))
        spread = abs(cv2.contourArea(cv2.convexHull(new[good].astype(np.float32)))) / max(1, area)
        mask = feature_mask(image.shape, candidate, self.calibration, self.corners, self.taper)
        roi = image[mask > 0]
        blur = float(np.var(cv2.Laplacian(image, cv2.CV_32F)[mask > 0])) if len(roi) else 0.0
        if (
            good.sum() < self.config.min_inliers
            or good.mean() < 0.55
            or reprojection > self.config.ransac_px
            or spread < 0.08
            or not 0.65 < ratio < 1.5
            or not cv2.isContourConvex(after.astype(np.float32))
            or np.max(np.linalg.norm(after - before, axis=1)) > max(30, width * 0.15)
            or np.any(after < [-width * 0.05, -height * 0.05])
            or np.any(after > [width * 1.05, height * 1.05])
            or blur < self.config.blur_min
            or (len(roi) and np.mean(roi > 250) > 0.65)
        ):
            return self.lost(
                "Гриф закрыт, размыт или преобразование ненадёжно",
                inliers=int(good.sum()),
                reprojection_px=reprojection,
                blur=blur,
            )
        if not self.config.keyframe_relative:
            self.previous, self.points, self.matrix, self.last_pts = image, new[good], candidate, pts
        return {
            "valid": True,
            "status": "tracked",
            "matrix": candidate.tolist(),
            "reason": "LK + RANSAC от ключевого кадра" if self.config.keyframe_relative else "LK + RANSAC",
            "inliers": int(good.sum()),
            "reprojection_px": reprojection,
            "blur": blur,
            "calibration_id": self.calibration.id,
            "plane_taper": self.taper,
        }

    def lost(self, reason, **metrics):
        if not self.config.keyframe_relative:
            self.points = None
        self.loss_reason = reason
        return {"valid": False, "status": "lost", "matrix": None, "reason": reason, **metrics}


def run_tracking(store, state, asset_id, config, start_us, end_us, result_id, cancel, progress):
    if not 0 <= start_us < end_us <= 600000000:
        raise ValueError("Неверный участок видео")
    asset = video_asset(state, asset_id)
    source_start = max(0, math.ceil((start_us - asset["offset_us"]) / asset["scale"]))
    source_end = min(asset["duration_us"], math.ceil((end_us - asset["offset_us"]) / asset["scale"]))
    if source_start >= source_end:
        raise ValueError("Выбранный участок не пересекает видео")
    keys = [
        Calibration.model_validate(c)
        for c in state.get("vision", {}).get("calibrations", [])
        if c["asset_id"] == asset_id
        and c["track"] == state["selected_track"]
        and c["source_pts_us"] < source_end
    ]
    before = [k.source_pts_us for k in keys if k.source_pts_us <= source_start]
    decode_start = min(source_start, max(before)) if before else source_start
    keys = [k for k in keys if k.source_pts_us >= decode_start]
    if not keys or not 0 < source_end - decode_start <= 120000000:
        raise ValueError("Нужен ключевой кадр рядом с участком; анализ ограничен 120 секундами исходника")
    source = store.directory(state["id"]) / "assets" / asset_id / asset["source_file"]
    check_cancel(cancel)
    progress("validate", "Проверка исходного видео", 0, None)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            check_cancel(cancel)
            digest.update(chunk)
    if digest.hexdigest() != asset["source_sha256"]:
        raise ValueError("Исходное видео изменилось; импортируйте его повторно")
    source_stat = source.stat()
    fingerprint = vision_fingerprint(state, asset_id)
    key = hashlib.sha256(
        json.dumps([ALGORITHM, fingerprint, config.model_dump(), start_us, end_us], sort_keys=True).encode()
    ).hexdigest()
    cache = source.parent / "vision-cache" / f"{key}.json"
    from .cache import read_cache

    evidence = read_cache(cache, {"frames"})
    if evidence is not None:
        evidence["cache_hit"] = True
        progress("cache", "Найден готовый трекинг в кэше", 1, 1)
    else:
        tracker = BoardTracker(config)
        frames = []
        by_pts = {k.source_pts_us: k for k in keys}
        selected = sample_video_pts(asset, decode_start, source_end - 1, config, set(by_pts))
        total = len(selected)
        progress("tracking", "Обработка выбранных кадров (включая разгон от ключа)", 0, total)
        for processed, (pts, image) in enumerate(
            iter_video(source, asset, decode_start, source_end - 1, config, set(by_pts), cancel), 1
        ):
            if pts in by_pts:
                status = tracker.reset(image, pts, by_pts[pts], state["fret_count"])
            else:
                status = tracker.update(image, pts)
            time_us = round(pts * asset["scale"] + asset["offset_us"])
            if start_us <= time_us < end_us:
                frames.append(
                    {
                        **status,
                        "time_us": time_us,
                        "source_pts_us": pts,
                        "visual_weight": 1.0 if status["valid"] else 0.0,
                    }
                )
            if processed == 1 or processed % 15 == 0 or processed == total:
                progress("tracking", "Обработка выбранных кадров (включая разгон от ключа)", processed, total)
        if not frames:
            raise ValueError("В участке нет декодируемых кадров")
        for i, frame in enumerate(frames):
            frame["valid_until_us"] = min(
                end_us,
                round(asset["duration_us"] * asset["scale"] + asset["offset_us"]),
                frame["time_us"] + round(150000 * asset["scale"]),
                frames[i + 1]["time_us"] if i + 1 < len(frames) else end_us,
            )
        evidence = {"frames": frames, "cache_hit": False, "processed_frames": processed}
        check_cancel(cancel)
        cache.parent.mkdir(exist_ok=True)
        temp = cache.with_suffix(f".{uuid4()}.tmp")
        temp.write_text(json.dumps(evidence, allow_nan=False), encoding="utf8")
        temp.replace(cache)
    valid = sum(f["valid"] for f in evidence["frames"])
    valid_duration = sum(max(0, f["valid_until_us"] - f["time_us"]) for f in evidence["frames"] if f["valid"])
    source_frames_in_range = sum(
        start_us <= round(pts * asset["scale"] + asset["offset_us"]) < end_us for pts in asset["frames_us"]
    )
    result = {
        "schema_version": 1,
        "id": result_id,
        "algorithm": ALGORITHM,
        "created_at": utc_now(),
        "project_id": state["id"],
        "input_revision": state["revision"],
        "input_fingerprint": fingerprint,
        "asset_id": asset_id,
        "source_sha256": asset["source_sha256"],
        "source_signature": {"size": source_stat.st_size, "mtime_ns": source_stat.st_mtime_ns},
        "range": {"start_us": start_us, "end_us": end_us},
        "config": config.model_dump(),
        "cache_key": key,
        "calibrations": [k.model_dump() for k in keys],
        "summary": {
            "frames": len(evidence["frames"]),
            "valid_frames": valid,
            "coverage": valid / len(evidence["frames"]),
            "lost_frames": len(evidence["frames"]) - valid,
            "source_frames": len(asset["frames_us"]),
            "source_frames_in_range": source_frames_in_range,
            "valid_duration_us": valid_duration,
            "range_duration_us": end_us - start_us,
            "time_coverage": valid_duration / (end_us - start_us),
        },
        "warnings": [
            "Сетка показывает геометрию грифа, не доказывает контакт пальца со струной или правильность ноты."
        ],
        **evidence,
    }
    check_cancel(cancel)
    path = tracking_path(store.directory(state["id"]), result_id)
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(f".{uuid4()}.tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)
    return result


def automatic_tracking(store, state, audio_asset_id, config, start_us, end_us, cancel, progress):
    """Reuse a current covering result, or track from saved calibration in the analysis job."""
    directory = store.directory(state["id"])
    requested = config.video_asset_id
    preferred = None
    videos = [a for a in state["assets"] if a.get("has_video") and a["status"] == "ready"]
    if config.tracking_id:
        try:
            preferred = load_tracking(directory, config.tracking_id, state)
            if any(a["id"] == preferred["asset_id"] for a in videos):
                requested = requested or preferred["asset_id"]
        except (OSError, ValueError, KeyError, TypeError):
            preferred = None
    asset = next((a for a in videos if a["id"] == (requested or audio_asset_id)), None)
    if asset is None and requested is None and len(videos) == 1:
        asset = videos[0]
    if asset is None:
        return None, {"status": "no_video", "reason": "Выберите видео для анализа положения руки"}
    asset_id = asset["id"]
    context = {"asset_id": asset_id}
    left = max(start_us, asset["offset_us"])
    right = min(end_us, round(asset["offset_us"] + asset["scale"] * asset["duration_us"]))
    if right <= left:
        return None, {**context, "status": "outside_video", "reason": "Участок звука не пересекает видео"}

    def current(report):
        try:
            return (
                report is not None
                and not report["stale"]
                and report["asset_id"] == asset_id
                and report["range"]["start_us"] <= left
                and report["range"]["end_us"] >= right
                and isinstance(report["id"], str)
                and isinstance(report["created_at"], str)
                and isinstance(report["frames"], list)
                and isinstance(report["calibrations"], list)
            )
        except (KeyError, TypeError):
            return False

    if current(preferred):
        return preferred, {**context, "status": "reused", "tracking_id": preferred["id"]}
    results = []
    for path in (directory / "vision-tracks").glob("*.json"):
        check_cancel(cancel)
        try:
            report = load_tracking(directory, path.stem, state)
            if current(report):
                results.append(report)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if results:
        result = max(results, key=lambda r: r["created_at"])
        return result, {**context, "status": "reused", "tracking_id": result["id"]}
    keys = [
        c
        for c in state.get("vision", {}).get("calibrations", [])
        if c["asset_id"] == asset_id
        and c["track"] == state["selected_track"]
        and c["source_pts_us"] < (right - asset["offset_us"]) / asset["scale"]
    ]
    if not keys:
        return None, {
            **context,
            "status": "needs_calibration",
            "reason": "Добавьте ключевую разметку грифа на вкладке «Гриф» и повторите анализ.",
        }
    try:
        result = run_tracking(
            store, state, asset_id, TrackingConfig(), left, right, str(uuid4()), cancel, progress
        )
    except Cancelled:
        raise
    except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
        return None, {**context, "status": "tracking_unavailable", "reason": str(error)}
    return result, {**context, "status": "created", "tracking_id": result["id"]}


class VisionJobs:
    def __init__(self, store, executor, cancels, lock):
        self.store, self.executor, self.cancels, self.lock = store, executor, cancels, lock

    def start(self, project_id, asset_id, config, revision, key, start_us=None, end_us=None):
        with self.lock:
            state = self.store.get(project_id)
            request = hashlib.sha256(
                json.dumps(
                    [asset_id, config.model_dump(), revision, start_us, end_us], sort_keys=True
                ).encode()
            ).hexdigest()
            for old in self.store.jobs(project_id):
                if old.get("request_key") == key:
                    if old.get("request_digest") != request:
                        raise Conflict("Ключ запуска уже использован с другими параметрами")
                    return old
            if revision != state["revision"]:
                raise Conflict("Обновите ревизию проекта перед трекингом")
            if any(j["status"] in ("queued", "running") for j in self.store.jobs(project_id)):
                raise Conflict("Дождитесь текущей задачи или отмените её")
            video_asset(state, asset_id)
            import threading

            cancel = threading.Event()
            job = {
                "id": str(uuid4()),
                "kind": "vision",
                "asset_id": asset_id,
                "project_id": project_id,
                "project_revision": revision,
                "created_at": utc_now(),
                "status": "queued",
                "stage": "queued",
                "message": "Ожидание трекинга",
                "request_key": key,
                "request_digest": request,
            }
            self.cancels[job["id"]] = cancel
            self.store.put_job(project_id, job)
            self.executor.submit(
                self.run,
                job,
                state,
                config,
                state["range"]["start_us"] if start_us is None else start_us,
                state["range"]["end_us"] if end_us is None else end_us,
                cancel,
            )
            return job

    def run(self, job, state, config, start, end, cancel):
        from .media import Cancelled
        from .worker import execute

        def progress(stage, message, completed, total):
            job.update(
                status="running", stage=stage, message=message, completed_units=completed, total_units=total
            )
            self.store.put_job(state["id"], job)

        try:
            progress("starting", "Запуск отдельного процесса трекинга", 0, None)
            result = execute(
                run_tracking,
                (self.store, state, job["asset_id"], config, start, end, job["id"]),
                cancel,
                progress,
            )
            job.update(
                status="completed",
                stage="done",
                tracking_id=result["id"],
                cache_hit=result["cache_hit"],
                completed_units=1 if result["cache_hit"] else result["processed_frames"],
                total_units=1 if result["cache_hit"] else result["processed_frames"],
                stale=result["input_fingerprint"]
                != vision_fingerprint(self.store.get(state["id"]), job["asset_id"]),
                message=("Трекинг готов: использован кэш" if result["cache_hit"] else "Новый трекинг готов")
                + "; проверьте сетку и участки потери",
            )
        except Exception as error:  # noqa: BLE001 -- persist failures without modifying project edits
            job.update(status="cancelled" if isinstance(error, Cancelled) else "failed", message=str(error))
        finally:
            self.store.put_job(state["id"], job)
            self.cancels.pop(job["id"], None)
