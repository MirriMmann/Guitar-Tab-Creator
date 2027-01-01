"""Map local hand landmarks onto the calibrated fretboard and retain uncertainty."""

import numpy as np

from tab_refiner.vision import fret_x, plane_point, project_points

from .hand_detector import PROTOCOL

FINGERS = (("thumb", 4, 3), ("index", 8, 7), ("middle", 12, 11), ("ring", 16, 15), ("little", 20, 19))
DISTAL = [index for _, tip, joint in FINGERS for index in (tip, joint)]


def contact(pairs=()):
    return {
        "status": "possible" if pairs else "unknown",
        "source": "mediapipe_landmark_proximity",
        "reason": "Повторяемая проекция кончика рядом со струной; физический контакт неизвестен"
        if pairs
        else "Недостаточно устойчивых проекций кончиков пальцев",
        "occluded_strings": [],
        "candidates": [{"string": string, "physical_fret": fret} for string, fret in sorted(pairs)],
    }


def unknown(reason, **diagnostics):
    return {"status": "unknown", "weight": 0.0, "reason": reason, "contact": contact(), **diagnostics}


def perpendicular_distance(direction, vector):
    return abs(float(direction[0] * vector[1] - direction[1] * vector[0])) / float(np.linalg.norm(direction))


class NeckProjection:
    """One original-image homography, including nonuniform strings and taper."""

    def __init__(self, frame, calibration, width, height):
        if not frame["valid"] or frame["matrix"] is None or frame["calibration_id"] != calibration["id"]:
            raise ValueError("No valid calibrated neck")
        self.matrix = np.asarray(frame["matrix"], dtype=np.float64)
        if self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all():
            raise ValueError("Invalid neck matrix")
        self.inverse = np.linalg.inv(self.matrix)
        self.size = np.asarray([width, height], dtype=np.float64)
        self.taper = float(frame.get("plane_taper", 0))
        fitted = [line["fret"] for line in calibration["frets"] if line["role"] == "fit"]
        self.lo, self.hi = min(fitted), max(fitted)
        self.edges = fret_x(np.arange(self.lo, self.hi + 1))
        self.strings = calibration["string_positions"]
        self.exclusions = calibration.get("exclusions", [])
        self.mirrored = calibration["mirrored"]
        self.expected_hand = "Left" if calibration["handedness"] == "right" else "Right"
        self.error_px = max(PROTOCOL["geometry_error_floor_px"], float(frame.get("geometry_error_px", 0.0)))
        if not np.isfinite(self.error_px):
            raise ValueError("Invalid geometry uncertainty")

    def board(self, image_points):
        points = project_points(self.inverse, image_points)
        width = 1 + self.taper * points[:, 0]
        if np.any(width <= 1e-8):
            raise ValueError("Projection leaves the usable fretboard plane")
        points[:, 1] /= width
        return points

    def pixels(self, points):
        return project_points(self.matrix, points) * self.size

    def roi(self):
        corners = self.pixels(
            [
                plane_point(f, p, self.taper)
                for f, p in ((self.lo, 0), (self.lo, 1), (self.hi, 0), (self.hi, 1))
            ]
        )
        neck_width = max(np.linalg.norm(corners[0] - corners[1]), np.linalg.norm(corners[2] - corners[3]))
        margin = max(
            PROTOCOL["roi_margin_neck_widths"] * neck_width, PROTOCOL["roi_min_image_margin"] * min(self.size)
        )
        first = np.maximum(0, np.floor(corners.min(axis=0) - margin)).astype(int)
        last = np.minimum(self.size, np.ceil(corners.max(axis=0) + margin)).astype(int)
        if np.any(last <= first):
            raise ValueError("Empty fretboard ROI")
        return [int(first[0]), int(first[1]), int(last[0]), int(last[1])]

    def usable(self, points):
        keep = np.all((points >= 0) & (points <= 1), axis=1)
        for rect in self.exclusions:
            keep &= ~(
                (rect["left"] <= points[:, 0])
                & (points[:, 0] <= rect["right"])
                & (rect["top"] <= points[:, 1])
                & (points[:, 1] <= rect["bottom"])
            )
        return keep

    def inside_frets(self, x):
        return (self.edges[0] <= x) & (x < self.edges[-1])

    def fret_cells(self, point):
        # Project a small source-pixel uncertainty cross, retaining both cells
        # when it crosses a calibrated fret line. Never extrapolate beyond keys.
        delta = self.error_px / self.size
        probes = point + np.array([[0, 0], [-delta[0], 0], [delta[0], 0], [0, -delta[1]], [0, delta[1]]])
        coords = self.board(probes)
        if not self.inside_frets(coords[0, 0]):
            return []
        low, high = coords[:, 0].min(), coords[:, 0].max()
        indices = np.flatnonzero((self.edges[:-1] <= high) & (self.edges[1:] >= low))
        return [self.lo + int(index) + 1 for index in indices] if len(indices) <= 2 else []

    def tip_location(self, point):
        if not self.usable(np.asarray([point]))[0]:
            return None
        x, position = self.board([point])[0]
        margin = PROTOCOL["tip_band_margin"]
        if not self.inside_frets(x) or not -margin <= position <= 1 + margin:
            return None
        return x, position, self.fret_cells(point)

    def tip_frets(self, point, finger):
        # A fret cell may be resolved even when the transverse uncertainty
        # precludes a specific string. Keep the two observations separate.
        location = self.tip_location(point)
        if location is None:
            return []
        _, position, cells = location
        candidates = []
        for fret in cells:
            first, last = self.pixels(
                [plane_point(boundary, np.clip(position, 0, 1), self.taper) for boundary in (fret - 1, fret)]
            )
            if np.linalg.norm(last - first) >= PROTOCOL["min_fret_length_px"]:
                candidates.append(
                    {"finger": finger, "physical_fret": fret, "string_position": float(position)}
                )
        return candidates

    def tip_pairs(self, point, finger):
        location = self.tip_location(point)
        if location is None:
            return []
        x, _, cells = location
        pairs = []
        source_point = point * self.size
        for fret in cells:
            physical_x = np.clip(x, float(fret_x(fret - 1)), float(fret_x(fret)))
            cross = self.pixels([[physical_x, p * (1 + self.taper * physical_x)] for p in self.strings])
            for index, string_position in enumerate(self.strings):
                first, last = self.pixels(
                    [
                        plane_point(fret - 1, string_position, self.taper),
                        plane_point(fret, string_position, self.taper),
                    ]
                )
                direction = last - first
                length = float(np.linalg.norm(direction))
                if length < PROTOCOL["min_fret_length_px"]:
                    continue
                gap = min(
                    perpendicular_distance(direction, cross[other] - cross[index])
                    for other in (index - 1, index + 1)
                    if 0 <= other < len(cross)
                )
                if (
                    gap < PROTOCOL["min_string_gap_px"]
                    or self.error_px > gap * PROTOCOL["max_geometry_error_gap_fraction"]
                ):
                    continue
                distance = perpendicular_distance(direction, source_point - first)
                if distance <= gap * PROTOCOL["tip_line_gap_fraction"] + self.error_px:
                    pairs.append(
                        {
                            "finger": finger,
                            "string": index + 1,
                            "physical_fret": fret,
                            "distance_px": round(distance, 3),
                            "gap_px": round(gap, 3),
                            "uncertainty_px": round(self.error_px, 3),
                        }
                    )
        return pairs

    def role(self, hands):
        """Only the hand with sufficient distal landmarks at the calibrated neck can qualify."""
        candidates = []
        roles = []
        for index, hand in enumerate(hands):
            points = np.asarray(hand["points"], dtype=np.float64)
            if points.shape != (21, 2) or len(hand["in_input"]) != 21 or not np.isfinite(points).all():
                raise ValueError("Invalid model hand geometry")
            label = hand["label"]
            anatomical = {"Left": "Right", "Right": "Left"}.get(label, label) if self.mirrored else label
            usable = np.asarray(hand["in_input"], dtype=bool) & self.usable(points)
            try:
                coords = self.board(points)
            except ValueError:
                roles.append(
                    {
                        "index": index,
                        "label": anatomical,
                        "label_score": hand["label_score"],
                        "near_distal": 0,
                    }
                )
                continue
            distal = coords[DISTAL]
            near_band = (
                usable[DISTAL]
                & (distal[:, 1] >= -PROTOCOL["hand_band_margin"])
                & (distal[:, 1] <= 1 + PROTOCOL["hand_band_margin"])
            )
            in_neck = near_band & self.inside_frets(distal[:, 0])
            count = int(in_neck.sum())
            roles.append(
                {
                    "index": index,
                    "label": anatomical,
                    "label_score": hand["label_score"],
                    "near_distal": count,
                }
            )
            if count >= PROTOCOL["min_near_distal_landmarks"]:
                candidates.append((index, points, coords, usable, in_neck, near_band))
        diagnostics = {
            "detected_hands": len(hands),
            "roles": roles,
            "role_candidates": len(candidates),
            "expected_hand": self.expected_hand,
        }
        if len(candidates) != 1:
            return unknown("Нет единственной руки у размеченного грифа", **diagnostics)
        index, points, coords, usable, in_neck, near_band = candidates[0]
        diagnostics.update(
            fretting_hand=index,
            handedness=roles[index]["label"],
            handedness_score=roles[index]["label_score"],
        )
        tips, frets = {}, {}
        for finger, tip, joint in FINGERS:
            if not usable[tip] or not usable[joint]:
                continue
            pad = points[tip] + PROTOCOL["pad_fraction_toward_joint"] * (points[joint] - points[tip])
            for point in (points[tip], pad):
                for candidate in self.tip_frets(point, finger):
                    frets.setdefault((finger, candidate["physical_fret"]), candidate)
                for candidate in self.tip_pairs(point, finger):
                    key = (finger, candidate["string"], candidate["physical_fret"])
                    if key not in tips or candidate["distance_px"] < tips[key]["distance_px"]:
                        tips[key] = candidate
        diagnostics["tip_candidates"] = list(tips.values())
        diagnostics["fret_candidates"] = list(frets.values())
        if np.any(near_band & ~in_neck):
            return unknown("Часть пальцев выходит за размеченные лады", outside_neck=True, **diagnostics)
        cells = np.searchsorted(self.edges, coords[DISTAL][in_neck, 0], side="right") + self.lo
        lo, hi = max(self.lo, int(cells.min()) - 1), min(self.hi, int(cells.max()) + 1)
        if hi - lo > PROTOCOL["max_range_width_frets"]:
            return unknown("Слишком широкий диапазон руки", **diagnostics)
        return {
            "status": "candidate",
            "weight": 0.0,
            "min_fret": lo,
            "max_fret": hi,
            "reason": "Проекция ключевых точек пальцев на размеченные лады",
            "contact": contact(),
            **diagnostics,
        }


def tip_keys(estimate):
    return {(p["finger"], p["string"], p["physical_fret"]) for p in estimate.get("tip_candidates", [])}


def fret_keys(estimate):
    return {(p["finger"], p["physical_fret"]) for p in estimate.get("fret_candidates", [])}


class TemporalLandmarks:
    """A missing frame, hand, calibration or changed position resets all evidence."""

    def __init__(self):
        self.previous = None

    def update(self, raw, frame):
        if not frame["valid"] or frame["matrix"] is None:
            self.previous = None
            return unknown("Потеря геометрии грифа")
        if raw["status"] != "candidate":
            self.previous = None
            return unknown(raw["reason"])
        previous = self.previous
        self.previous = (raw, frame)
        if previous is None:
            return unknown("Нужен соседний свежий кадр руки")
        older, prior = previous
        continuous = (
            prior.get("calibration_id") == frame.get("calibration_id")
            and prior["valid_until_us"] >= frame["time_us"]
            and 0 < frame["source_pts_us"] - prior["source_pts_us"] <= PROTOCOL["max_frame_gap_us"]
        )
        label_changed = (
            older["handedness"] != raw["handedness"]
            and min(older["handedness_score"], raw["handedness_score"])
            >= PROTOCOL["hand_label_consistency_score"]
        )
        range_changed = any(
            abs(older[key] - raw[key]) > PROTOCOL["max_range_change_frets"]
            for key in ("min_fret", "max_fret")
        )
        lo, hi = min(older["min_fret"], raw["min_fret"]), max(older["max_fret"], raw["max_fret"])
        if not continuous or label_changed or range_changed or hi - lo > PROTOCOL["max_range_width_frets"]:
            return unknown("Разрыв, смена руки или изменение позиции")
        shared = tip_keys(older) & tip_keys(raw)
        tips = [
            p
            for p in raw["tip_candidates"]
            if (p["finger"], p["string"], p["physical_fret"]) in shared and lo <= p["physical_fret"] <= hi
        ]
        pairs = {(p["string"], p["physical_fret"]) for p in tips}
        shared_frets = fret_keys(older) & fret_keys(raw)
        frets = [
            p
            for p in raw.get("fret_candidates", [])
            if (p["finger"], p["physical_fret"]) in shared_frets and lo <= p["physical_fret"] <= hi
        ]
        return {
            "status": "visible_range",
            "weight": 0.5,
            "min_fret": lo,
            "max_fret": hi,
            "reason": "Согласованная область руки по MediaPipe",
            "handedness": raw["handedness"],
            "contact": contact(pairs if len(pairs) <= 6 else ()),
            "stable_tips": tips,
            "stable_frets": frets,
        }


def project_recording(item, inference, profile):
    frames = item["frames"]
    keys = {key["id"]: key for key in item["calibrations"]}
    records = []
    temporal = TemporalLandmarks()
    for frame, result in zip(frames, inference["frames"], strict=True):
        if frame["source_pts_us"] != result["source_pts_us"]:
            raise ValueError("Landmark time differs from tracked source frame")
        raw = unknown("Потеря геометрии или исходного кадра")
        if frame["valid"] and frame["matrix"] is not None and result["decoded"]:
            projection = NeckProjection(frame, keys[frame["calibration_id"]], item["width"], item["height"])
            raw = projection.role(result["hands"][profile])
        estimate = temporal.update(raw, frame)
        records.append(
            {
                **estimate,
                "raw": raw,
                **{
                    name: frame.get(name)
                    for name in ("time_us", "source_pts_us", "valid_until_us", "calibration_id")
                },
            }
        )
    return {"frames": records, "algorithm": f"mediapipe-hand-{profile}-v2"}
