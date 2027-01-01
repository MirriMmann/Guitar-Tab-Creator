"""Offline, zero-authority single-camera controls for issue 19."""

from bisect import bisect_left, bisect_right
from statistics import median
from threading import Event

import cv2
import numpy as np

from benchmarks.atlas.optical import vibration_control
from tab_refiner.mediapipe_geometry import NeckProjection
from tab_refiner.video_frames import iter_indexed_frames
from tab_refiner.vision import plane_point


def optical_trace(gray, neck):
    """Subpixel transverse ridge and inter-string control at the body end."""
    lo, hi = neck.hi - 2, neck.hi
    corners = neck.pixels([plane_point(x, y, neck.taper) for x in (lo, hi) for y in (0, 1)])
    a, b, c, d = corners
    gap = min(np.linalg.norm(a - b), np.linalg.norm(c - d)) / (len(neck.strings) - 1)
    if gap < 5 or neck.error_px > 0.45 * gap:
        return None
    y = np.array(neck.strings)[:, None, None]
    # Compare a narrow normal profile with the next inter-string profile.
    offsets = np.linspace(-0.32, 0.32, 13)[None, :, None] / (len(y) - 1)
    axis = np.linspace(0.1, 0.9, 24)[None, None, :, None]

    def sample(transverse):
        v = transverse[..., None]
        coords = ((1 - v) * a + v * b) * (1 - axis) + ((1 - v) * c + v * d) * axis
        if np.any(coords < 0) or np.any(coords >= neck.size - 1):
            return None
        grid = coords.astype(np.float32).reshape(-1, len(axis[0, 0]), 2)
        return (
            cv2.remap(gray, grid, None, cv2.INTER_LINEAR).reshape(len(y), -1, len(axis[0, 0])).astype(float)
        )

    def ridge(profile):
        intensity = np.abs(profile - np.median(profile, axis=1, keepdims=True))
        return (np.sum(intensity * offsets, axis=(1, 2)) / (intensity.sum(axis=(1, 2)) + 1e-6)).tolist()

    lanes = sample(y + offsets)
    bg = sample(y + offsets + 0.5 / (len(y) - 1))
    if lanes is None or bg is None or np.median(np.ptp(lanes, axis=1)) < 8:
        return None
    # Uncalibrated picking region. A motion proxy only, never a string label.
    center = (c + d) / 2
    direction = center - (a + b) / 2
    unit = direction / np.linalg.norm(direction)
    length = np.linalg.norm(d - c)
    base = center + unit * length * 1.8
    bands = np.linspace(-0.45, 0.45, 9)[None, :, None] / (len(y) - 1)
    coords = (
        base
        + (y + bands - 0.5)[..., None] * (d - c)
        + np.linspace(-1, 1, 48)[None, None, :, None] * unit * length
    )
    pick = None
    if np.all(coords >= 0) and np.all(coords < neck.size - 1):
        pick = (
            cv2.remap(gray, coords.astype(np.float32).reshape(-1, 48, 2), None, cv2.INTER_LINEAR)
            .reshape(len(y), -1)
            .astype(float)
        )
    return ridge(lanes), ridge(bg), pick, round(float(gap), 2)


def trace(source, item, pts):
    frames = item["frames"]
    stamps = [f["source_pts_us"] for f in frames]
    keys = {k["id"]: k for k in item["calibrations"]}
    prev = None
    rows = {}
    for t, image in iter_indexed_frames(
        source, item["source_start_us"], pts[0], pts[-1], pts, Event(), pixel_format="gray"
    ):
        i = bisect_right(stamps, t) - 1
        if not 0 <= i < len(frames) - 1:
            continue
        f, g = frames[i : i + 2]
        if not (
            f["valid"]
            and g["valid"]
            and f["calibration_id"] == g["calibration_id"]
            and stamps[i + 1] - stamps[i] <= 100000
        ):
            continue
        u = (t - stamps[i]) / (stamps[i + 1] - stamps[i])
        pose = {**f, "matrix": (1 - u) * np.array(f["matrix"]) + u * np.array(g["matrix"])}
        neck = NeckProjection(pose, keys[f["calibration_id"]], item["width"], item["height"])
        measured = optical_trace(image, neck)
        if measured is None:
            continue
        ridge, bg, pick, gap = measured
        motion = None
        if (
            pick is not None
            and prev
            and prev[1] is not None
            and 0 < t - prev[0] < 40000
            and prev[2] == f["calibration_id"]
        ):
            motion = np.abs(pick - prev[1]).mean(axis=1).tolist()
        rows[t] = (ridge, bg, motion, gap, f["calibration_id"])
        prev = t, pick, f["calibration_id"]
    return rows


def lag_summary(offsets):
    if not offsets:
        return {"samples": 0}
    lag = median(offsets)
    mad = median(abs(t - lag) for t in offsets)
    return {
        "samples": len(offsets),
        "median_us": round(lag),
        "mad_us": round(mad),
        "consistent": len(offsets) >= 6 and mad <= 25000,
    }


def controls(rows, pts, notes):
    """Best-string predictions indexed by observation, with no access to GP."""
    first = min(n["onset_us"] for n in notes)

    def window(i):
        ts = pts[i : i + 12]
        if len(ts) != 12 or not all(t in rows for t in ts) or len({rows[t][-1] for t in ts}) != 1:
            return None
        return ts

    quiet = [w for i in range(0, max(0, bisect_left(pts, first - 150000) - 11), 12) if (w := window(i))]
    offsets = {}
    votes = {}
    for n in notes:
        t = n["onset_us"]
        around = [
            p
            for p in pts[bisect_left(pts, t - 90000) : bisect_right(pts, t + 90000)]
            if p in rows and rows[p][2]
        ]
        result = {}
        if len(around) >= 5 and len({rows[p][-1] for p in around}) == 1:
            amps = [max(rows[p][2]) for p in around]
            peak = around[int(np.argmax(amps))]
            if max(amps) > max(4, median(amps) * 1.5) and peak not in (around[0], around[-1]):
                offsets[t] = peak - t
                result["pick"] = int(np.argmax(rows[peak][2])) + 1
        current = window(bisect_left(pts, t))
        if current and quiet:
            batch = [w for w in quiet if rows[w[0]][-1] == rows[current[0]][-1]] + [current]

            def samples(k, tables=batch):
                return [[rows[p][k] for p in w] for w in tables]

            test = vibration_control(
                batch, samples(0), samples(1), [True] * (len(batch) - 1) + [False], [n["midi"]]
            )
            if test:
                for key in ("matched", "amplitude"):
                    power = test[key][-1, :, 0]
                    if power.max() > 0 and np.count_nonzero(power == power.max()) == 1:
                        result[key] = int(np.argmax(power)) + 1
        votes[n["observation_id"]] = result
    return {
        "frames": len(rows),
        "gap_px": median(r[3] for r in rows.values()) if rows else None,
        "quiet_windows": len(quiet),
        "motion_lag": lag_summary(list(offsets.values())),
        "votes": votes,
    }
