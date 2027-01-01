"""Bounded source-PTS sampling for ambiguous attacks. No extrapolated geometry."""

from bisect import bisect_left

import numpy as np

from .mediapipe_geometry import NeckProjection
from .vision import plane_point


def focused_roi(neck, region):
    lo = max(neck.lo, region["min_fret"] - 1)
    hi = min(neck.hi, region["max_fret"] + 1)
    if lo >= hi:
        return neck.roi()
    a, b, c, d = neck.pixels([plane_point(f, p, neck.taper) for f, p in ((lo, 0), (lo, 1), (hi, 0), (hi, 1))])
    center = (a + b + c + d) / 4
    thickness = max(np.linalg.norm(a - b), np.linalg.norm(c - d))
    extent = np.maximum(np.ptp([a, b, c, d], axis=0) / 2 + 1.35 * thickness, 2.6 * thickness)
    low = np.maximum(0, np.floor(center - extent)).astype(int)
    high = np.minimum(neck.size, np.ceil(center + extent)).astype(int)
    return [int(x) for x in (*low, *high)]


def extra_frames(item, pts, attacks, limit=128):
    """Select only decoded timestamps between two nearby good poses from the same key."""
    if limit <= 0:
        return []
    indexed = item["frames"]
    stamps = [f["time_us"] for f in indexed]
    keys = {k["id"]: k for k in item["calibrations"]}
    result = {}
    # Limit the number of observations per attack, independent of source FPS.
    for delta in (-35000, 35000, 85000, -80000, 0):
        for onset, region in attacks:
            target = onset + delta
            i = bisect_left(stamps, target)
            if i == 0 or i >= len(indexed):
                continue
            a, b = indexed[i - 1 : i + 1]
            if not (
                a["valid"]
                and b["valid"]
                and a["calibration_id"] == b["calibration_id"]
                and a["valid_until_us"] >= b["time_us"]
                and b["time_us"] - a["time_us"] <= 100000
            ):
                continue
            x, y = a["source_pts_us"], b["source_pts_us"]
            if b["time_us"] <= a["time_us"] or not 0 < y - x <= 100000:
                continue
            want = x + (y - x) * (target - a["time_us"]) / (b["time_us"] - a["time_us"])
            j = bisect_left(pts, want)
            choices = [t for t in pts[max(0, j - 2) : j + 2] if x < t < y]
            if not choices:
                continue
            t = min(choices, key=lambda p: abs(p - want))
            if t in result or abs(t - want) > 20000:
                continue
            u = (t - x) / (y - x)
            time = round(a["time_us"] + u * (b["time_us"] - a["time_us"]))
            matrices = [np.array(f["matrix"], float) for f in (a, b)]
            if any(abs(m[2, 2]) < 1e-8 for m in matrices):
                continue
            matrix = sum(weight * m / m[2, 2] for m, weight in zip(matrices, (1 - u, u), strict=True))
            f = {
                **a,
                "source_pts_us": t,
                "time_us": time,
                "valid_until_us": b["time_us"],
                "matrix": matrix.tolist(),
                "geometry_error_px": max(a["geometry_error_px"], b["geometry_error_px"]),
            }
            key = keys[a["calibration_id"]]
            neck = NeckProjection(f, key, item["width"], item["height"])
            corners = [plane_point(n, p, neck.taper) for n in (neck.lo, neck.hi) for p in (0, 1)]
            ends = [NeckProjection(v, key, *neck.size).pixels(corners) for v in (a, b)]
            shift = float(np.max(np.linalg.norm(ends[1] - ends[0], axis=1)))
            if shift > 0.025 * min(neck.size):
                continue
            f["geometry_error_px"] += shift * 0.2
            f["roi"] = focused_roi(neck, region) if region else neck.roi()
            result[t] = f
            if len(result) >= limit:
                break
        if len(result) >= limit:
            break
    return [result[t] for t in sorted(result)]


def ambiguous_attacks(state, observations):
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    result = set()
    for event in observations:
        if event.get("attack_group") is not None:
            continue
        frets = [round(event["midi"]) - pitch - track["capo"] for pitch in track["tuning"]]
        if 0 not in frets and sum(0 < f <= state["fret_count"] - track["capo"] for f in frets) > 1:
            result.add((event["onset_us"], event["offset_us"]))
    return sorted(result)


def uncertain_windows(model, fallback, events):
    from .fusion import combined_event_evidence

    times = [f["time_us"] for f in model["frames"]]
    attacks = []
    for start, end in events:
        if len(attacks) >= 128:
            break
        v = combined_event_evidence(model, times, start, end, fallback)
        if v["weight"] and v.get("detector") == "mediapipe":
            continue
        region = v if v["weight"] and v.get("detector") == "classical" else None
        if (
            not region
            and attacks
            and start - attacks[-1][0] < 300000
            and attacks[-1][1]
            and start - attacks[-1][1]["start_us"] < 300000
        ):
            # This only guides the crop. Re-detect on every image.
            region = attacks[-1][1]
        attacks.append((start, region))
    return attacks
