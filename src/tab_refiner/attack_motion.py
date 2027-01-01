"""Weak longitudinal evidence from a repeated fingertip and its distal joint."""

import itertools
from bisect import bisect_left, bisect_right
from statistics import median

import numpy as np

from .audio import check_cancel
from .mediapipe_geometry import FINGERS, NeckProjection

VERSION = "attack-motion-1"


def motion_frames(item, inference, projected, profile):
    keys = {k["id"]: k for k in item["calibrations"]}
    records = []
    for f, detected, obs in zip(item["frames"], inference["frames"], projected["frames"], strict=True):
        raw = obs["raw"]
        tips = {}
        row = {k: f.get(k) for k in ("time_us", "source_pts_us", "calibration_id", "valid", "valid_until_us")}
        records.append({**row, "tips": tips, "hand": raw.get("handedness")})
        if "fretting_hand" not in raw or not f["valid"]:
            continue
        neck = NeckProjection(f, keys[f["calibration_id"]], item["width"], item["height"])
        hand = detected["hands"][profile][raw["fretting_hand"]]
        xy = neck.board(hand["points"])
        for name, t, j in FINGERS[1:]:
            # tip_candidates has already checked exclusion masks, fret length,
            # perpendicular string spacing and the uncertainty of this pose.
            pairs = [p for p in raw["tip_candidates"] if p["finger"] == name]
            if not pairs or max(xy[t, 0], xy[j, 0]) >= 1:
                continue
            gap = min(p["gap_px"] for p in pairs)

            def string_coordinate(y, strings=neck.strings):
                i = min(len(strings) - 2, max(0, bisect_right(strings, y) - 1))
                return round(float(i + (y - strings[i]) / (strings[i + 1] - strings[i])), 3)

            tips[name] = {
                "fret": round(float(-12 * np.log2(1 - xy[t, 0])), 3),
                "pos": string_coordinate(xy[t, 1]),
                "joint": string_coordinate(xy[j, 1]),
                "joint_fret": round(float(-12 * np.log2(1 - xy[j, 0])), 3),
                "gap": gap,
                "error": pairs[0]["uncertainty_px"],
                "pairs": [[p["physical_fret"], p["string"]] for p in pairs],
            }
    return records


def trajectory(window, candidate):
    """One continuous run spanning the audio attack, never a vote across a cut."""
    fret = candidate["physical_fret"]
    string = candidate["string"]
    best = None
    for finger in ("index", "middle", "ring", "little"):
        tips = [f["tips"].get(finger) for f in window]
        for i in range(len(tips) - 2):
            a, b, c = tips[i : i + 3]
            if not (a and b and c):
                continue
            frames = window[i : i + 3]
            if len({f["hand"] for f in frames}) != 1:
                continue
            if not frames[0]["dt"] <= 0 <= frames[-1]["dt"]:
                continue
            if not 45000 <= frames[-1]["dt"] - frames[0]["dt"] <= 190000:
                continue
            if any(right["dt"] - left["dt"] > 95000 for left, right in itertools.pairwise(frames)):
                continue

            def span(key, points=(a, b, c)):
                values = [p[key] for p in points]
                return max(values) - min(values)

            if span("fret") > 0.85 or span("joint_fret") > 1 or span("joint") > 1:
                continue
            hits = sum([fret, string] in p["pairs"] for p in (a, b, c))
            distance = abs(median(p["fret"] for p in (a, b, c)) - (fret - 0.5))
            if distance > 1.35:
                continue

            # Approach and release are only informative around a stable centre.
            def deviation(p):
                return abs(p["pos"] - (string - 1))

            if span("pos") > 0.85 or median(map(deviation, (a, b, c))) > 1:
                continue
            before = tips[i - 1] if i and window[i - 1]["hand"] == frames[0]["hand"] else None
            after = tips[i + 3] if i + 3 < len(tips) and window[i + 3]["hand"] == frames[0]["hand"] else None
            approach = bool(before and deviation(before) - deviation(b) > 0.5)
            release = bool(after and deviation(after) - deviation(b) > 0.5)
            weight = 0.05 if hits >= 2 else 0.025
            if hits >= 2 and (approach or release):
                weight += 0.01
            if best is None or weight > best["weight"]:
                best = {
                    "weight": weight,
                    "finger": finger,
                    "hits": hits,
                    "approach": approach,
                    "release": release,
                    "gap_px": min(p["gap"] for p in (a, b, c)),
                    "error_px": max(p["error"] for p in (a, b, c)),
                    "pts_us": [f["source_pts_us"] for f in frames],
                }
    return best


def attack_window(frames, times, onset, end):
    lo = bisect_left(times, onset - 105000)
    hi = bisect_right(times, min(onset + 120000, end - 1))
    rows = frames[lo:hi]
    if len(rows) < 3 or not all(f["valid"] for f in rows) or len({f["calibration_id"] for f in rows}) != 1:
        return []
    return [dict(f, dt=f["time_us"] - onset) for f in rows]


def departing_repeat(window, candidate, previous):
    """A repeated pitch may end with a slide already in progress at the attack."""
    fret, string = candidate["physical_fret"], candidate["string"]
    if not previous or {p["string"] for p in previous} != {string}:
        return None
    for old in previous:
        finger = old["finger"]
        if old["hits"] < 2 or old["fret"] != candidate["fret"]:
            continue
        for i in range(len(window) - 2):
            frames = window[i : i + 3]
            a, b, c = (f["tips"].get(finger) for f in frames)
            if not (a and b and c) or len({f["hand"] for f in frames}) != 1:
                continue
            if not -100000 <= frames[0]["dt"] < frames[1]["dt"] < 0 <= frames[-1]["dt"] <= 40000:
                continue
            if max(y["dt"] - x["dt"] for x, y in itertools.pairwise(frames)) > 75000:
                continue
            if [fret, string] not in a["pairs"] or abs(b["fret"] - fret) > 0.6:
                continue
            if any(abs(p["pos"] - string + 1) > 0.5 for p in (a, b, c)):
                continue
            movement = c["fret"] - b["fret"]
            if not (
                0.7 <= abs(movement) <= 1.8
                and movement * (b["fret"] - a["fret"]) > 0
                and movement * (c["joint_fret"] - b["joint_fret"]) > 0
            ):
                continue
            return {
                "weight": 0.05,
                "finger": finger,
                "hits": 1,
                "approach": False,
                "release": True,
                "gap_px": min(p["gap"] for p in (a, b, c)),
                "error_px": max(p["error"] for p in (a, b, c)),
                "pts_us": [f["source_pts_us"] for f in frames],
            }
    return None


def window_support(choices, windows, key):
    support = []
    for c in choices:
        for name, window in windows:
            motion = trajectory(window, c)
            if motion and window[0]["calibration_id"] == key:
                support.append(dict(motion, source=name, string=c["string"], fret=c["fret"]))
    if not support and len(windows) == 2 and all(w for _, w in windows):
        # Different crops may recover complementary observations. Require
        # repeated exact support and a continuously tracked neck.
        joined = sorted((f for _, w in windows for f in w if f["tips"]), key=lambda f: f["dt"])
        if all(f["calibration_id"] == key for f in joined):
            for c in choices:
                motion = trajectory(joined, c)
                if motion and motion["hits"] >= 2:
                    support.append(dict(motion, source="combined", string=c["string"], fret=c["fret"]))
    return support


def refine_path(segments, path, streams, search, cancel, *, provisional=frozenset()):
    """Use the same sequence solver with pitch and inclusion decisions frozen."""
    if not streams.get("base"):
        return path
    sources = [
        (name, streams[name], [f["time_us"] for f in streams[name]])
        for name in ("base", "dense")
        if streams.get(name)
    ]
    base = streams["base"]
    times = sources[0][2]
    active = False
    constrained = []
    for i, (segment, chosen) in enumerate(zip(segments, path, strict=True)):
        check_cancel(cancel)
        row = {**segment, "candidates": [chosen]}
        constrained.append(row)
        if (
            (segment.get("source_event_id") and segment.get("observation_id") not in provisional)
            or chosen["kind"] != "note"
            or segment.get("attack_group") is not None
        ):
            continue
        choices = [c for c in segment["candidates"] if c["kind"] == "note" and c["midi"] == chosen["midi"]]
        if len(choices) < 2 or any(not c["fret"] or c["components"].get("contact") for c in choices):
            continue
        start, end = segment["onset_us"], segment["offset_us"]
        windows = [(name, attack_window(frames, times, start, end)) for name, frames, times in sources]
        lo = max(0, bisect_right(times, start - 105000) - 1)
        hi = bisect_right(times, min(start + 120000, end - 1))
        poses = base[lo:hi]
        if (
            not poses
            or poses[0]["time_us"] > start
            or poses[-1]["valid_until_us"] <= start
            or not all(f["valid"] for f in poses)
            or len({f["calibration_id"] for f in poses}) != 1
            or any(a["valid_until_us"] < b["time_us"] for a, b in itertools.pairwise(poses))
        ):
            continue
        support = window_support(choices, windows, poses[0]["calibration_id"])
        if (
            not support
            and i
            and 0 < start - segments[i - 1]["onset_us"] <= 300000
            and path[i - 1].get("midi") == chosen["midi"]
        ):
            earlier = base[max(0, bisect_right(times, segments[i - 1]["onset_us"]) - 1) : hi]
            if any(
                not f["valid"] or f["calibration_id"] != poses[0]["calibration_id"] for f in earlier
            ) or any(a["valid_until_us"] < b["time_us"] for a, b in itertools.pairwise(earlier)):
                continue
            previous = segments[i - 1].get("motion")
            for name, window in windows:
                if not window or window[0]["calibration_id"] != poses[0]["calibration_id"]:
                    continue
                for c in choices:
                    motion = departing_repeat(window, c, previous)
                    if motion:
                        support.append(
                            dict(motion, source=name + "_release", string=c["string"], fret=c["fret"])
                        )
        if not support:
            continue
        segment["motion"] = support
        if len({s["string"] for s in support}) != 1:
            continue
        tip = max(support, key=lambda s: s["weight"])
        candidate = next(c for c in choices if c["string"] == tip["string"])
        if candidate["components"]["visual"] > 0 or chosen is candidate:
            continue
        if chosen["components"].get("fret_proximity"):
            continue
        candidate["components"]["motion"] = -tip["weight"]
        candidate["cost"] = sum(candidate["components"].values())
        row["candidates"].append(candidate)
        active = True
    if not active:
        return path
    steps = search(constrained, cancel, keep=1)[0]["steps"]
    return [row["candidates"][step["candidate_index"]] for row, step in zip(constrained, steps, strict=True)]
