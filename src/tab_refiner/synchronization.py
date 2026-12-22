"""Clock diagnostics; silence and first-attack evidence never rewrite GP rhythm."""

from collections import Counter
from itertools import combinations
from statistics import median

import numpy as np

from .domain import rational_value, score_time_us, validate_anchors
from .note_gaps import independent_attack


def activity_report(features, start_us, end_us):
    frames = features.get("frames", [])
    energies = [f["rms"] for f in frames if "rms" in f]
    threshold = (
        max(0.0003, min(float(np.quantile(energies, 0.1)) * 3, float(np.quantile(energies, 0.95)) * 0.06))
        if energies
        else 0.0003
    )
    quiet, active = [], None
    step = max(1, round(features.get("step_us", 10000)))
    for frame in frames:
        time = frame["time_us"]
        if not start_us <= time < end_us:
            continue
        low = "rms" in frame and frame["rms"] <= threshold
        if active and (not low or time > active[1] + step):
            if active[1] - active[0] >= 100000:
                quiet.append({"start_us": active[0], "end_us": active[1]})
            active = None
        if low:
            active = (active[0] if active else time, min(end_us, time + step))
    if active and active[1] - active[0] >= 100000:
        quiet.append({"start_us": active[0], "end_us": active[1]})
    first = next(
        (
            o
            for o in features["observations"]
            if (
                independent_attack(o)
                if "attack_evidence" in o
                else (
                    o.get("frames", 0) >= 5
                    and o["periodicity"] >= 0.85
                    and o["offset_us"] - o["onset_us"] >= 80000
                )
            )
        ),
        None,
    )
    return {
        "first_attack": {k: first[k] for k in ("id", "onset_us", "offset_us", "midi")} if first else None,
        "quiet_intervals": quiet,
        "quiet_threshold_rms": threshold,
        "quiet_duration_us": sum(i["end_us"] - i["start_us"] for i in quiet),
        "method": "RMS quiet intervals >=100ms; first sustained pitched observation, not instrument identity",
    }


def anchor_candidate(state, group, activity, start_us, end_us, tolerance_us):
    first = activity["first_attack"]
    if not first or group is None:
        return None
    # A cropped excerpt must not silently be called the beginning of the score.
    events = [e for e in state["score"].get("events", []) if e["track"] == state["selected_track"]]
    beat = rational_value(group["beat_position"])
    if events and beat != min(rational_value(e["beat_position"]) for e in events):
        return None
    nominal = score_time_us(beat, state["score"].get("tempo", []))
    if not start_us <= nominal < end_us:
        return None
    old = next((a for a in state["anchors"] if rational_value(a["beat"]) == beat), None)
    expected = old["time_us"] if old else nominal
    if abs(first["onset_us"] - expected) <= tolerance_us:
        return None
    candidate = {"beat": group["beat_position"], "time_us": first["onset_us"]}
    blocked = ""
    if old:
        blocked = "На этой доле уже есть ручной якорь; автоматическая замена запрещена"
    elif any("time" in e["locked_fields"] for e in group["members"]):
        blocked = "Время первой ноты закреплено вручную"
    else:
        try:
            validate_anchors([*state["anchors"], candidate])
        except ValueError as error:
            blocked = str(error)
    return {**candidate, "blocked": blocked, "observation_id": first["id"], "midi": first["midi"]}


def tempo_report(state, groups, observations, path):
    used = Counter(j for _, indexes in path for j in indexes)
    pairs = []
    tempo = state["score"].get("tempo", [])
    for index, indexes in path:
        if index is None or len(indexes) != 1 or used[indexes[0]] != 1:
            continue
        group, observation = groups[index], observations[indexes[0]]
        if observation["periodicity"] < 0.9 or abs(group["base_midi"] - observation["midi"]) > 2.5:
            continue
        pairs.append((score_time_us(rational_value(group["beat_position"]), tempo), observation["onset_us"]))
    if len(pairs) < 4 or pairs[-1][0] - pairs[0][0] < 1000000:
        return None
    # Bounded pairwise median; no unrestricted quadratic fit on long drafts.
    stride = max(1, (len(pairs) + 63) // 64)
    sampled = pairs[::stride]
    slopes = [
        (b[1] - a[1]) / (b[0] - a[0])
        for a, b in combinations(sampled, 2)
        if b[0] - a[0] >= 500000 and b[1] > a[1]
    ]
    if not slopes:
        return None
    scale = median(slopes)
    offset = median(y - x * scale for x, y in pairs)
    residual = float(np.quantile([abs(y - x * scale - offset) for x, y in pairs], 0.9))
    usable = 0.25 <= scale <= 4 and residual <= 150000
    bpm = tempo[0]["bpm"] if len(tempo) == 1 else None
    return {
        "duration_ratio": scale,
        "offset_us": round(offset),
        "residual_p90_us": round(residual),
        "pairs": len(pairs),
        "usable": usable,
        "gp_bpm": bpm,
        "recording_bpm": round(bpm / scale, 1) if usable and bpm else None,
        "approximate": True,
    }


def phrase_anchors(state, groups, observations, path, start_us, end_us):
    """Propose a recording clock only for a well supported, complete correspondence."""
    if state["anchors"] or state.get("timing") or not 4 <= len(groups) <= 64:
        return []
    if any("time" in fields for fields in state.get("locks", {}).values()) or any(
        "time" in e["locked_fields"] for g in groups for e in g["members"]
    ):
        return []
    written = state["score"].get("events")
    if written is not None and sum(len(g["members"]) for g in groups) != sum(
        e["track"] == state["selected_track"] for e in written
    ):
        return []
    chosen = [(i, js) for i, js in path if i is not None]
    if len(observations) > len(groups) * 1.5 or len(chosen) != len(groups):
        return []
    anchors = []
    for expected, (index, indexes) in enumerate(chosen):
        if index != expected or len(indexes) != 1:
            return []
        group, obs = groups[index], observations[indexes[0]]
        distance = abs(obs["midi"] - group["base_midi"])
        # A stable final octave discrepancy may be a wrong written fret;
        # only use it when the preceding phrase is already supported.
        octave_at_end = index == len(groups) - 1 and abs(distance - 12) <= 0.5 and obs["periodicity"] >= 0.97
        if obs["periodicity"] < 0.9 or (distance > 1.5 and not octave_at_end):
            return []
        time = obs["onset_us"]
        if not start_us <= time < end_us or (anchors and time - anchors[-1]["time_us"] < 50_000):
            return []
        anchors.append({"beat": group["beat_position"], "time_us": time})
    try:
        return validate_anchors(anchors)
    except ValueError:
        return []
