"""Bounded, optional whole-fragment alternatives on the frozen transcription."""

from collections import Counter

MAX_NOTES = 6
GAP_US = 500_000
MAX_PENALTY = 0.10


def position(n):
    return {k: n[k] for k in ("midi", "string", "fret")}


def hand(n):
    visual = n.get("visual") or {}
    if not visual.get("weight") or "min_fret" not in visual:
        return None
    return (visual["min_fret"] + visual["max_fret"]) / 2


def contextual_cost(prior, row, a, b):
    """Small transition adjustment. Observed jumps remain possible."""
    if not a["fret"] or not b["fret"]:
        return 0
    gap = row["onset_us"] - prior["offset_us"]
    if gap >= GAP_US:
        return 0
    shift = b["fret"] - a["fret"]
    adjustment = 0
    if row["hand"] is not None and prior["hand"] is not None:
        observed = row["hand"] - prior["hand"]
        if abs(observed) >= 2 and abs(shift - observed) <= 1:
            adjustment -= 0.035
        elif abs(observed) < 1 and abs(shift) > 4:
            adjustment += 0.025
    if a["string"] == b["string"]:
        if shift == 0:
            adjustment -= 0.012
        elif gap < -35_000:
            adjustment += 0.04
    if row["motif"] and a["direction"] != b["direction"]:
        adjustment += 0.015
    return adjustment


def alternatives(note, locked):
    if (
        note.get("attack_group") is not None
        or note.get("review")
        or note.get("pitch_disagreement")
        or note.get("source_event_id") in locked
        or note["cost_components"].get("contact")
        or note["cost_components"].get("motion")
    ):
        return {}
    base = sum(note["cost_components"].values())
    return {
        a["string"] - note["string"]: a
        for a in note["alternatives"]
        if a["midi"] == note["midi"]
        and abs(a["string"] - note["string"]) == 1
        and a["cost"] - base <= MAX_PENALTY
    }


def motifs(notes):
    shapes = {}
    for i in range(2, len(notes)):
        a, b, c = notes[i - 2 : i + 1]
        if c["onset_us"] - a["onset_us"] < 1_200_000 and not any(n.get("attack_group") for n in (a, b, c)):
            shapes[i] = (b["midi"] - a["midi"], c["midi"] - b["midi"])
    counts = Counter(shapes.values())
    return {j for i, shape in shapes.items() if counts[shape] > 1 for j in (i - 1, i)}


def fragment_plans(notes, cancel, *, locked=(), context=True):
    """Disjoint actions, each with the current route and up to two adjacent-string routes."""
    from .audio import check_cancel
    from .fusion import search_paths

    # A partial selection must remain playable even if every neighbour stays put.
    # Do not put two attacks on a still occupied string, including held chord voices.
    options = [alternatives(n, locked) for n in notes]
    next_attack = {}
    for i in reversed(range(len(notes))):
        n = notes[i]
        if i and notes[i - 1]["onset_us"] == n["onset_us"]:
            options[i] = options[i - 1] = {}
        for d, c in list(options[i].items()):
            if next_attack.get(c["string"], n["offset_us"]) < n["offset_us"]:
                del options[i][d]
        next_attack[n["string"]] = n["onset_us"]
    held_until = {}
    for choices, n in zip(options, notes, strict=True):
        for direction, candidate in list(choices.items()):
            if held_until.get(candidate["string"], 0) > n["onset_us"]:
                del choices[direction]
        held_until[n["string"]] = max(n["offset_us"], held_until.get(n["string"], 0))
    repeated = motifs(notes)
    result = []
    start = 0
    while start < len(notes):
        check_cancel(cancel)
        directions = set(options[start])
        end = start + 1
        while directions and end < min(len(notes), start + MAX_NOTES):
            a, b = notes[end - 1 : end + 1]
            if (
                b["onset_us"] <= a["onset_us"]
                or b["onset_us"] - a["offset_us"] >= GAP_US
                or b["offset_us"] - notes[start]["onset_us"] > 4_000_000
                or not directions.intersection(options[end])
            ):
                break
            directions.intersection_update(options[end])
            end += 1
        if end - start < 2:
            start += 1
            continue
        # Fix one neighbouring attack on either side to include both boundary transitions.
        lo = start - 1 if start and not notes[start - 1].get("attack_group") else start
        hi = end + 1 if end < len(notes) and not notes[end].get("attack_group") else end
        rows = []
        for i in range(lo, hi):
            n = notes[i]
            comp = n["cost_components"]
            weak = sum(comp.get(k, 0) for k in ("visual", "fret_proximity"))
            # Historical captures lack the alternative's weak contribution.
            # Strip both sides together or leave both intact.
            if start <= i < end and any("weak" not in options[i][d] for d in directions):
                weak = 0
            original = {**position(n), "cost": sum(comp.values()), "weak": weak}
            candidates = [dict(original, kind="note", direction=0)]
            if start <= i < end:
                strip = all("weak" in options[i][d] for d in directions)
                for d in sorted(directions):
                    alt = options[i][d]
                    candidates.append(dict(alt, kind="note", direction=d, weak=alt["weak"] if strip else 0))
            # No simultaneous voices in a block. All frets have the same capo offset.
            for candidate in candidates:
                candidate["physical_fret"] = candidate["fret"]
            rows.append(
                {
                    "onset_us": n["onset_us"],
                    "offset_us": n["offset_us"],
                    "hand": hand(n),
                    "motif": i in repeated,
                    "inside": start <= i < end,
                    "candidates": candidates,
                }
            )

        def compare(block, adjustment, index=start - lo, count=end - start):
            paths = search_paths(block, cancel, keep=3, fragment_cost=adjustment)
            costs = {
                block[index]["candidates"][p["steps"][index]["candidate_index"]]["direction"]: p["cost"]
                for p in paths
            }
            return {d: round((v - costs[0]) / count, 6) for d, v in costs.items() if d}

        margins = compare(rows, contextual_cost if context else neutral_cost)
        stripped = [
            {
                **row,
                "hand": None,
                "candidates": [{**c, "cost": c["cost"] - c.get("weak", 0)} for c in row["candidates"]],
            }
            for row in rows
        ]
        control = compare(stripped, contextual_cost if context else neutral_cost)
        routes = []
        for direction, margin in sorted(margins.items(), key=lambda item: item[1]):
            if margin > MAX_PENALTY:
                continue
            routes.append(
                {
                    "margin": margin,
                    "unstable": (margin < 0) != (control[direction] < 0),
                    "positions": [position(options[i][direction]) for i in range(start, end)],
                }
            )
        if routes:
            result.append(
                {
                    "observation_id": notes[start]["observation_id"],
                    "onset_us": notes[start]["onset_us"],
                    "offset_us": max(n["offset_us"] for n in notes[start:end]),
                    "original": [
                        {**position(n), "observation_id": n["observation_id"], "onset_us": n["onset_us"]}
                        for n in notes[start:end]
                    ],
                    "routes": routes,
                }
            )
        start = end
    return sorted(
        result, key=lambda f: (not f["routes"][0]["unstable"], f["routes"][0]["margin"], f["onset_us"])
    )


def neutral_cost(*_):
    return 0
