"""Use a repeated string crossing to disambiguate an open note inside a held hand position."""

from collections import defaultdict

MAX_STEP_US = 500_000
MAX_SPAN = 4


def bridge(window, capo, provisional):
    left, note, right = window
    if (
        note["fret"] != 0
        or not left["fret"]
        or not right["fret"]
        or note.get("review")
        or note.get("motion")
        or (left.get("review") and right.get("review"))
        or (note.get("attack_evidence") or {}).get("status") != "supported"
        or any(note["cost_components"].get(k) for k in ("contact", "motion", "fret_proximity", "visual"))
    ):
        return None
    for n in window:
        visual = n.get("visual") or {}
        if (
            n.get("attack_group") is not None
            or n.get("pitch_disagreement")
            or (n.get("source_event_id") and n["observation_id"] not in provisional)
            or visual.get("source") != "automatic_visible_range"
            or visual.get("window") != "attack"
            or visual.get("model_range_unknown")
            or not visual.get("weight")
        ):
            return None
    if any(
        a["offset_us"] > b["onset_us"] or not 0 < b["onset_us"] - a["onset_us"] <= MAX_STEP_US
        for a, b in ((left, note), (note, right))
    ):
        return None
    # The open string would leave the two neighbouring strings and immediately return.
    strings = {left["string"], right["string"]}
    if len(strings) != 2 or max(strings) - min(strings) != 1 or note["string"] in strings:
        return None
    low = max(n["visual"]["min_fret"] for n in window)
    high = min(n["visual"]["max_fret"] for n in window)
    if not all(low <= n["fret"] + capo <= high for n in (left, right)):
        return None
    base = sum(note["cost_components"].values())
    matches = []
    for c in note["alternatives"]:
        if c["midi"] != note["midi"]:
            continue
        if c["cost"] < base:
            return None
        frets = (left["fret"], c["fret"], right["fret"])
        if (
            c["cost"] == base
            and not c.get("weak")
            and c["string"] in strings
            and c["fret"] > 0
            and low <= c["fret"] + capo <= high
            and max(frets) - min(frets) <= MAX_SPAN
        ):
            matches.append(c)
    if len(matches) == 1:
        return matches[0]


def repeated_positions(notes, *, capo=0, provisional=frozenset()):
    """Require a second non-overlapping instance of the same two-note motion.

    Decide on the frozen sequence. A correction never supplies evidence for another.
    """
    groups = defaultdict(list)
    offers = {}
    held_until = -1
    for i in range(1, len(notes) - 1):
        left, note, right = notes[i - 1 : i + 2]
        if i >= 2:
            held_until = max(held_until, notes[i - 2]["offset_us"])
        if held_until > note["onset_us"]:
            continue
        candidate = bridge((left, note, right), capo, provisional)
        if candidate is None:
            continue
        offers[i] = candidate
        for side, neighbour in enumerate((left, right)):
            key = (
                note["midi"],
                candidate["string"],
                left["string"],
                right["string"],
                side,
                neighbour["midi"],
                neighbour["string"],
            )
            groups[key].append(i)
    decisions = {}
    for indices in groups.values():
        for i in indices:
            if i - indices[0] >= 3 or indices[-1] - i >= 3:
                decisions[i] = offers[i]
    return decisions


def resolve_repetitions(notes, *, capo=0, provisional=frozenset()):
    """Return new notes for changed positions, preserving original costs and the open alternative."""
    decisions = repeated_positions(notes, capo=capo, provisional=provisional)
    if not decisions:
        return notes
    result = list(notes)
    for i, choice in decisions.items():
        n = notes[i]
        original = {k: n[k] for k in ("midi", "string", "fret")}
        original.update(cost=choice["cost"], weak=0.0)
        result[i] = {
            **n,
            "string": choice["string"],
            "fret": choice["fret"],
            "alternatives": [original, *(c for c in n["alternatives"] if c is not choice)],
            "position_context": {
                "reason": "repeated_crossing",
                "original_string": n["string"],
                "original_fret": 0,
            },
        }
    return result
