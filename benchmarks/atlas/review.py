"""Fixed-budget review control suggested by the atlas NEXT_EXPERIMENTS.

For monophonic predictions, rank alternatives by the cost of excluding the
original position from the best whole phrase. Never read the GP during ranking.
"""

from itertools import pairwise

from benchmarks.transcription_metrics import align, group_notes, same_position
from tab_refiner.fusion import transition


def rank_positions(notes):
    if not notes or any(
        a["onset_us"] >= b["onset_us"]
        or (a.get("attack_group") is not None and a["attack_group"] == b.get("attack_group"))
        for a, b in pairwise(notes)
    ):
        return None
    rows = []
    for n in notes:
        current = {
            "kind": "note",
            "string": n["string"],
            "fret": n["fret"],
            "cost": sum(n["cost_components"].values()),
        }
        rows.append(
            [current]
            + [
                dict(c, kind="note")
                for c in n["alternatives"]
                if c["midi"] == n["midi"] and not same_position(c, n)
            ]
        )

    # Minimum cost of a path through each candidate, accounting for both sides.
    def edge(i, a, b):
        if notes[i]["onset_us"] - notes[i - 1]["offset_us"] >= 500_000:
            return 0.0
        return transition(a, b, notes[i]["onset_us"] - notes[i - 1]["onset_us"])

    forward = [[a["cost"] for a in rows[0]]]
    for i in range(1, len(rows)):
        forward.append(
            [
                b["cost"] + min(v + edge(i, a, b) for v, a in zip(forward[-1], rows[i - 1], strict=True))
                for b in rows[i]
            ]
        )
    best = min(forward[-1])
    tail = [0.0] * len(rows[-1])
    margins = []
    for i in reversed(range(len(rows))):
        if len(rows[i]) > 1:
            other = min(v + w for v, w in zip(forward[i][1:], tail[1:], strict=True))
            margins.append((round(other - best, 6), i))
        if i:
            tail = [
                min(edge(i, a, b) + b["cost"] + w for b, w in zip(rows[i], tail, strict=True))
                for a in rows[i - 1]
            ]
    return [i for _, i in sorted(margins)]


def review_hits(notes, ranking, sections):
    """Count wrong same-pitch positions reached, independent of corrective action."""
    if ranking is None:
        return None
    wrong = set()
    for expected, annotation, start, end in sections:
        if annotation != "complete" or any(len(group) != 1 for _, group in expected):
            return None
        indices = [i for i, n in enumerate(notes) if start <= n["onset_us"] < end]
        played = group_notes([notes[i] for i in indices])
        for i, j in align(expected, played, True):
            if i is None or j is None:
                continue
            target = expected[i][1][0]
            if target.get("string") is None or target.get("fret") is None:
                continue
            n = notes[indices[j]]
            if target["midi"] == n["midi"] and not same_position(target, n):
                wrong.add(indices[j])
    return {
        "position_errors": len(wrong),
        "ranked": len(ranking),
        "hits": {str(k): len(wrong.intersection(ranking[:k])) for k in (1, 3, 5, 8)},
    }
