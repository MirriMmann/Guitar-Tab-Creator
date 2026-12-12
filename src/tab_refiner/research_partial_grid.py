"""Research-only partial draft; every excluded observation remains explicit."""

from collections import Counter
from copy import deepcopy

from .audio_draft import make_adaptive_grid, make_grid


def _rank(note):
    return (
        note["review_priority"] != "ordinary", -note["periodicity"], -note["frames"],
        note["spread_cents"], note["onset_us"], note["source_id"],
    )


def partial_grid(items, tuning, fret_count, capo, bpm, origin_us):
    """Preserve full evidence, recover only a provisional monophonic subset."""
    items = sorted(deepcopy(items), key=lambda n: (n["onset_us"], n["source_id"]))
    strict = make_grid(items, tuning, fret_count, capo, bpm, origin_us)
    adaptive = make_adaptive_grid(items, tuning, fret_count, capo, bpm, origin_us)
    issue_counts = Counter(reason for _, reason in {
        (issue["source_id"], issue["reason"]) for issue in strict["issues"]
    })
    report = {
        "schema": "partial-draft-a5.v1", "all_observations": items,
        "strict_issue_counts": dict(sorted(issue_counts.items())),
        "adaptive_exportable": adaptive["exportable"], "excluded": [],
        "grid": adaptive, "write_authority": False,
    }
    if adaptive["exportable"]:
        return report
    fine = make_grid(items, tuning, fret_count, capo, bpm, origin_us, subdivision=32)
    blocked = {
        issue["source_id"]: issue["reason"] for issue in fine["issues"]
        if issue["reason"] != "attack_collision"
    }
    groups = {}
    for note in fine["notes"]:
        groups.setdefault(note["start_tick"], []).append(note)
    retained = set()
    competitors = {}
    for group in groups.values():
        winner = min(group, key=_rank)["source_id"]
        retained.add(winner)
        competitors.update({n["source_id"]: winner for n in group if n["source_id"] != winner})
    report["excluded"] = [
        {"observation": n, "reason": blocked.get(n["source_id"], "attack_collision"),
         "retained_source_id": competitors.get(n["source_id"])}
        for n in items if n["source_id"] not in retained
    ]
    report["grid"] = make_grid(
        [n for n in items if n["source_id"] in retained],
        tuning, fret_count, capo, bpm, origin_us, subdivision=32,
    )
    return report
