"""Fixed-budget, frozen-position review replay. Never train or rank on reference labels."""

import argparse
import json
from itertools import groupby
from pathlib import Path
from threading import Event

from benchmarks.atlas.review import rank_positions
from benchmarks.transcription_matrix import (
    checked_labels,
    digest,
    verified_prediction,
    verified_sections,
    write,
)
from benchmarks.transcription_metrics import align, group_notes, score
from tab_refiner.phrase_paths import fragment_plans
from tab_refiner.phrase_review import PhraseDecision, apply_decision, chosen_notes, review_points

BUDGETS = (1, 3, 5, 8)


def positions(p):
    return p["string"], p["fret"]


def proposals(data):
    notes = data["notes"]
    by_id = {n["observation_id"]: i for i, n in enumerate(notes)}

    def single(i, choices):
        return (
            [i],
            [
                [positions(c)]
                for c in choices
                if c["midi"] == notes[i]["midi"] and positions(c) != positions(notes[i])
            ],
        )

    queue = data["queue"] if "queue" in data else review_points(data)
    current = [
        single(by_id[p["observation_id"]], p["alternatives"]) if p["observation_id"] in by_id else ([], [])
        for p in queue
    ]
    atlas = [single(i, notes[i]["alternatives"]) for i in (rank_positions(notes) or [])]

    def grouped(context):
        return [
            (
                [by_id[o["observation_id"]] for o in g["original"]],
                [[positions(x) for x in route["positions"]] for route in g["routes"]],
            )
            for g in fragment_plans(notes, Event(), context=context)
        ]

    return {"current": current, "margin": atlas, "blocks": grouped(False), "context": grouped(True)}


def runs(errors):
    return [sum(1 for _ in group) for _, group in groupby(enumerate(sorted(errors)), lambda p: p[0] - p[1])]


def replay_first(data):
    """Apply the first offered path via production review code, then undo in reverse order."""
    groups = fragment_plans(data["notes"], Event())[: max(BUDGETS)]
    phrase = {"excluded": [], **data, "fragments": groups}
    state = None
    snapshots = {}
    for step in range(1, max(BUDGETS) + 1):
        if step <= len(groups):
            key = groups[step - 1]["observation_id"]
            state = apply_decision(phrase, state, PhraseDecision(observation_id=key, fragment=1))
        if step in BUDGETS:
            snapshots[str(step)] = {n["observation_id"]: positions(n) for n in chosen_notes(phrase, state)}
    for group in reversed(groups):
        state = apply_decision(
            phrase, state, PhraseDecision(observation_id=group["observation_id"], fragment=-1)
        )
    if chosen_notes(phrase, state) != data["notes"]:
        raise ValueError("Undo changed the frozen notes")
    return snapshots


def selective_oracle(actions, truth, errors):
    """Greedy ideal reviewer. Charge for keep/apply, switching route and each unchecked row."""
    spent = 0
    changes = {}
    fixed = set()
    for ids, routes in actions:
        candidates = []
        for index, route in enumerate(routes):
            matches = {j for j, p in zip(ids, route, strict=True) if j in errors and truth[j] == p}
            cost = 1 + int(index != 0) + len(ids) - len(matches)
            if matches:
                candidates.append((matches, cost))
        matches, cost = max(candidates, key=lambda x: (len(x[0]), -x[1]), default=(set(), 1))
        spent += cost
        if spent > max(BUDGETS):
            break
        fixed.update(matches)
        changes[spent] = len(fixed)
    return {str(b): max((v for k, v in changes.items() if k <= b), default=0) for b in BUDGETS}


def compare(data, queues, sections):
    notes = data["notes"]
    lookup = {n["observation_id"]: i for i, n in enumerate(notes)}
    truth = {}
    metrics = []
    for expected, kind, a, b in sections:
        metrics.append(score(expected, {"notes": notes, "queue": data.get("queue", [])}, kind, a, b))
        played = group_notes([n for n in notes if a <= n["onset_us"] < b])
        for i, j in align(expected, played, kind != "order"):
            if i is None or j is None or len(expected[i][1]) != 1 or len(played[j][1]) != 1:
                continue
            t, n = expected[i][1][0], played[j][1][0]
            if t.get("string") is not None and t.get("fret") is not None and t["midi"] == n["midi"]:
                truth[lookup[n["observation_id"]]] = positions(t)
    errors = {i for i, t in truth.items() if t != positions(notes[i])}
    out = {
        k: sum(r[k] for r in metrics)
        for k in ("correct_pairs", "labelled_positions", "wrong_predictions_outside_queue")
    }
    out["runs"] = runs(errors)
    for key, actions in queues.items():
        seen = set()
        fixed = set()
        spoiled = set()
        first_hits = set()
        budget = {}
        for i in range(1, max(BUDGETS) + 1):
            if i <= len(actions):
                ids, routes = actions[i - 1]
                seen.update(ids)
                if routes:
                    for j, p in zip(ids, routes[0], strict=True):
                        if j in errors and p == truth[j]:
                            first_hits.add(j)
                        if j in truth and j not in errors and p != truth[j]:
                            spoiled.add(j)
                    # Upper bound with a perfect reviewer accepting only fully correct routes.
                    if any(
                        all(truth.get(j) == p for j, p in zip(ids, route, strict=True)) for route in routes
                    ):
                        fixed.update(errors.intersection(ids))
            if i in BUDGETS:
                budget[str(i)] = [len(seen & errors), len(fixed), len(first_hits), len(spoiled)]
        out[key] = {
            "actions": len(actions),
            "budget": budget,
            "outside": len(errors - seen),
            "runs_after_oracle": runs(errors - fixed),
        }
    out["context"]["selective_oracle"] = selective_oracle(queues["context"], truth, errors)
    for step, snapshot in replay_first(data).items():
        remaining = {i for i, t in truth.items() if snapshot[notes[i]["observation_id"]] != t}
        changes = [len(errors - remaining), len(remaining - errors)]
        if changes != out["context"]["budget"][step][2:]:
            raise ValueError("Reviewed positions disagree with the simulated route")
        out["context"].setdefault("replay", {})[step] = {
            "fixed": changes[0],
            "spoiled": changes[1],
            "runs": runs(remaining),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "references", "captures", "mode", "output"):
        parser.add_argument(field, type=str if field == "mode" else Path)
    parser.add_argument("--media", type=Path, default=Path("real-test"))
    args = parser.parse_args()

    def read(p):
        return json.loads(p.read_text(encoding="utf8"))

    plan = read(args.plan)
    frozen = {}
    if args.mode == "dense":
        for path in sorted(args.captures.glob("*.json")):
            if path.stem in plan:
                data = read(path)
                data["queue"] = review_points(data)
                frozen[path.stem] = (data, proposals(data))
    else:
        manifest = read(args.captures / "predictions.json")
        if manifest["plan_sha256"] != digest(args.plan):
            raise ValueError("Prediction plan mismatch")
        for name, case in manifest["cases"].items():
            sha = case["predictions"].get(args.mode)
            if sha:
                data = verified_prediction(args.captures, name, args.mode, sha)
                frozen[name] = (data, proposals(data))
    if not frozen:
        raise ValueError("No predictions for this mode")
    labels = checked_labels(plan, args.references)
    results = {
        name: compare(d, q, list(verified_sections(name, plan, labels, args.media.resolve())))
        for name, (d, q) in frozen.items()
    }
    write(args.output, results)


if __name__ == "__main__":
    main()
