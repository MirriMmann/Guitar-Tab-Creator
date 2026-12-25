"""One-to-one attack and voice diagnostics. All reference access stays in the scorer."""

from collections import Counter, defaultdict
from itertools import groupby
from statistics import mean

from benchmarks.chord_search_comparison import reference_groups
from benchmarks.multimodal_evaluation import Clip
from benchmarks.recording_evaluation import BoundFile
from tab_refiner.gp import import_gp

TOLERANCE = 50_000


def group_notes(notes):
    grouped = defaultdict(list)
    for note in notes:
        grouped[note["onset_us"]].append(note)
    return sorted(grouped.items())


def reference_sections(label, media):
    if "clips" in label:
        for data in label["clips"]:
            clip = Clip.model_validate(data)
            truth = [
                n.model_dump()
                for n in clip.notes
                if n.kind == "attack"
                and n.midi is not None
                and n.onset_us is not None
                and n.onset_uncertainty_us is not None
                and n.onset_uncertainty_us <= TOLERANCE
            ]
            if clip.annotation == "complete" and len(truth) != sum(n.kind == "attack" for n in clip.notes):
                raise ValueError("Incomplete timing or pitch annotation")
            yield group_notes(truth), clip.annotation, clip.start_us, clip.end_us
        return
    path = BoundFile.model_validate(label["gp"]).checked_path(media)
    groups = reference_groups(import_gp(path.read_bytes()))
    times = label.get("onsets_us")
    if times is not None and (
        not label.get("provenance")
        or any(type(t) is not int or t < 0 for t in times)
        or times != sorted(set(times))
    ):
        raise ValueError("Measured group starts need strictly increasing timestamps and provenance")
    truth = [
        (t, [{"midi": m, "string": s, "fret": f} for m, s, f in chord.elements()])
        for t, chord in zip(times if times is not None else [None] * len(groups), groups, strict=True)
    ]
    yield truth, "complete" if times is not None else "order", 0, float("inf")


def align(expected, actual, timed):
    """Monotonic DP. Time-only first, or optimistic pitch overlap for untimed GP.
    Never use string or fret agreement as an alignment criterion.
    """
    n, m = len(expected), len(actual)
    if n * m > 2_000_000:
        raise ValueError("Split long recordings into annotated sections")
    prev = [(0, 0)] * (m + 1)
    back = [bytearray(m + 1) for _ in range(n + 1)]
    pitch = [Counter(t["midi"] for t in group) for _, group in actual]
    for i, (when, group) in enumerate(expected, 1):
        row = [(0, 0)]
        truth = Counter(t["midi"] for t in group)
        for j, (onset, _) in enumerate(actual, 1):
            choices = [(prev[j], 1), (row[-1], 2)]
            if not timed or abs(when - onset) <= TOLERANCE:
                a, b = prev[j - 1]
                gain = (1, -abs(when - onset)) if timed else ((truth & pitch[j - 1]).total(), 1)
                choices.append(((a + gain[0], b + gain[1]), 3))
            best, back[i][j] = max(choices)
            row.append(best)
        prev = row
    pairs = []
    while n or m:
        step = back[n][m] if n and m else (1 if n else 2)
        pairs.append((n - 1 if step != 2 else None, m - 1 if step != 1 else None))
        n -= step != 2
        m -= step != 1
    return reversed(pairs)


def same_position(a, b):
    return all(a.get(k) == b.get(k) for k in ("midi", "string", "fret"))


def voices(truth, notes):
    # Preserve exact matches first, including two strings producing the same pitch.
    unseen = list(notes)
    missing = list(truth)
    for exact in (True, False):
        for t in missing.copy():
            hit = next(
                (v for v in unseen if same_position(t, v) or (not exact and t["midi"] == v["midi"])), None
            )
            if hit is not None:
                missing.remove(t)
                unseen.remove(hit)
                yield t, hit
    for t in missing:
        yield t, unseen.pop() if unseen else None
    for extra in unseen:
        yield None, extra


def ratio(a, b):
    return round(a / b, 5) if b else None


def score(expected, prediction, annotation="complete", start=0, end=float("inf")):
    partial = annotation == "partial"
    timed = annotation != "order"
    notes = [n for n in prediction["notes"] if start <= n["onset_us"] < end]
    actual = group_notes(notes)
    points = [p for p in prediction["queue"] if start <= p["onset_us"] < end]
    queue = {p["observation_id"]: p for p in points}
    recovery = [p for p in points if p.get("selected") is None and "missing" in p.get("reasons", [])]
    c = Counter()
    c["reference_notes"] = sum(len(g) for _, g in expected)
    c["reference_attacks"] = len(expected)
    c["predicted_notes"] = len(notes)
    c["predicted_attacks"] = len(actual)
    c["review_points"] = len(points)
    runs = []
    delays = []
    for i, j in align(expected, actual, timed):
        group = expected[i][1] if i is not None else []
        played = actual[j][1] if j is not None else []
        if partial and not group:
            continue
        if group and played:
            c["matched_attacks"] += 1
            if timed:
                delays.append(abs(expected[i][0] - actual[j][0]) / 1000)
        elif group:
            c["missed_attacks"] += 1
        else:
            c["extra_attacks"] += 1
        known = all(t.get("string") is not None and t.get("fret") is not None for t in group)
        wrong = False
        for t, n in voices(group, played):
            if t and t.get("string") is not None and t.get("fret") is not None:
                c["labelled_positions"] += 1
            if not n:
                c["missing_voices" if played else "notes_in_missed_attacks"] += 1
                # Without measured starts only a matched chord has a known recovery window.
                if (timed or played) and t.get("string") is not None and t.get("fret") is not None:
                    target = expected[i][0] if timed else actual[j][0]
                    candidates = [
                        p
                        for p in recovery
                        if abs(p["onset_us"] - target) <= TOLERANCE
                        and any(same_position(t, x) for x in p["alternatives"])
                    ]
                    if candidates:
                        recovery.remove(min(candidates, key=lambda p: abs(p["onset_us"] - target)))
                        c["recoverable_missing"] += 1
                    else:
                        c["missing_without_exact_offer"] += 1
                else:
                    c["missing_queue_unknown"] += 1
                wrong = True
                continue
            if not t:
                if partial:
                    continue
                err = "extra_voices" if group else "notes_in_extra_attacks"
            elif n["midi"] != t["midi"]:
                err = "pitch_errors"
            else:
                c["correct_pitches"] += 1
                if t.get("string") is None or t.get("fret") is None:
                    continue
                if same_position(n, t):
                    c["correct_pairs"] += 1
                    continue
                if any(same_position(t, x) for x in n.get("search_candidates", n.get("alternatives", []))):
                    err = "selection_errors"
                else:
                    err = "absent_from_search" if "search_candidates" in n else "absent_from_saved_candidates"
            c[err] += 1
            wrong = True
            point = queue.get(n["observation_id"])
            if point is None:
                c["wrong_predictions_outside_queue"] += 1
            elif t and any(same_position(t, x) for x in point["alternatives"]):
                c["fixable_in_queue"] += 1
        if group and known:
            c["labelled_groups"] += 1
            c["correct_groups"] += int(not wrong)
            if len(group) > 1:
                c["chords"] += 1
                c["correct_chords"] += int(not wrong)
        runs.append(wrong)
    fields = (
        "reference_notes reference_attacks predicted_notes predicted_attacks matched_attacks correct_pitches "
        "correct_pairs labelled_positions missed_attacks notes_in_missed_attacks missing_voices pitch_errors "
        "selection_errors absent_from_search absent_from_saved_candidates wrong_predictions_outside_queue review_points fixable_in_queue "
        "recoverable_missing missing_without_exact_offer missing_queue_unknown"
    )
    if not partial:
        fields += " extra_attacks notes_in_extra_attacks extra_voices labelled_groups correct_groups chords correct_chords"
    result = {field: c[field] for field in fields.split()}
    result.update(
        alignment="measured_50ms" if timed else "order_only",
        annotation=annotation,
        onset_mae_ms=round(mean(delays), 3) if delays else None,
        pitch_recall=ratio(c["correct_pitches"], c["reference_notes"]),
        pair_recall=ratio(c["correct_pairs"], c["labelled_positions"]),
    )
    if not partial:
        result.update(
            pitch_precision=ratio(c["correct_pitches"], len(notes)),
            consecutive_error_groups=[len(list(g)) for wrong, g in groupby(runs) if wrong],
            reviews_per_100=ratio(100 * len(points), c["reference_notes"]),
        )
        if timed:
            result.update(
                attack_recall=ratio(c["matched_attacks"], len(expected)),
                attack_precision=ratio(c["matched_attacks"], len(actual)),
            )
    return result


def measure_rhythm(pred):
    """Quantization drift from measured sound at the rendered tempo, independent of reference GP BPM."""
    grid = pred.get("rhythm") or {}
    anchors = grid.get("anchors") or []
    bpm = grid.get("bpm")
    if not bpm or not anchors:
        return None

    def linear_time(anchor):
        beat = anchor["beat"]
        return beat["num"] / beat["den"] * 60_000_000 / bpm

    origin = anchors[0]["time_us"] - linear_time(anchors[0])
    times = {n["onset_us"] for n in pred["notes"]}
    deviations = [
        abs(a["time_us"] - origin - linear_time(a)) / 1000 for a in anchors if a["time_us"] in times
    ]
    if not deviations:
        return None
    return {
        "bpm": bpm,
        "matched_grid_starts": len(deviations),
        "grid_mae_ms": round(mean(deviations), 3),
        "grid_over_50ms": sum(x > 50 for x in deviations),
        "subdivision": grid.get("subdivision"),
    }


def summarize_prediction(data, sections, actions=None):
    result = {
        key: data[key]
        for key in (
            "seconds",
            "peak_process_rss",
            "algorithms",
            "recognition",
            "models",
            "release",
            "tracking",
            "geometry",
            "hand_samples",
            "hand_weighted_samples",
            "cache",
        )
        if key in data
    }
    result["rhythm"] = measure_rhythm(data)
    result["sections"] = [
        score(expected, data, annotation, start, end) for expected, annotation, start, end in sections
    ]
    result["manual_actions_per_100"] = None
    if actions is not None:
        if (
            type(actions) is not int
            or actions < 0
            or any(s["annotation"] == "partial" for s in result["sections"])
        ):
            raise ValueError("Action counts require complete recordings and nonnegative integers")
        result["manual_actions_per_100"] = ratio(
            100 * actions, sum(s["reference_notes"] for s in result["sections"])
        )
        result["manual_actions"] = actions
    return result
