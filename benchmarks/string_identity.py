"""Frozen-note replay for #20. Reference labels are only accessed after prediction."""

import argparse
import json
from collections import Counter
from itertools import combinations, pairwise
from pathlib import Path
from threading import Event
from time import process_time

from benchmarks.atlas.string_tone import RATE, calibrated, measure, similarity
from benchmarks.recording_evaluation import BoundFile
from benchmarks.transcription_matrix import checked_labels, verified_sections, write
from benchmarks.transcription_metrics import align, group_notes, score
from tab_refiner.audio import decode_pcm
from tab_refiner.fusion import transition
from tab_refiner.phrase_review import review_points


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def positions(track, midi):
    return [
        (s, midi - open_midi - track["capo"])
        for s, open_midi in enumerate(track["tuning"], 1)
        if track["capo"] <= midi - open_midi <= 24
    ]


def extract(pcm, notes):
    tones = []
    reasons = Counter()
    for i, n in enumerate(notes):
        if n.get("attack_group") is not None or any(
            0 <= j < len(notes) and notes[j]["onset_us"] == n["onset_us"] for j in (i - 1, i + 1)
        ):
            tones.append(None)
            reasons["group"] += 1
            continue
        end = n["offset_us"]
        if i + 1 < len(notes):
            end = min(end, notes[i + 1]["onset_us"])
        start = round(n["onset_us"] * RATE / 1e6)
        tone, reason = measure(pcm[start : round(end * RATE / 1e6)], n["midi"])
        tones.append(tone)
        reasons[reason or "usable"] += 1
    return tones, reasons


def identity(n):
    return n["string"], n["fret"]


def freeze(audio, video):
    """Do not credit the vision branch for changing pitch."""
    if len(audio) != len(video):
        raise ValueError("Different voice counts")
    frozen = []
    for a, v in zip(audio, video, strict=True):
        if any(a.get(k) != v.get(k) for k in ("observation_id", "onset_us", "offset_us", "attack_group")):
            raise ValueError("Different measured attacks")
        frozen.append(v if v["midi"] == a["midi"] else a)
    return frozen


def links(notes, tones):
    """Calibration-free control. A similar nearby pair can favour continuity only."""
    weights = [0.0] * len(notes)
    for i, (left, right) in enumerate(pairwise(notes), 1):
        delta = right["midi"] - left["midi"]
        if tones[i] and tones[i - 1] and abs(delta) <= 5 and right["onset_us"] - left["onset_us"] < 600000:
            value = similarity(tones[i - 1], tones[i], delta)
            if value is not None and value > 0.35:
                weights[i] = 0.05 * value
    return weights


def travel(previous, pos, dt):
    a = {"kind": "note", "string": previous[0], "fret": previous[1]}
    b = {"kind": "note", "string": pos[0], "fret": pos[1]}
    return transition(a, b, dt)


def rerank(notes, weights, bonuses, *, consecutive=True):
    """DP over the saved equal-pitch candidates. Leave all inactive rows fixed."""
    if not notes:
        return []
    costs = {}
    paths = []
    for i, n in enumerate(notes):
        current = identity(n)
        base = sum(n["cost_components"].values())
        options = {current: base}
        if (bonuses[i] or weights[i] or (i + 1 < len(notes) and weights[i + 1])) and not (
            n.get("attack_group") or n["cost_components"].get("contact") or n["cost_components"].get("motion")
        ):
            for alt in n["alternatives"]:
                if alt["midi"] == n["midi"]:
                    options.setdefault(identity(alt), alt["cost"])
        updated = {}
        back = {}
        for pos, local in options.items():
            best, prior = 0, None
            if i:
                dt = n["onset_us"] - notes[i - 1]["onset_us"]
                if n["onset_us"] - notes[i - 1]["offset_us"] >= 500000:
                    dt = 0
                best, prior = min(
                    (
                        (cost + (travel(p, pos, dt) if consecutive else 0) - weights[i] * (p[0] == pos[0]), p)
                        for p, cost in costs.items()
                    ),
                    key=lambda item: item[0],
                )
            updated[pos] = best + local - bonuses[i].get(pos, 0) + 0.001 * (pos != current)
            back[pos] = prior
        paths.append(back)
        costs = updated
    pos = min(costs, key=costs.get)
    result = []
    for n, back in zip(reversed(notes), reversed(paths), strict=True):
        result.append({**n, "string": pos[0], "fret": pos[1]})
        pos = back[pos]
    selected = result[::-1]

    # Require an actual improvement in spectral evidence, independent of comfort.
    def evidence(path):
        return sum(b.get(identity(n), 0) for n, b in zip(path, bonuses, strict=True)) + sum(
            w * (a["string"] == b["string"]) for w, (a, b) in zip(weights[1:], pairwise(path), strict=True)
        )

    return selected if evidence(selected) > evidence(notes) + 1e-8 else notes


def repetitions(notes, tones):
    """Separate control: compare successive occurrences of one pitch, never across sessions."""
    by_pitch = {}
    for i, n in enumerate(notes):
        if tones[i] is not None:
            by_pitch.setdefault(n["midi"], []).append(i)
    result = list(notes)
    links_used = 0
    for indices in by_pitch.values():
        if len(indices) < 2:
            continue
        weights = [0.0]
        for a, b in pairwise(indices):
            value = similarity(tones[a], tones[b], 0)
            weight = 0.0
            if value is not None:
                if value > 0.55:
                    weight = 0.05 * value
                elif value < 0.15:
                    weight = -0.05 * (1 - value)
            weights.append(weight)
            links_used += int(bool(weight))
        selected = rerank([notes[i] for i in indices], weights, [{}] * len(indices), consecutive=False)
        for i, n in zip(indices, selected, strict=True):
            result[i] = n
    return result, links_used


def variants(notes, tones, track, profile):
    relative = links(notes, tones)
    zeros = [0.0] * len(notes)
    result = {"base": notes, "relative": rerank(notes, relative, [{}] * len(notes))}
    counts = {"links": sum(w > 0 for w in relative)}
    result["repeats"], counts["repeats"] = repetitions(notes, tones)
    for permute, key in ((False, "profile"), (True, "permuted")):
        bonuses = [
            calibrated(t, positions(track, n["midi"]), profile, permute) if t else {}
            for t, n in zip(tones, notes, strict=True)
        ]
        counts[key] = sum(map(bool, bonuses))
        result[key] = rerank(notes, zeros, bonuses)
    return result, counts


def predict(folder, case, media, profile):
    data = read(folder / "data.json")
    source = BoundFile.model_validate(case["video"]).checked_path(media)
    if data["source_sha256"] != case["video"]["sha256"]:
        raise ValueError("Mismatched preview")
    phrase = data["phrase"]
    audio = phrase["notes"]
    video = (read(folder / "output.json")[1] or phrase)["notes"]
    frozen = freeze(audio, video)
    if any(identity(n) not in positions(data["track"], n["midi"]) for n in audio + video):
        raise ValueError("Invalid position for instrument setup")
    channel = read(folder / "acoustics.json")["features"]["channel"]
    pcm = decode_pcm(source, len(channel["rms"]), Event(), duration_seconds=phrase["analysis_end_us"] / 1e6)
    mono = pcm.mean(axis=1) if channel["selected"] == "sum" else pcm[:, channel["selected"]]
    start = process_time()
    tones, reasons = extract(mono, audio)
    extracted = process_time()
    # Windows CPU clocks can be coarser than a whole short replay.
    repeats = 20 if not profile else 1
    for _ in range(repeats):
        sound, counts = variants(audio, tones, data["track"], profile)
        camera, _ = variants(frozen, tones, data["track"], profile)
    return (
        {"sound": sound, "video": camera},
        tones,
        {
            "windows": dict(reasons),
            "evidence": counts,
            "frozen_pitch_conflicts": sum(x["midi"] != y["midi"] for x, y in zip(audio, video, strict=True)),
            "features_cpu_ms": round((extracted - start) * 1000, 2),
            "rerank_cpu_ms": round((process_time() - extracted) * 1000 / repeats, 3),
        },
    )


def opportunities(notes, tones, sections):
    """Labelled audit only, never exposed to the selector."""
    index = {n["observation_id"]: i for i, n in enumerate(notes)}
    usable = []
    counts = Counter()
    for expected, kind, start, end in sections:
        actual = group_notes([n for n in notes if start <= n["onset_us"] < end])
        for i, j in align(expected, actual, kind != "order"):
            if i is None or j is None or len(expected[i][1]) != 1 or len(actual[j][1]) != 1:
                continue
            t = expected[i][1][0]
            n = actual[j][1][0]
            if not t.get("string") or t.get("fret") is None or t["midi"] != n["midi"]:
                continue
            tone = tones[index[n["observation_id"]]]
            error = identity(t) != identity(n)
            counts["isolated_matches"] += 1
            counts["position_errors"] += int(error)
            if tone is None:
                continue
            counts["usable_matches"] += 1
            counts["usable_errors"] += int(error)
            counts["usable_adjacent_errors"] += int(abs(t["string"] - n["string"]) == 1)
            counts["usable_open"] += int(t["fret"] == 0)
            usable.append((t, tone))
    for (a, left), (b, right) in combinations(usable, 2):
        if a["midi"] != b["midi"]:
            continue
        value = similarity(left, right, 0)
        if value is None:
            continue
        name = "same_string" if a["string"] == b["string"] else "different_string"
        counts[name] += 1
        counts[name + "_similar"] += int(value > 0.35)
    return dict(counts)


def matched(notes, sections):
    correct = Counter()
    for expected, kind, start, end in sections:
        actual = group_notes([n for n in notes if start <= n["onset_us"] < end])
        for i, j in align(expected, actual, kind != "order"):
            if i is None or j is None:
                continue
            truth = Counter(
                (n["midi"], *identity(n))
                for n in expected[i][1]
                if n.get("string") is not None and n.get("fret") is not None
            )
            predicted = Counter((n["midi"], *identity(n)) for n in actual[j][1])
            correct.update({(start, i, *key): count for key, count in (truth & predicted).items()})
    return correct


def evaluate(versions, sections):
    result = {}
    original = versions["base"]
    baseline = matched(original, sections)
    queue = review_points({"notes": original, "excluded": []})
    for key, notes in versions.items():
        if freeze(original, notes) != notes:
            raise ValueError("Changed pitch")
        counts = Counter()
        for g, kind, start, end in sections:
            row = score(g, {"notes": notes, "queue": queue}, kind, start, end)
            for field in (
                "correct_pairs",
                "labelled_positions",
                "correct_pitches",
                "wrong_predictions_outside_queue",
            ):
                counts[field] += row[field]
        hits = matched(notes, sections)
        if counts["correct_pairs"] != hits.total():
            raise ValueError("Inconsistent exact hits")
        result[key] = {
            **counts,
            "fixed": (hits - baseline).total(),
            "spoiled": (baseline - hits).total(),
            "changed": sum(identity(a) != identity(b) for a, b in zip(original, notes, strict=True)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "references", "previews", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--media", type=Path, default=Path("real-test"))
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    cases = read(args.plan)
    media = args.media.resolve()
    profiles = {}
    if args.calibration:
        from benchmarks.string_calibration import load_profiles

        profiles = load_profiles(read(args.calibration), cases, args.previews, media)
    predictions = {}
    seen = set()
    for name, case in cases.items():
        sha = case["video"]["sha256"]
        if sha in seen:
            continue
        if not name.replace("-", "").isalnum():
            raise ValueError("Invalid recording ID")
        seen.add(sha)
        predictions[name] = predict(args.previews / name, case, media, profiles.get(name))
    labels = checked_labels(cases, args.references)
    report = {}
    for name, (versions, tones, info) in predictions.items():
        sections = list(verified_sections(name, cases, labels, media))
        report[name] = {
            **info,
            "source_sha256": cases[name]["video"]["sha256"],
            "calibrated": bool(profiles.get(name)),
            **{
                method: {
                    **evaluate(runs, sections),
                    "opportunities": opportunities(runs["base"], tones, sections),
                }
                for method, runs in versions.items()
            },
        }
    write(args.output, report)


if __name__ == "__main__":
    main()
