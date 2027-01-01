"""Replay camera ablations on private preview_camera folders, using verified labels only for scoring."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import median
from threading import Event

from benchmarks.attack_optics import controls, trace
from benchmarks.transcription_matrix import checked_labels, verified_sections, write
from benchmarks.transcription_metrics import score
from tab_refiner.fusion import assemble_recording, search_paths
from tab_refiner.media import probe_media, video_timestamps
from tab_refiner.phrase_review import review_points
from tab_refiner.recording_preview import file_digest


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def add_proxy(phrase, votes, kind):
    """Allow only the witnessed same-pitch challenger. Never remove a note."""
    rows = []
    for n in phrase["notes"]:
        preferred = votes.get(n["observation_id"], {}).get(kind)
        current = {
            "kind": "note",
            "physical_fret": n["fret"],
            "cost": sum(n["cost_components"].values()),
            "string": n["string"],
            "fret": n["fret"],
        }
        choices = [current]
        if (
            preferred
            and preferred != n["string"]
            and not n["cost_components"].get("contact")
            and n.get("attack_group") is None
        ):
            for alt in n["alternatives"]:
                if alt["midi"] == n["midi"] and alt["string"] == preferred:
                    choices.append(
                        {**alt, "kind": "note", "physical_fret": alt["fret"], "cost": alt["cost"] - 0.05}
                    )
        rows.append(
            {
                "onset_us": n["onset_us"],
                "offset_us": n["offset_us"],
                "attack_group": n.get("attack_group"),
                "candidates": choices,
            }
        )
    if not rows:
        return phrase
    steps = search_paths(rows, Event(), keep=1)[0]["steps"]
    notes = []
    for n, r, s in zip(phrase["notes"], rows, steps, strict=True):
        choice = r["candidates"][s["candidate_index"]]
        notes.append({**n, "fret": choice["fret"], "string": choice["string"]})
    return {**phrase, "notes": notes}


def measure(phrase, sections):
    prediction = {"notes": phrase["notes"], "queue": review_points(phrase)}
    rows = [score(g, prediction, k, a, b) for g, k, a, b in sections]
    return {
        key: sum(row[key] for row in rows)
        for key in ("correct_pairs", "wrong_predictions_outside_queue", "review_points")
    }


def report(phrases, signals, sections):
    frozen = [(n["onset_us"], n["offset_us"], n["midi"]) for n in phrases["pair"]["notes"]]
    result = {}
    votes = signals.get("votes", {})
    for base, feature in (
        ("pair", "pick"),
        ("window", "pick"),
        ("window", "matched"),
        ("window", "amplitude"),
    ):
        phrases[f"{base}_{feature}"] = add_proxy(phrases[base], votes, feature)
    for name, p in phrases.items():
        if [(n["onset_us"], n["offset_us"], n["midi"]) for n in p["notes"]] != frozen:
            raise ValueError("Ablation changed acoustic decisions")
        result[name] = measure(p, sections)
    result["optical"] = {k: v for k, v in signals.items() if k != "votes"}
    return result


def replay(directory, case, sections):
    source = directory / "source.mp4"
    data = read(directory / "data.json")
    if file_digest(source) != case["video"]["sha256"] or data["source_sha256"] != case["video"]["sha256"]:
        raise ValueError("Mismatched preview")
    audio = read(directory / "acoustics.json")
    summary, served = read(directory / "output.json")
    if not served:
        return report(dict.fromkeys(("pair", "regular", "window"), data["phrase"]), {}, sections)
    snapshot = directory / "observations.json"
    if file_digest(snapshot) != summary["observations_sha256"]:
        raise ValueError("Stale observations")
    observations = read(snapshot)
    if "model" not in observations:
        return report(dict.fromkeys(("pair", "regular", "window"), served), {}, sections)
    model = observations["model"]
    streams = model["motion"]
    variants = {"pair": {}, "regular": {"base": streams["base"]}, "window": streams}
    recordings = {}
    for name, motion in variants.items():
        inputs = {
            "segments": [],
            "automatic_hand": {**model, "motion": motion},
            "classical_hand": observations["classical"],
        }
        recordings[name] = assemble_recording(
            data["track"], 24, data["phrase"]["analysis_end_us"], Event(), **audio, fusion=inputs
        )
    asset = probe_media(source, Event())
    pts = video_timestamps(source, asset["source_start_us"] / 1e6, Event())
    item = {**asset, **observations["tracking"]}
    measured = controls(trace(source, item, pts), pts, recordings["pair"]["notes"])
    measured.update(
        fps=round(1e6 / median(b - a for a, b in itertools.pairwise(pts)), 2),
        extra_frames=len(streams.get("dense", [])),
    )
    return report(recordings, measured, sections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "references", "previews", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--media", type=Path, default=Path("real-test"))
    args = parser.parse_args()
    cases = read(args.plan)
    labels = checked_labels(cases, args.references)
    results = {}
    seen = set()
    for name, case in cases.items():
        digest = case["video"]["sha256"]
        if digest in seen:
            continue
        seen.add(digest)
        if not name.replace("-", "").isalnum():
            raise ValueError("Invalid recording ID")
        sections = list(verified_sections(name, cases, labels, args.media.resolve()))
        results[name] = replay(args.previews / name, case, sections)
    write(args.output, results)


if __name__ == "__main__":
    main()
