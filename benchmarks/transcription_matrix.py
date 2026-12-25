"""Create an immutable set of local predictions first, then score the saved files."""

import json
import re
from itertools import pairwise
from pathlib import Path

from benchmarks.issue16_capture import cached, capture, windows
from benchmarks.librosa_comparison import digest, read
from benchmarks.recording_evaluation import VERSIONS, BoundFile
from tab_refiner.vision import Calibration


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def predict(plan, media, output, labels=None, repeat=False, installed=None, first_only=False, archive=None):
    snapshots = read(archive) if archive else {}
    cases = read(plan)
    manifest = {"plan_sha256": digest(plan), "versions": VERSIONS, "cases": {}}
    output.mkdir(parents=True, exist_ok=False)
    if archive:
        manifest["archive_sha256"] = digest(archive)
    for name in labels or (snapshots if archive else cases):
        if not re.fullmatch("[A-Za-z0-9_-]+", name):
            raise ValueError("Invalid recording ID")
        case = cases[name]
        folder = output / name
        folder.mkdir()
        row = manifest["cases"][name] = {"tuning": case["tuning"], "predictions": {}}
        spec = {
            "track": case.get("track", 0),
            "tuning": case["tuning"],
            "calibrations": [
                Calibration.model_validate(line).model_dump() for line in case.get("calibrations", [])
            ],
        }
        for key in ("video", "draft"):
            if case.get(key):
                spec[key] = str(BoundFile.model_validate(case[key]).checked_path(media))

        def modes(spec=spec, folder=folder, name=name, case=case):
            if archive:
                yield from cached(snapshots[name], case, archive.resolve().parent)
                return
            if installed:
                yield "windows", windows(spec, installed.resolve(strict=True))
            yield from capture(
                spec,
                folder,
                not first_only and bool(spec["calibrations"]),
                not first_only and "draft" in spec,
                repeat,
            )

        for mode, data in modes():
            path = folder / (mode + ".json")
            write(path, data)
            row["predictions"][mode] = digest(path)
            print(name, mode, len(data["notes"]), data["seconds"], flush=True)
            write(output / "progress.json", manifest)
    write(output / "predictions.json", manifest)


def checked_labels(cases, references):
    labels = read(references)
    controls = {r["gp"]["sha256"] for r in labels.values() if "gp" in r}
    if any((c.get("draft") or {}).get("sha256") in controls for c in cases.values()):
        raise ValueError("Reference GP used as draft")
    return labels


def verified_sections(name, cases, labels, media):
    from benchmarks.transcription_metrics import reference_sections

    if not re.fullmatch("[A-Za-z0-9_-]+", name) or name not in cases:
        raise ValueError("Unknown recording")
    source = cases[name]["video"]["sha256"]
    ref = labels[name]
    if (
        any(c["source"]["sha256"] != source for c in ref.get("clips", []))
        or ref.get("source_sha256", source) != source
        or ("gp" in ref and "source_sha256" not in ref)
    ):
        raise ValueError("Reference belongs to a different video")
    sections = list(reference_sections(ref, media))
    bounds = sorted((start, end) for _, _, start, end in sections)
    if not bounds or any(a[1] > b[0] for a, b in pairwise(bounds)):
        raise ValueError("Reference sections must be nonempty and disjoint")
    return sections


def verified_prediction(output, name, mode, fingerprint):
    if not re.fullmatch("[A-Za-z0-9_-]+", name):
        raise ValueError("Unknown recording")
    if mode not in (
        "mp4",
        "windows",
        "video",
        "draft",
        "video_repeat",
        "draft_repeat",
        "replay_no_video",
        "replay_video",
        "video_no_video",
        "draft_no_video",
    ):
        raise ValueError("Unknown mode")
    path = output / name / (mode + ".json")
    if digest(path) != fingerprint:
        raise ValueError("Prediction changed after capture")
    return read(path)


def evaluate(plan, media, output, references, actions=None):
    from benchmarks.transcription_metrics import summarize_prediction

    frozen = read(output / "predictions.json")
    if frozen["plan_sha256"] != digest(plan):
        raise ValueError("Plan changed after inference")
    cases = read(plan)
    labels = checked_labels(cases, references)
    counts = read(actions) if actions else {}
    result = {
        "schema": "transcription-matrix.v1",
        "versions": frozen["versions"],
        "plan_sha256": digest(plan),
        "labels_sha256": digest(references),
        "captures_sha256": digest(output / "predictions.json"),
        "cases": {},
    }
    for name, config in frozen["cases"].items():
        sections = verified_sections(name, cases, labels, media)
        tuning = config["tuning"]
        row = result["cases"][name] = {
            "instrument": "bass" if tuning == "bass-standard" else "guitar",
            "tuning": tuning,
            "modes": {},
        }
        for mode, fingerprint in config["predictions"].items():
            data = verified_prediction(output, name, mode, fingerprint)
            scored = summarize_prediction(data, sections, counts.get(fingerprint))
            row["modes"][mode] = scored
        pairs = {
            mode: sum(section["correct_pairs"] for section in stats["sections"])
            for mode, stats in row["modes"].items()
        }
        if "video" in pairs:
            row["refinement_delta_pairs"] = pairs["video"] - pairs["mp4"]
        for key in ("replay", "video", "draft"):
            visual = "replay_video" if key == "replay" else key
            if key + "_no_video" in row["modes"]:
                row.setdefault("video_delta_pairs", {})[key] = pairs[visual] - pairs[key + "_no_video"]
    write(output / "aggregates.json", result)
    return result


def main(argv):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "media-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Replay saved analysis and state pairs only")
    parser.add_argument("--references", type=Path)
    parser.add_argument(
        "--actions", type=Path, help="Optional private JSON mapping prediction SHA-256 to logged edit counts"
    )
    parser.add_argument(
        "--windows-release", type=Path, help="Installed version directory containing runtime/python"
    )
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--first-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args(argv)
    media = args.media_root.resolve(strict=True)
    if args.archive and (args.first_only or args.repeat or args.windows_release):
        parser.error("--archive only replays previously saved features")
    if args.score_only and not args.references:
        parser.error("--score-only requires --references")
    if not args.score_only:
        predict(
            args.plan,
            media,
            args.output,
            args.cases,
            args.repeat,
            args.windows_release,
            args.first_only,
            args.archive,
        )
    if args.references:
        evaluate(args.plan, media, args.output, args.references, args.actions)
