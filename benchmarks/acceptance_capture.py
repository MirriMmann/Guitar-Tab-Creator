"""Capture installed #25 recording previews without loading reference scores."""

import argparse
import hashlib
import json
import re
import runpy
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def deny_network(event, _):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Unexpected network access")


def capture(case, video, folder):
    from tab_refiner.phrase_preview import extract_video_phrase, phrase_preview
    from tab_refiner.process_memory import peak_memory
    from tab_refiner.project import Projects
    from tab_refiner.recording_preview import RecordingPreviews, RecordingVision

    previews = RecordingPreviews(Projects(folder / "library"))
    capture_data = {}
    start = perf_counter()
    phrase, track = extract_video_phrase(video, case["tuning"], local_models=True, capture=capture_data)
    audio = phrase["models"]["audio"]
    if audio["status"] != "ready":
        raise ValueError("Audio model unavailable")
    base = phrase_preview(phrase, track, 24)
    preview = previews.prepare(
        video, video.name, case["tuning"], None, phrase, track, base, capture_data, True
    )
    pid = preview["preview_id"]
    audio_seconds = perf_counter() - start
    result = previews.camera(pid, RecordingVision(expected_version=preview["version"]))
    elapsed = perf_counter() - start
    _, data = previews.read(pid)
    camera = data["vision"]

    def snapshot(notes, rendered):
        return {
            "notes": notes,
            "queue": rendered["review_points"],
            "bpm": rendered["bpm"],
            "bars": rendered["bar_count"],
            "subdivision": rendered["subdivision"],
        }

    return {
        "audio": snapshot(phrase["notes"], base),
        "auto": snapshot(data["phrase"]["notes"], result),
        "preview_id": pid,
        "seconds": round(elapsed, 3),
        "audio_seconds": round(audio_seconds, 3),
        "process_high_water": peak_memory(),
        "source_sha256": data["source_sha256"],
        "audio_model": audio["model_sha256"],
        "vision": {
            k: camera.get(k)
            for k in ("status", "detector", "model_sha256", "supported", "attacks", "coverage")
        },
    }


def resume_manifest(output, expected, names):
    if (output / "predictions.json").exists():
        raise ValueError("Completed predictions are immutable")
    manifest = json.loads((output / "progress.json").read_text(encoding="utf8"))
    if {**manifest, "cases": {}} != expected or not set(manifest["cases"]).issubset(names):
        raise ValueError("Run settings or cases changed")
    for name, fingerprint in manifest["cases"].items():
        if not re.fullmatch("[a-zA-Z0-9_-]+", name) or digest(output / name / "capture.json") != fingerprint:
            raise ValueError("Saved prediction changed")
    return manifest


def checkpoint(output, manifest):
    temporary = output / "progress.tmp"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    temporary.replace(output / "progress.json")


def capture_case(output, name, row, source):
    # Keep interrupted captures separate from completed recordings. Never replace an existing case.
    target = output / name
    if target.exists():
        raise FileExistsError(target)
    folder = Path(mkdtemp(prefix=".pending-", dir=output))
    prediction = capture(row, source, folder)
    if prediction["source_sha256"] != row["video"]["sha256"]:
        raise ValueError("Recording changed")
    path = folder / "capture.json"
    path.write_text(json.dumps(prediction, allow_nan=False), encoding="utf8")
    fingerprint = digest(path)
    folder.rename(target)
    return prediction, fingerprint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--media", type=Path, default=Path("real-test"))
    parser.add_argument(
        "--source",
        action="store_true",
        help="Run a separate development parity capture using the repository as release",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Verify the saved manifest and skip completed recordings"
    )
    options = parser.parse_args()
    root = options.release.resolve(strict=True)
    sys.addaudithook(deny_network)
    if options.source:
        if root != Path(__file__).resolve().parents[1]:
            parser.error("For source parity specify the repository root")
    else:
        if not sys.flags.isolated or Path(sys.executable).resolve() != root / "runtime/python/python.exe":
            parser.error("Use the installed interpreter with -I")
        runpy.run_path(str(root / "entry.py"))
    from tab_refiner import fusion, model_runtime

    if not Path(fusion.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Unexpected backend")
    status = model_runtime.model_availability()
    if not status["audio"] or not status["hand"]:
        raise RuntimeError("Install both local packs")
    plan = json.loads(options.plan.read_text(encoding="utf8"))
    output = options.output.resolve()
    if not options.resume:
        output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "plan_sha256": digest(options.plan),
        "release": "source" if options.source else root.name,
        "phrase": fusion.TRANSCRIPTION_VERSION,
        "fusion": fusion.ALGORITHM,
        "cases": {},
    }
    if options.resume:
        manifest = resume_manifest(output, manifest, options.cases)
    else:
        checkpoint(output, manifest)
    for name in options.cases:
        if not re.fullmatch("[a-zA-Z0-9_-]+", name):
            raise ValueError("Invalid case")
        row = plan[name]
        source = (options.media / row["video"]["relative_path"]).resolve(strict=True)
        if not source.is_relative_to(options.media.resolve()) or digest(source) != row["video"]["sha256"]:
            raise ValueError("Wrong recording")
        if name in manifest["cases"]:
            continue
        prediction, fingerprint = capture_case(output, name, row, source)
        manifest["cases"][name] = fingerprint
        checkpoint(output, manifest)
        print(
            name,
            prediction["seconds"],
            prediction["vision"]["status"],
            len(prediction["auto"]["notes"]),
            flush=True,
        )
    (output / "progress.json").rename(output / "predictions.json")


if __name__ == "__main__":
    main()
