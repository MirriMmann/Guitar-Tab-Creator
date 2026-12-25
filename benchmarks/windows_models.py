"""Capture #17 first passes and optional hand evidence, without control tabs.

Run using the embedded interpreter (-I -B) or the development environment.
"""

import argparse
import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Timer


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def capture_hand(video, archive, case):
    from tab_refiner.model_runtime import hand_model

    info = read(archive)[case]
    state = info["state"]
    folder = archive.parent.parent.resolve()
    analysis = (folder / info["analysis"]).resolve(strict=True)
    if not analysis.is_relative_to(folder) or analysis.parent.name != "analyses":
        raise ValueError("Invalid local analysis path")
    tracking_id = read(analysis)["fusion"]["tracking_id"]
    track_path = (analysis.parents[1] / "vision-tracks" / (tracking_id + ".json")).resolve(strict=True)
    if not track_path.is_relative_to(analysis.parents[1]):
        raise ValueError("Invalid tracking path")
    tracking = read(track_path)
    asset = next(a for a in state["assets"] if a["id"] == tracking["asset_id"])
    with TemporaryDirectory() as tmp:
        destination = Path(tmp) / "assets" / asset["id"] / "sample.mp4"
        if (
            not destination.resolve().is_relative_to(Path(tmp).resolve())
            or digest(video) != asset["source_sha256"]
        ):
            raise ValueError("Wrong source")
        destination.parent.mkdir(parents=True)
        shutil.copyfile(video, destination)
        asset["source_file"] = "sample.mp4"
        report = hand_model(Path(tmp), state, tracking, Event(), lambda *_: None)
        if report["status"] != "ready":
            raise ValueError(report["reason"])
        again = hand_model(Path(tmp), state, tracking, Event(), lambda *_: None)
        if not again.get("cache_hit") or report["frames"] != again["frames"]:
            raise ValueError("Hand cache mismatch")
        return {
            **report["summary"],
            "frames_sha256": hashlib.sha256(
                json.dumps(report["frames"], sort_keys=True, allow_nan=False).encode()
            ).hexdigest(),
        }


def check_cancel():
    import numpy as np

    from tab_refiner.errors import Cancelled
    from tab_refiner.model_runtime import resolve_model
    from tab_refiner.model_transport import audio_inference

    cancel = Event()
    runtime = resolve_model("audio")
    timer = Timer(0.25, cancel.set)
    timer.start()
    try:
        audio_inference(runtime, np.zeros(22050 * 30, dtype=np.float32), cancel)
    except Cancelled:
        return True
    finally:
        timer.cancel()
    raise RuntimeError("Audio cancellation failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--media", type=Path, default=Path("real-test"))
    parser.add_argument("--installed", type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--classical", action="store_true")
    args = parser.parse_args()
    if args.installed:
        root = args.installed.resolve(strict=True)
        if Path(sys.executable).resolve() != root / "runtime/python/python.exe" or not sys.flags.isolated:
            parser.error("Use the installed interpreter with -I")
        runpy.run_path(str(root / "entry.py"))
    from tab_refiner import model_runtime, phrase_preview

    if args.installed and not Path(model_runtime.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Expected isolated runtime")
    plan = read(args.plan)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    status = model_runtime.model_availability()
    print(status, flush=True)
    manifest = {"plan_sha256": digest(args.plan), "versions": {"issue": 17}, "cases": {}}
    if status["audio"] and not args.classical:
        manifest["cancelled"] = check_cancel()
    for case in args.cases or plan:
        if not case.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid case")
        spec = plan[case]
        video = (args.media / spec["video"]["relative_path"]).resolve(strict=True)
        if not video.is_relative_to(args.media.resolve()) or digest(video) != spec["video"]["sha256"]:
            raise ValueError("Wrong video")
        phrase, track = phrase_preview.extract_video_phrase(
            video, spec["tuning"], local_models=not args.classical
        )
        preview = phrase_preview.phrase_preview(phrase, track, 24)
        model = (phrase.get("models") or {}).get("audio") or {}
        if status["audio"] and not args.classical and model.get("status") != "ready":
            raise RuntimeError(model.get("reason", "Missing audio evidence"))
        mode = "windows" if args.installed else "mp4"
        path = output / case / (mode + ".json")
        path.parent.mkdir()
        path.write_text(
            json.dumps(
                {
                    "notes": phrase["notes"],
                    "queue": preview["review_points"],
                    "models": {"audio": {k: model.get(k) for k in ("status", "model_sha256", "algorithm")}},
                },
                allow_nan=False,
            ),
            encoding="utf8",
        )
        row = manifest["cases"][case] = {"tuning": spec["tuning"], "predictions": {mode: digest(path)}}
        print(case, len(phrase["notes"]), model.get("status"), flush=True)
        if case == "seven" and args.archive and status["hand"] and not args.classical:
            row["hand"] = capture_hand(video, args.archive, case)
            print(row["hand"], flush=True)
        (output / "predictions.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
