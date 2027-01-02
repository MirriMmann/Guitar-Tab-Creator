"""Offline installed-engine acceptance on a copy of a captured preview."""

import argparse
import base64
import json
import runpy
import shutil
import sys
from pathlib import Path
from threading import Event
from time import perf_counter
from uuid import UUID, uuid4


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_cache(store, pid, observations):
    from tab_refiner.model_runtime import hand_model
    from tab_refiner.vision import tracking_path

    directory = store.directory(pid)
    state = store.get(pid)
    tracking = read(tracking_path(directory, pid))
    cache = directory / "assets" / tracking["asset_id"] / "auto-hand-cache"
    (classical,) = cache.glob("*.json")
    fallback = read(classical)
    # The initial project inherits observations. Remove only the derived cache in this disposable copy.
    model_cache = cache.parent / "model-evidence-cache"
    if model_cache.is_dir():
        model_cache.rename(model_cache.with_name("inherited-model-cache"))

    def measure():
        start = perf_counter()
        report = hand_model(
            directory, state, tracking, Event(), lambda *_: None, observations=observations, fallback=fallback
        )
        if report["status"] != "ready":
            raise RuntimeError(report.get("reason"))
        return report, round(perf_counter() - start, 3)

    cold, a = measure()
    warm, b = measure()
    if cold["cache_hit"] or not warm["cache_hit"] or cold["frames"] != warm["frames"]:
        raise RuntimeError("Mismatched hand cache")
    return {"cold_hand_seconds": a, "cached_hand_seconds": b, "identical_frames": len(warm["frames"])}


def exercise(source, destination, check_hand):
    from tab_refiner.api import Command, apply_command
    from tab_refiner.gp import call_worker, import_gp
    from tab_refiner.process_memory import peak_memory
    from tab_refiner.project import Projects
    from tab_refiner.recording_preview import RecordingPreviews, file_digest

    pid = str(UUID(read(source / "capture.json")["preview_id"]))
    original = source / "library" / ".recording-previews" / pid
    destination.mkdir(parents=True, exist_ok=False)
    work = destination / "library"
    store = Projects(work)
    previews = RecordingPreviews(store)
    shutil.copytree(original, previews.root / pid)
    folder, preview = previews.read(pid)
    observations = read(folder / "acoustics.json")["features"]["observations"]
    start = perf_counter()
    previews.commit(pid, str(preview["revision"]))
    result = {"publish_seconds": round(perf_counter() - start, 3)}
    state = store.get(pid)
    event = next(n for n in state["score"]["events"] if not n["tie"] and not n.get("tie_destination"))
    identity = state["event_ids"][event["address"]]
    fret = event["fret"] - 1 if event["fret"] else 1

    def change(state, kind, payload):
        cmd = Command(
            kind=kind, payload=payload, expected_revision=state["revision"], idempotency_key=str(uuid4())
        )
        store.change(
            pid,
            state["revision"],
            cmd.idempotency_key,
            cmd.model_dump(),
            lambda s: apply_command(s, cmd),
            kind,
        )
        return Projects(work).get(pid)

    changed = change(state, "note", {"id": identity, "patch": {"fret": fret}})
    if not any(n["address"] == event["address"] and n["fret"] == fret for n in changed["score"]["events"]):
        raise RuntimeError("Edit lost after reopening")
    restored = change(changed, "undo", {})
    for key in ("score", "anchors", "timing", "event_ids"):
        if restored[key] != state[key]:
            raise RuntimeError("Undo changed " + key)
    raw = base64.b64decode(call_worker("export", score_json=restored["score"]["score_json"])["data"])
    output = destination / "roundtrip.gp"
    output.write_bytes(raw)
    again = import_gp(output.read_bytes())

    def signature(score):
        return [
            [n[k] for k in ("string", "fret", "beat_position", "duration_beats", "tie")]
            for n in score["events"]
        ]

    if again["diagnostics"] or signature(again) != signature(state["score"]):
        raise RuntimeError("Export differs")
    asset = restored["assets"][0]
    if (
        file_digest(store.directory(pid) / "assets" / asset["id"] / asset["source_file"])
        != preview["source_sha256"]
    ):
        raise RuntimeError("Video changed")
    result.update(
        edit_reopened=True,
        undo_reopened=True,
        gp_reimport=True,
        video_intact=True,
        notes=sum(not n["tie"] for n in again["events"]),
    )
    if check_hand:
        result.update(check_cache(store, pid, observations))
    result["peak_process_bytes"] = peak_memory()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--hand", action="store_true")
    args = parser.parse_args()
    root = args.release.resolve(strict=True)
    if not sys.flags.isolated or Path(sys.executable).resolve() != root / "runtime/python/python.exe":
        parser.error("Use installed Python with -I")
    helpers = runpy.run_path(str(Path(__file__).with_name("acceptance_capture.py")))
    sys.addaudithook(helpers["deny_network"])
    runpy.run_path(str(root / "entry.py"))
    cancel = runpy.run_path(str(Path(__file__).with_name("windows_models.py")))["check_cancel"]
    cancelled = cancel()
    result = exercise(args.capture.resolve(), args.destination.resolve(), args.hand)
    result.update(cancelled=cancelled, python_network_guard=True)
    (args.destination / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
