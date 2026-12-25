"""Windows Preview integration check. Use only on a clean throwaway installation."""

import argparse
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from zipfile import ZipFile


def deny_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Unexpected network access")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("packages", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("tuning")
    args = p.parse_args()
    root = args.release.resolve(strict=True)
    if not sys.flags.isolated or Path(sys.executable).resolve() != root / "runtime/python/python.exe":
        p.error("Run with the clean installation's python.exe -I -B")
    sys.addaudithook(deny_network)
    runpy.run_path(str(root / "entry.py"))
    import numpy as np

    from tab_refiner import model_pack, model_runtime, phrase_preview
    from tab_refiner.model_transport import hand_inference

    if model_pack.HOME.exists() or (root / "benchmarks").exists():
        p.error("Use a fresh installation without models or benchmarks")

    def status(audio, hand):
        current = model_runtime.model_availability()
        if current["audio"] != audio or current["hand"] != hand:
            raise RuntimeError(current)
        print("available", audio, hand, flush=True)

    def preview(enabled):
        phrase, _ = phrase_preview.extract_video_phrase(args.video, args.tuning, local_models=enabled)
        state = ((phrase.get("models") or {}).get("audio") or {}).get("status")
        print("audio", enabled, state, len(phrase["notes"]), flush=True)
        return state, [
            (n["midi"], n["onset_us"], n["offset_us"], n["string"], n["fret"]) for n in phrase["notes"]
        ]

    status(False, False)
    classical = preview(False)[1]
    if preview(True) != ("unavailable", classical):
        raise RuntimeError("No-pack fallback differs from the classical path")
    with TemporaryDirectory() as temp:
        invalid = Path(temp) / "invalid.zip"
        with ZipFile(invalid, "w") as z:
            z.writestr("manifest.json", b"{}")
        try:
            model_pack.install("audio", invalid)
        except ValueError:
            pass
        else:
            raise RuntimeError("Damaged archive was accepted")
    model_pack.install("hand", args.packages / "hand.zip")
    status(False, True)
    if preview(True) != ("unavailable", classical):
        raise RuntimeError("Missing audio altered the classical result")
    model_pack.install("audio", args.packages / "audio.zip")
    status(True, True)
    if preview(False)[1] != classical or preview(True)[0] != "ready":
        raise RuntimeError("Opt-in switch failed")
    # Exercise the actual worker with bounded pixels without a source file.
    from tab_refiner import model_transport

    original = model_transport.iter_indexed_frames
    try:
        model_transport.iter_indexed_frames = lambda *_: iter([(1, np.zeros((96, 96, 3), dtype=np.uint8))])
        hand_inference(
            model_runtime.resolve_model("hand"),
            None,
            {
                "width": 96,
                "height": 96,
                "source_start_us": 0,
                "frames": [{"source_pts_us": 1, "matrix": 1, "valid": True, "roi": (1, 1, 82, 82)}],
            },
            Event(),
            lambda *_: None,
        )
    finally:
        model_transport.iter_indexed_frames = original
    print(
        "Verified clean install, component independence, damaged pack, opt-in and isolated workers",
        flush=True,
    )


if __name__ == "__main__":
    main()
