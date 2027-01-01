"""Visual availability only. No downloads, audio, predictions of notes or reference tablatures."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import cv2

SOURCE = "linoyts/wan_strumming_guitar"
REVISION = "26e9f8ba6d43701c888f6d5badadb57860c704e9"
# Hugging Face LFS SHA-256 in numeric clip order, Apache-2.0.
HASHES = (
    "2be25641a91d1dd0b634c373d2723778e9f3d7fd9898296df74ef53566e00b20",
    "011b07c2a4096ca4a43b2c9ef277eb6fd4000b0128bb3a2b425daa6265fbda82",
    "e07be32dbf2d86d4804dadc1a6aaf3865777df9133c5c6d9f896bb29e1b23db8",
    "c3796d922d2708cc2af0b070f927ce2242e363685f91fd528b09e889b4217ccd",
    "f9a6f822a268d4f4a30626090b54ddf98ad530ea8054834b71ccd0dd44e20ec2",
    "6461efd8edf6ecb58deef66177ef09563eae432ec1be899e0ff8d816bda9c939",
    "bdd85728d71cd30647e63557b7d959c7b79b6cc995697284c0caa4df4473fa2f",
    "e3b9bb7520f4b673fe7942522a41fdfc2e98ba9c4dad2e9322532c8a3242f77c",
    "ca23253a22cc40b56bc6f7a84b67ee3dfb3daaa984ab70ffbf82ceafe2ac7d59",
    "1d1d561d68f4b320b36b5581fdd35b069ed8fe8e4ac4a3dd0748f461fcb6877f",
)


def windows(path, digest):
    if path.stat().st_size > 20_000_000 or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Wrong clip or revision: {path.name}")
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - 15) > 0.01:
            raise ValueError("Expected a 15 fps clip")
        frames = []
        for i in range(72):
            if not video.grab():
                raise ValueError("Short clip")
            if i % 32 < 8:
                ok, image = video.retrieve()
                if not ok or image.shape != (480, 832, 3):
                    raise ValueError("Invalid frame")
                frames.append((round(i * 1_000_000 / 15), image))
                if len(frames) == 8:
                    yield frames
                    frames = []
    finally:
        video.release()


def grid_observation(frames):
    """Measure detection and internal consistency, without assuming correct fret labels."""
    from benchmarks.camera_coverage import nut_offset
    from tab_refiner.neck_detection import calibration_for, propose

    images = {t: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for t, img in frames}
    grid = propose(images.items(), 6)
    result = {"grid": grid is not None, "numbered": bool(grid and grid["number"] is not None)}
    if result["numbered"]:
        _, quality = calibration_for(grid, grid["number"], "preview", 6)
        offset = nut_offset(images[grid["pts_us"]], quality["matrix"])
        result.update(
            frame_us=grid["pts_us"],
            wires=len(grid["numbers"]),
            max_control_error_px=round(max(quality["check_errors_px"]), 3),
            nut_offset_px=round(offset, 3) if offset is not None else None,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hand-model", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.hand_model:
        from tab_refiner.hand_detector import HandDetector

        context = HandDetector(args.hand_model)
    else:
        context = nullcontext()
    counts = {}
    with context as detector:
        for i, sha in enumerate(HASHES):
            results = []
            for frames in windows(args.clips / f"{i}.mp4", sha):
                if detector is not None:
                    hands = [
                        len(detector.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (0, 0, 832, 480)))
                        for _, img in frames
                    ]
                    results.append(
                        {"any_hand": sum(n > 0 for n in hands), "two_hands": sum(n == 2 for n in hands)}
                    )
                else:
                    results.append(grid_observation(frames))
            counts[str(i)] = results
    args.output.write_text(
        json.dumps(
            {"source": SOURCE, "revision": REVISION, "opencv": cv2.__version__, "clips": counts}, indent=2
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
