"""Measure camera coverage on an MP4 without a reference GP. No accuracy claims."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from tab_refiner.audio_draft import TUNINGS
from tab_refiner.media import probe_media
from tab_refiner.phrase_review import review_points
from tab_refiner.recording_preview import file_digest
from tab_refiner.video_frames import iter_indexed_frames
from tab_refiner.vision import project_points


def nut_offset(image, matrix):
    """Distance to the bright ridge normal to the predicted nut in source pixels."""
    a, b = project_points(matrix, [[0, 0], [0, 1]]) * image.shape[::-1]
    length = np.linalg.norm(b - a)
    if length < 5:
        return None
    direction = (b - a) / length
    normal = np.array([-direction[1], direction[0]])
    x = np.arange(-16, 17)
    points = np.linspace(a, b, 35)[4:-4, None, :] + normal * x[:, None]
    if np.any(points < 0) or np.any(points >= np.array(image.shape[::-1]) - 1):
        return None
    profile = np.median(cv2.remap(image, points.astype(np.float32), None, cv2.INTER_LINEAR), axis=0)
    if profile.max() < 125 or np.ptp(profile) < 50:
        return None
    weights = np.maximum(profile - 0.5 * (np.percentile(profile, 10) + profile.max()), 0)
    if not weights.sum():
        return None
    return float(np.average(x, weights=weights))


def nut_check(source, tracking):
    frames = {f["source_pts_us"]: f for f in tracking["frames"] if f["valid"]}
    if not frames:
        return {"measured": 0}
    cancel = Event()
    start = probe_media(source, cancel)["source_start_us"]
    offsets = []
    for t, gray in iter_indexed_frames(
        source, start, min(frames), max(frames), frames, cancel, pixel_format="gray"
    ):
        value = nut_offset(gray, frames[t]["matrix"])
        if value is not None:
            offsets.append(abs(value))
    result = {"measured": len(offsets)}
    if offsets:
        result.update(
            median_px=round(float(np.median(offsets)), 3), p95_px=round(float(np.percentile(offsets, 95)), 3)
        )
    return result


def summary(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf8"))

    source = folder / "source.mp4"
    data = read("data.json")
    if data["source_sha256"] != file_digest(source):
        raise ValueError("Preview belongs to another recording")
    camera, visual = read("output.json")
    audio = data["phrase"]
    phrase = visual or audio
    fields = ("onset_us", "offset_us", "midi", "string", "fret")
    rows = [[n[key] for key in fields] for n in phrase["notes"]]
    frozen = json.dumps(rows, allow_nan=False).encode()
    original = {n["observation_id"]: n for n in audio["notes"]}
    changes = 0
    comparable = 0
    for n in phrase["notes"]:
        prev = original.get(n["observation_id"])
        if prev and all(n[k] == prev[k] for k in fields[:3]):
            comparable += 1
            changes += int((n["string"], n["fret"]) != (prev["string"], prev["fret"]))
    queue = review_points(phrase)
    result = {
        "source_sha256": data["source_sha256"],
        "prediction_sha256": hashlib.sha256(frozen).hexdigest(),
        "status": camera["status"],
        "manual": camera.get("manual", False),
        "attacks": len({r[0] for r in rows}),
        "supported": camera.get("supported", 0),
        "notes": len(rows),
        "same_pitch_and_times": comparable,
        "position_changes": changes,
        "review_points": len(queue),
        "review_reasons": dict(Counter(r for p in queue for r in p["reasons"])),
    }
    if camera.get("observations_sha256"):
        if file_digest(folder / "observations.json") != camera["observations_sha256"]:
            raise ValueError("Stale camera cache")
        tracking = read("observations.json")["tracking"]
        if tracking["source_sha256"] != data["source_sha256"]:
            raise ValueError("Tracking belongs to another recording")
        result.update(sampled=tracking["summary"]["frames"], tracked=tracking["summary"]["valid_frames"])
        if camera.get("proposal", {}).get("oblique"):
            result["nut"] = nut_check(source, tracking)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="An existing preview, or a fresh directory for --video")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--tuning", choices=sorted(TUNINGS), default="standard")
    args = parser.parse_args()
    if args.video:
        from benchmarks.preview_camera import capture

        video = args.video.resolve(strict=True)
        case = {"video": {"relative_path": video.name, "sha256": file_digest(video)}, "tuning": args.tuning}
        capture(args.folder, case, video.parent)
    print(json.dumps(summary(args.folder), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
