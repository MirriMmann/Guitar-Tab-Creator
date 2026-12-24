"""Local smoke test of real media. Does not evaluate note recognition accuracy."""

import json
import time
from threading import Event

import cv2
import numpy as np

from tab_refiner.gp import ROOT
from tab_refiner.media import prepare_media, source_frame


def main():
    cases = []
    for source in sorted((ROOT / "real-test").rglob("*.mp4")):
        folder = ROOT / "artifacts/stage1/real-media" / source.stem
        folder.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        metadata = prepare_media(
            source, folder, Event(), lambda stage, message, name=source.name: print(name, stage, flush=True)
        )
        times = metadata["frames_us"]
        inspected = []
        for target in (times[0], times[len(times) // 2], times[-1]):
            data, pts = source_frame(str(source), target, metadata["source_start_us"])
            assert abs(pts - target) <= 1
            assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (
                metadata["height"],
                metadata["width"],
            )
            inspected.append({"requested_us": target, "decoded_us": pts})
        cases.append(
            {
                "name": source.name,
                "width": metadata["width"],
                "height": metadata["height"],
                "nominal_rate": metadata["nominal_rate"],
                "duration_us": metadata["duration_us"],
                "channels": metadata["channels"],
                "frames": len(times),
                "waveform_bins": len(metadata["peaks"]),
                "frame_checks": inspected,
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "status": "media decoding and source PTS checks passed",
            }
        )
        (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf8")
    if not cases:
        raise SystemExit("Нет MP4 в real-test")
    report = {
        "scope": "Local media smoke test only; GP drafts and ground truth are not yet available.",
        "contains_private_media": False,
        "cases": cases,
    }
    output = ROOT / "artifacts/stage1/real-media-report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
