"""Generate an original textured fretboard video with known motion and an occlusion."""

import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np

from tab_refiner.vision import fret_x, project_points


def calibration(matrix, pts=0, asset_id="fixture", track=0, strings=6):
    return {
        "asset_id": asset_id,
        "track": track,
        "source_pts_us": pts,
        "string_count": strings,
        "frets": [
            {
                "fret": f,
                "first": dict(zip(("x", "y"), project_points(matrix, [[fret_x(f), 0]])[0])),
                "last": dict(zip(("x", "y"), project_points(matrix, [[fret_x(f), 1]])[0])),
            }
            for f in (0, 12)
        ],
    }


def board_frame(index):
    width, height = 720, 400
    rng = np.random.default_rng(438)
    texture = np.full((140, 600, 3), (74, 110, 133), np.uint8)
    for x, y in rng.integers([3, 3], [597, 137], size=(650, 2)):
        cv2.circle(texture, (int(x), int(y)), 2, (35, 55, 65), -1)
    for f in range(13):
        x = round(float(fret_x(f)) / 0.5 * 599)
        cv2.line(texture, (x, 0), (x, 139), (220, 220, 220), 2)
    for y in np.linspace(6, 133, 6).astype(int):
        cv2.line(texture, (0, y), (599, y), (170, 185, 190), 1)
    shift = 6 * np.sin(index / 15)
    corners = np.float32([[100 + shift, 120], [620 + shift, 100], [630 + shift, 215], [90 + shift, 235]])
    matrix = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [0.5, 0], [0.5, 1], [0, 1]]), np.float32(corners / [width, height])
    )
    pixel = cv2.getPerspectiveTransform(np.float32([[0, 0], [599, 0], [599, 139], [0, 139]]), corners)
    image = cv2.warpPerspective(texture, pixel, (width, height), borderValue=(18, 25, 32))
    if 30 <= index < 40:
        image[:] = (18, 25, 32)
    return image, matrix


def create_fixture(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    truths = []
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=20)
        stream.width = 720
        stream.height = 400
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "veryfast"}
        for i in range(70):
            image, matrix = board_frame(i)
            truths.append({"pts_us": i * 50000, "matrix": matrix.tolist(), "occluded": 30 <= i < 40})
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = i
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    result = {
        "calibrations": [calibration(np.asarray(truths[i]["matrix"]), i * 50000) for i in (0, 40)],
        "truth": truths,
    }
    path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    create_fixture(parser.parse_args().output)
