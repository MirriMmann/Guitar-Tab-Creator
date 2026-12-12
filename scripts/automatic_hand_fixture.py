"""Original coloured hand-like region fixture; not a biological contact benchmark."""

import json
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.vision_fixture import board_frame, calibration
from tab_refiner.vision import fret_x, project_points


def create(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    truths = []
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=20)
        stream.width, stream.height = 720, 400
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "veryfast"}
        for i in range(70):
            image, matrix = board_frame(i)
            image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            if not 30 <= i < 40:
                points = project_points(
                    matrix, [[fret_x(8), 0.05], [fret_x(10), 0.05], [fret_x(10), 0.95], [fret_x(8), 0.95]]
                )
                cv2.fillConvexPoly(image, np.round(points * [720, 400]).astype(np.int32), (100, 145, 200))
            truths.append({"source_pts_us": i * 50000, "occluded": 30 <= i < 40})
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = i
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    result = {"calibrations": [calibration(board_frame(i)[1], i * 50000) for i in (0, 40)], "truth": truths}
    path.with_suffix(".json").write_text(json.dumps(result), encoding="utf8")
    return result
