"""CPU inference worker. stdin carries only mono float32 PCM or framed RGB crops."""

import json
import os
import struct
import sys
from pathlib import Path

FRAME = struct.Struct("!q6I")


def audio(stream, output, weights):
    import numpy as np

    from tab_refiner.basic_pitch_onnx import MAX_SAMPLES, BasicPitchOnnx

    raw = stream.read(MAX_SAMPLES * 4 + 1)
    if not raw or len(raw) % 4:
        raise ValueError("Invalid PCM length")
    result = BasicPitchOnnx(weights).infer(np.frombuffer(raw, dtype="<f4"))
    for name in ("note", "onset"):
        output.write(result[name].astype("<f4", copy=False).tobytes())


def hand(stream, output, weights):
    import numpy as np

    from tab_refiner.hand_detector import PROTOCOL, HandDetector, check_memory

    records = []
    with HandDetector(weights) as detector:
        while header := stream.read(FRAME.size):
            pts, width, height, l, t, r, b = FRAME.unpack(header)
            if (
                len(records) >= PROTOCOL["max_sampled_frames"]
                or width * height > PROTOCOL["max_frame_pixels"]
                or not (l < r <= width and t < b <= height)
            ):
                raise ValueError("Invalid RGB crop")
            size = (r - l) * (b - t) * 3
            rgb = np.frombuffer(stream.read(size), dtype=np.uint8).reshape(b - t, r - l, 3)
            hands = detector.detect(rgb, (l, t, r, b), original=(height, width))
            records.append([pts, hands])
            check_memory()
    output.write(json.dumps(records, allow_nan=False, separators=(",", ":")).encode())


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    name, weight_path = sys.argv[1:]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if sys.flags.no_site:
        # Installed workers use only their own embedded runtime and verified component.
        runtime = Path(sys.executable).parent
        sys.path.extend([str(runtime / "Lib/site-packages"), str(runtime / "optional" / name)])
    {"audio": audio, "hand": hand}[name](sys.stdin.buffer, sys.stdout.buffer, Path(weight_path))
