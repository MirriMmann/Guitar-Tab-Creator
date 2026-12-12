"""Original joint video/audio fixture for the stage4 end-to-end review."""

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from scripts.vision_fixture import create_fixture
from tab_refiner.media import binaries


def create(path, automatic=False):
    path = Path(path)
    silent = path.with_name("silent.mp4")
    if automatic:
        from scripts.automatic_hand_fixture import create as create_colour

        truth = create_colour(silent)
        from scripts.vision_fixture import board_frame

        for i, frame in enumerate(truth["truth"]):
            frame["matrix"] = board_frame(i)[1].tolist()
    else:
        truth = create_fixture(silent)
    audio = path.with_suffix(".wav")
    samples = np.zeros(round(3.5 * 44100), dtype=np.float32)
    for i, midi in enumerate((64, 67, 69, 71)):
        t = np.arange(round(0.42 * 44100)) / 44100
        envelope = np.minimum(t / 0.005, 1) * np.minimum((0.42 - t) / 0.02, 1)
        start = round((0.3 + i * 0.5) * 44100)
        samples[start : start + len(t)] += (
            np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t) * envelope * 0.5
        )
    with wave.open(str(audio), "wb") as output:
        output.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        output.writeframes((samples * 32767).astype("<i2").tobytes())
    ffmpeg, _ = binaries()
    subprocess.run(
        [
            str(ffmpeg),
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(silent),
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    path.with_suffix(".json").write_text(json.dumps(truth), encoding="utf8")


if __name__ == "__main__":
    create(sys.argv[1], automatic="--automatic-hand" in sys.argv[2:])
