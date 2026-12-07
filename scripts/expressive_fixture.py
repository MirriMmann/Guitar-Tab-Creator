"""Original continuous-pitch bend and reference events for local tests."""

import json
import sys
import wave
from pathlib import Path

import numpy as np


def create(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 44100
    samples = np.zeros(rate * 4, np.float32)
    truth = []
    for i, (midi, start, duration) in enumerate(
        ((64, 0.3, 1.0), (67, 1.5, 0.42), (69, 2.0, 0.42), (71, 2.5, 0.42))
    ):
        t = np.arange(round(duration * rate)) / rate
        cents = np.zeros_like(t)
        if i == 0:
            cents = np.interp(t, [0, 0.15, 0.65, 1.0], [0, 0, 200, 200])
        frequency = 440 * 2 ** ((midi - 69 + cents / 100) / 12)
        phase = 2 * np.pi * np.cumsum(frequency) / rate
        envelope = np.minimum(t / 0.005, 1) * np.minimum((duration - t) / 0.02, 1)
        tone = (np.sin(phase) + 0.18 * np.sin(phase * 2)) * envelope * 0.4
        offset = round(start * rate)
        samples[offset : offset + len(t)] += tone
        truth.append(
            {
                "midi": midi,
                "onset_us": round(start * 1e6),
                "offset_us": round((start + duration) * 1e6),
                "technique": "bend" if i == 0 else None,
                "depth_cents": 200 if i == 0 else 0,
            }
        )
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes((samples * 32767).astype("<i2").tobytes())
    path.with_suffix(".json").write_text(json.dumps(truth, indent=2), encoding="utf8")
    return truth


if __name__ == "__main__":
    create(sys.argv[1])
