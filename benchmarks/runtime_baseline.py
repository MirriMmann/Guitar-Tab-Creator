"""60-second CPU DSP timing, separate from end-to-end acceptance and accuracy."""

import hashlib
import json
import os
import platform
import threading
import time
from pathlib import Path

from benchmarks.process_memory import peak_memory
from tab_refiner.runtime import configure_threads

configure_threads()
import numpy as np

from tab_refiner.audio import AudioConfig, extract_features


def main():
    rate = 44100
    samples = np.zeros(rate * 60, dtype=np.float32)
    for i in range(120):
        midi = (64, 67, 69, 71)[i % 4]
        t = np.arange(round(rate * 0.42)) / rate
        envelope = np.minimum(np.minimum(t / 0.005, (0.42 - t) / 0.02), 1)
        samples[i * rate // 2 : i * rate // 2 + len(t)] = (
            np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t) * envelope * 0.5
        ).astype(np.float32)
    checksum = hashlib.sha256(samples).hexdigest()
    started = time.perf_counter()
    result = extract_features(samples, AudioConfig(), cancel=threading.Event(), progress=lambda *args: None)
    seconds = time.perf_counter() - started
    report = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "duration_seconds": 60,
        "rate": rate,
        "pcm_sha256": checksum,
        "algorithm": result["algorithm"],
        "seconds": seconds,
        "process_peak_working_set_bytes": peak_memory(),
        "frames": len(result["frames"]),
        "observations": len(result["observations"]),
        "scope": "Generated monophonic PCM, CPU DSP only. Excludes installation, decoder, alignment, video, browser and user review. Not a held-out accuracy test or proof of full 60s 1080p target. Memory is this process only.",
    }
    target = Path(__file__).resolve().parents[1] / "docs/reports/stage6-runtime.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
