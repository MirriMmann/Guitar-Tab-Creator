"""Local model subprocess entry point, independent of project data layouts."""

import argparse
import json
import sys
from pathlib import Path
from threading import Event

# Only the optional interpreter runs this file.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def audio(args):
    import numpy as np

    from benchmarks.basic_pitch_onnx import MODEL_SHA256, PROFILES, BasicPitchOnnx, note_candidates

    samples = np.load(args.pcm, allow_pickle=False)
    cancel = Event()
    activations = BasicPitchOnnx(args.model).infer(samples, cancel)
    duration = round(len(samples) / 22050 * 1e6)
    profiles = {
        name: note_candidates(activations, duration, settings, cancel) for name, settings in PROFILES.items()
    }
    np.savez(args.output / "activations.npz", note=activations["note"], onset=activations["onset"])
    (args.output / "result.json").write_text(
        json.dumps({"model_sha256": MODEL_SHA256, "profiles": profiles}, allow_nan=False), encoding="utf8"
    )


def main():
    import os

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcm", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audio(parser.parse_args())


if __name__ == "__main__":
    main()
