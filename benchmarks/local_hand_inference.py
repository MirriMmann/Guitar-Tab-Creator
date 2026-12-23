"""Run the pinned Hand Landmarker on a single selected profile."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.mediapipe_runtime import infer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prepared", "media-root", "model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--profile", choices=("full", "roi"), default="roi")
    args = parser.parse_args()
    infer(args, profiles=(args.profile,))
