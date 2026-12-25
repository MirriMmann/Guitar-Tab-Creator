"""Compatibility import for the frozen benchmark commands."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tab_refiner import mediapipe_geometry as implementation

sys.modules[__name__] = implementation
