"""Isolated bundled Python entry; no global Python/Node or user site packages."""

import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
os.environ["TAB_REFINER_APP_ROOT"] = str(root)
os.environ["TAB_REFINER_NODE"] = str(root / "runtime/node/node.exe")
os.environ["TAB_REFINER_FFMPEG"] = str(root / "runtime/media/ffmpeg.exe")
os.environ["TAB_REFINER_FFPROBE"] = str(root / "runtime/media/ffprobe.exe")
os.environ["TAB_REFINER_DECODER_APPCONTAINER"] = "1"
sys.path.insert(0, str(root / "src"))

if __name__ == "__main__":
    runpy.run_module("tab_refiner", run_name="__main__")
