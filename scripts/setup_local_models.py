"""Explicit installation of the optional, isolated recognition models."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tab_refiner.model_runtime import configured_model, model_manifest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([str(a) for a in args], cwd=ROOT, check=True)


def main():
    models = model_manifest()
    uv = ROOT / ".tools" / "bootstrap" / "bin" / ("uv.exe" if os.name == "nt" else "uv")
    if not uv.is_file():
        uv = shutil.which("uv")
    if not uv:
        raise SystemExit("Run the project setup first or install uv.")
    definitions = {
        "audio": (
            "basic_pitch_comparison",
            "basic-pitch-runtime.lock",
            "basic_pitch/saved_models/icassp_2022/nmp.onnx",
        ),
        "hand": ("mediapipe_comparison", "mediapipe-hand.lock", "hand_landmarker.task"),
    }
    for name, (module, lock, weight) in definitions.items():
        if configured_model(name) is not None:
            print(name, "already configured")
            continue
        folder = ROOT / ".local" / "models" / name
        upstream = folder / "upstream"
        runtime = folder / "runtime-env"
        weights = upstream / weight
        python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not weights.is_file():
            run(sys.executable, "-m", "benchmarks." + module, "fetch", "--output", upstream)
        if not python.is_file():
            run(uv, "venv", runtime, "--python", sys.executable)
        run(uv, "pip", "install", "--python", python, "--require-hashes", "-r", ROOT / "benchmarks" / lock)
        run(uv, "pip", "check", "--python", python)
        models[name] = {
            "python": python.relative_to(ROOT).as_posix(),
            "weights": weights.relative_to(ROOT).as_posix(),
        }
    path = Path(os.environ.get("TAB_REFINER_MODELS_CONFIG", ROOT / ".local" / "local-models.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(models, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)
    print("Local recognition model environments configured.")


if __name__ == "__main__":
    main()
