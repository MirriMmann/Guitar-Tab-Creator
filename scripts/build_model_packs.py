"""Build offline Windows x64 component archives from pinned local wheel installations."""

import argparse
import ast
import base64
import hashlib
from importlib import metadata
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tab_refiner.model_pack import COMPONENTS, PINS, describe

ROOT = Path(__file__).resolve().parents[1]


def hand_files(site):
    """Only the Tasks hand API and its imports. Omit package-level drawing/audio imports."""
    todo = ["mediapipe.tasks.python.vision.hand_landmarker"]
    files = {"mediapipe/tasks/c/libmediapipe.dll"}
    while todo:
        mod = todo.pop()
        filename = mod.replace(".", "/") + ".py"
        if filename in files or not (site / filename).is_file():
            continue
        files.add(filename)
        for node in ast.walk(ast.parse((site / filename).read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mediapipe."):
                todo.append(node.module)
                todo.extend(node.module + "." + alias.name for alias in node.names)
            if isinstance(node, ast.Import):
                todo.extend(alias.name for alias in node.names if alias.name.startswith("mediapipe."))
    return files


def payload(name, site, weights):
    pkg, version, _, _, _ = COMPONENTS[name]
    dist = next(d for d in metadata.distributions(path=[str(site)]) if d.name.lower() == pkg)
    if dist.version != version:
        raise ValueError("Unexpected installed wheel version")
    selected = hand_files(site) if name == "hand" else None
    files = {
        "weights": weights.read_bytes(),
        "licenses/Apache-2.0.txt": (ROOT / "packaging/licenses/Apache-2.0.txt")
        .read_bytes()
        .replace(b"\r\n", b"\n"),
    }
    if name == "audio":
        files["licenses/basic-pitch-NOTICE.txt"] = (
            (ROOT / "benchmarks/basic-pitch-NOTICE.txt").read_bytes().replace(b"\r\n", b"\n")
        )
    for f in dist.files or ():
        path = f.as_posix()
        if path.startswith(pkg + "-") and ".dist-info/" in path:
            if path.split(".dist-info/")[1] not in {"METADATA", "licenses/LICENSE"}:
                continue
        elif selected is not None:
            if path not in selected:
                continue
        elif not (
            path
            in {
                "onnxruntime/__init__.py",
                "onnxruntime/LICENSE",
                "onnxruntime/ThirdPartyNotices.txt",
                "onnxruntime/Privacy.md",
            }
            or path.startswith("onnxruntime/capi/")
            and f.suffix in {".dll", ".pyd", ".py"}
        ):
            continue
        data = (site / f).read_bytes()
        signature = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        if not f.hash or f.hash.mode != "sha256" or signature != f.hash.value:
            raise ValueError("Wheel RECORD mismatch: " + path)
        files[path] = data
    if selected:
        if not selected <= files.keys():
            raise ValueError("Incomplete MediaPipe wheel")
        for filename in selected:
            for parent in Path(filename).parents:
                if parent != Path("."):
                    files[(parent / "__init__.py").as_posix()] = (
                        b"# Minimal hand-only import surface for Guitar Tab Refiner.\n"
                    )
        files["licenses/changes.txt"] = (
            b"MediaPipe Tasks by Google, Apache-2.0. Package initializers replaced; only Hand Landmarker imports and the original CPU library retained.\n"
        )
    return files


def build(name, site, weights, output):
    files = payload(name, site, weights)
    index = describe(name, files)
    pin = hashlib.sha256(index).hexdigest()
    if pin != PINS[name]:
        raise ValueError(f"Unapproved {name} manifest {pin}")
    with ZipFile(output, "x", ZIP_DEFLATED) as z:
        z.writestr("manifest.json", index)
        for path in sorted(files):
            z.writestr(path, files[path])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=COMPONENTS)
    parser.add_argument("site", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.component, args.site, args.weights, args.output)
