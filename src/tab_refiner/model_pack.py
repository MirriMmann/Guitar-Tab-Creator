"""Version-bound offline optional components for the installed Windows Python."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

COMPONENTS = {
    "audio": (
        "onnxruntime",
        "1.23.2",
        "Basic Pitch 0.4.0",
        "MIT + Apache-2.0",
        "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec",
    ),
    "hand": (
        "mediapipe",
        "0.10.32",
        "Hand Landmarker float16 v1",
        "Apache-2.0",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
}
PINS = {
    "audio": "ea87505ef82e4d698a7d888cb926950ae9624f442d893d9e5fd6f593778a04d9",
    "hand": "5f055e96ead62fe710ecdebd19ab2912a638e85b7eabad37db4e65266bb98763",
}
ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "runtime/python/optional"
MAX_BYTES = 128 * 1024**2


def describe(name, files):
    pkg, version, model, license_info, sha = COMPONENTS[name]
    if hashlib.sha256(files["weights"]).hexdigest() != sha:
        raise ValueError("Unexpected model weights")
    data = {
        "format": 1,
        "platform": "cp312-win_amd64",
        "component": name,
        "package": pkg,
        "version": version,
        "model": model,
        "license": license_info,
        "files": {k: [len(v), hashlib.sha256(v).hexdigest()] for k, v in files.items()},
    }
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def approved(name, raw):
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError("Версия, лицензии или состав пакета не совпадают с выпуском")
    return json.loads(raw)["files"]


def ordinary(p):
    if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()):
        raise ValueError("Ссылки внутри пакета не поддерживаются")


def verify(name, folder):
    ordinary(folder)
    manifest = folder / "manifest.json"
    ordinary(manifest)
    with manifest.open("rb") as f:
        files = approved(name, f.read(65537))
    expected = set(files) | {"manifest.json"}
    for directory, dirs, filenames in os.walk(folder, onerror=raise_error):
        for entry in dirs + filenames:
            p = Path(directory) / entry
            ordinary(p)
            key = p.relative_to(folder).as_posix()
            if entry in dirs:
                if not any(k.startswith(key + "/") for k in files):
                    raise ValueError("Неизвестная папка пакета")
                continue
            if key not in expected:
                raise ValueError("Посторонний файл в пакете")
            expected.remove(key)
            if key in files:
                size, sha = files[key]
                if p.stat().st_size != size or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                    raise ValueError("Повреждён компонент модели")
    if expected:
        raise ValueError("В пакете отсутствуют файлы")
    return folder / "weights"


def raise_error(error):
    raise error


def install(name, archive, home=HOME):
    # The executable pins the complete inventory. Never use archive paths before authentication.
    if archive.stat().st_size > MAX_BYTES:
        raise ValueError("Слишком большой пакет")
    ordinary(home)
    home.mkdir(exist_ok=True)
    target = home / name
    with ZipFile(archive) as z:
        members = z.infolist()
        if (
            len(members) > 256
            or sum(x.file_size for x in members) > MAX_BYTES
            or z.getinfo("manifest.json").file_size > 65536
        ):
            raise ValueError("Недопустимый размер пакета")
        files = approved(name, z.read("manifest.json"))
        if len(members) != len(files) + 1 or set(z.namelist()) != set(files) | {"manifest.json"}:
            raise ValueError("Недопустимый состав архива")
        # CPython's private temp directory ACL blocks the capability-free
        # AppContainer. Inherit exactly the runtime's existing read/execute ACL.
        staging = home / (".install-" + uuid4().hex)
        staging.mkdir(mode=0o755)
        try:
            for key in [*files, "manifest.json"]:
                out = staging / key
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(key))
            verify(name, staging)
            if target.exists():
                verify(name, target)
            else:
                staging.rename(target)
        finally:
            if staging.exists():
                ordinary(staging)
                shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=COMPONENTS)
    parser.add_argument("archive", type=Path, nargs="?")
    args = parser.parse_args()
    if (
        sys.platform != "win32"
        or Path(sys.executable).resolve() != HOME.parent / "python.exe"
        or sys.version_info[:2] != (3, 12)
    ):
        parser.error("Запустите через встроенный Python Windows x64")
    try:
        if args.archive:
            install(args.component, args.archive)
        verify(args.component, HOME / args.component)
    except (OSError, ValueError, KeyError, BadZipFile, RuntimeError) as error:
        parser.error(str(error))
    print(COMPONENTS[args.component][2], "OK")


if __name__ == "__main__":
    main()
