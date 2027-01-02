"""Build a self-contained Windows preview from verified runtimes and locked wheels."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sysconfig
import tarfile
import tomllib
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/stage6"
OUT = ROOT / "artifacts/stage6"
CSC = Path(os.environ.get("SystemRoot", "C:/Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"


RUNTIME_PROBE = """
import ctypes
import json
from pathlib import Path

import av
import cv2
import fastapi
import numpy
import scipy
import tkinter
import uvicorn

encoded, _ = cv2.imencode(".png", numpy.zeros((8, 8, 3), dtype=numpy.uint8))
if not encoded:
    raise ValueError("Не удалось проверить кодирование PNG в поставке")
details = {"version": av.ffmpeg_version_info, "library_versions": av.library_versions}
codecs = list(Path(av.__file__).parents[1].joinpath("av.libs").glob("avcodec-*.dll"))
if len(codecs) == 1:
    codec = ctypes.CDLL(str(codecs[0]))
    for key, name in {"license": "avcodec_license", "configuration": "avcodec_configuration"}.items():
        function = getattr(codec, name)
        function.restype = ctypes.c_char_p
        details[key] = function().decode()
print(json.dumps(details))
"""


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args, **kw):
    kw.setdefault("timeout", 120)
    result = subprocess.run(
        list(map(str, args)),
        capture_output=True,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW,
        **kw,
    )
    if result.returncode:
        raise ValueError(
            result.stdout.decode(errors="replace")[-3000:] + result.stderr.decode(errors="replace")[-3000:]
        )
    return result.stdout.decode(errors="replace").strip()


@dataclass(frozen=True)
class InstallerSigner:
    tool: Path
    thumbprint: str
    timestamp_url: str

    def sign(self, path):
        run(
            [
                self.tool,
                "sign",
                "/sha1",
                self.thumbprint,
                "/fd",
                "SHA256",
                "/tr",
                self.timestamp_url,
                "/td",
                "SHA256",
                path,
            ],
            timeout=300,
        )
        run([self.tool, "verify", "/pa", "/all", "/tw", path], timeout=300)


def signing_options(args, parser):
    options = args.sign_tool, args.sign_thumbprint, args.timestamp_url
    if not any(option is not None for option in options):
        return None
    if not all(options) or args.media_only:
        parser.error("Укажите --sign-tool, --sign-thumbprint и --timestamp-url для полной сборки")
    if not args.sign_tool.is_absolute() or not args.sign_tool.is_file():
        parser.error("--sign-tool должен указывать абсолютный путь к SignTool из Windows SDK")
    if re.fullmatch(r"[0-9a-fA-F]{40}", args.sign_thumbprint) is None:
        parser.error("--sign-thumbprint должен содержать 40 шестнадцатеричных символов")
    try:
        timestamp = urlsplit(args.timestamp_url)
    except ValueError:
        parser.error("Некорректный --timestamp-url")
    if timestamp.scheme not in {"http", "https"} or not timestamp.hostname or timestamp.username is not None:
        parser.error("--timestamp-url должен указывать HTTP(S) URL службы RFC 3161")
    return InstallerSigner(args.sign_tool, args.sign_thumbprint, args.timestamp_url)


def verify_zip_manifest(installer, manifest):
    with zipfile.ZipFile(installer) as archive:
        if archive.read("release.json") != manifest.read_bytes():
            raise ValueError("Подпись изменила манифест внутри установщика")


def fetch(item, enabled):
    path = CACHE / item["filename"]
    if not path.exists():
        if not enabled:
            raise ValueError(f"Нет {path.name}. Сначала выполните npm run package:windows -- --fetch")
        temporary = path.with_suffix(".tmp")
        with urllib.request.urlopen(item["url"], timeout=60) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        if sha(temporary) != item["sha256"]:
            raise ValueError("Неверная контрольная сумма runtime")
        temporary.replace(path)
    if sha(path) != item["sha256"]:
        raise ValueError("Повреждён кэш runtime: " + path.name)
    return path


def install_media(archive_path, target, version):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            member = f"ffmpeg-{version}-essentials_build/bin/{name}"
            temporary = target / (name + ".tmp")
            try:
                with archive.open(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                temporary.replace(target / name)
            finally:
                temporary.unlink(missing_ok=True)


def copy_tree(source, target):
    shutil.copytree(
        source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"), dirs_exist_ok=True
    )


def distributions():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]
    locked = {
        canonicalize_name(p["name"]): p["version"]
        for p in tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf8"))["package"]
    }
    pending = list(project["dependencies"])
    selected = {}
    while pending:
        requirement = Requirement(pending.pop())
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(requirement.name)
        if name in selected:
            continue
        distribution = metadata.distribution(name)
        if distribution.version != locked[name] or distribution.version not in requirement.specifier:
            raise ValueError("Среда не соответствует uv.lock: " + name)
        selected[name] = distribution
        pending.extend(distribution.requires or [])
    return selected


def remove_unused_videoio_backend(bundle):
    # Decoding is handled by PyAV and the pinned media utilities. OpenCV is used for image processing.
    cv2 = bundle / "runtime/python/Lib/site-packages/cv2"
    if not cv2.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("Неверный путь видеомодуля OpenCV")
    for dll in cv2.glob("opencv_videoio_ffmpeg*_64.dll"):
        dll.unlink()


def native_components(bundle, selected, source_site):
    site = bundle / "runtime/python/Lib/site-packages"
    wheel_files = {}
    for name, distribution in selected.items():
        for entry in distribution.files or []:
            path = distribution.locate_file(entry).resolve()
            if path.is_relative_to(source_site):
                wheel_files[path.relative_to(source_site).as_posix()] = name
    groups = {}
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".dll", ".exe", ".pyd"}:
            continue
        name = path.relative_to(bundle).as_posix()
        if path.is_relative_to(site):
            wheel = wheel_files.get(path.relative_to(site).as_posix())
            if wheel is None:
                raise ValueError(f"Нативный файл отсутствует в списке файлов установленного wheel: {name}")
            origin = f"wheel:{wheel}"
        elif path.is_relative_to(bundle / "runtime") and len(path.relative_to(bundle).parts) > 2:
            origin = "runtime:" + path.relative_to(bundle).parts[1]
        else:
            origin = "application"
        groups.setdefault(origin, []).append(name)
    return groups


def compile_cs(source, destination, define=None):
    args = [
        CSC,
        "/nologo",
        "/target:winexe",
        "/platform:x64",
        "/codepage:65001",
        "/optimize+",
        "/win32icon:" + str(ROOT / "packaging/windows/ritsu.ico"),
        "/win32manifest:" + str(ROOT / "packaging/windows/app.manifest"),
        "/out:" + str(destination),
        "/r:System.Windows.Forms.dll",
        "/r:System.Drawing.dll",
        "/r:System.Core.dll",
        "/r:Microsoft.CSharp.dll",
        "/r:System.IO.Compression.dll",
        "/r:System.IO.Compression.FileSystem.dll",
        "/r:System.Web.Extensions.dll",
        source,
    ]
    if define:
        args.insert(1, "/define:" + define)
    run(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--media-only", action="store_true", help="Provision the verified development media tools"
    )
    parser.add_argument("--refresh", type=Path, help="Refresh an owned payload after local fixes")
    parser.add_argument("--sign-tool", type=Path, help="Absolute path to SignTool from the Windows SDK")
    parser.add_argument(
        "--sign-thumbprint", help="Code-signing certificate in the current user's personal store"
    )
    parser.add_argument("--timestamp-url", help="RFC 3161 timestamp service")
    args = parser.parse_args()
    signer = signing_options(args, parser)
    if os.name != "nt" or platform.machine().upper() not in ("AMD64", "X86_64"):
        raise ValueError("Пакет Windows x64 собирается на Windows x64")
    CACHE.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((ROOT / "packaging/windows/runtime-lock.json").read_text(encoding="utf8"))
    if args.media_only:
        item = inputs["media"]
        install_media(fetch(item, args.fetch), ROOT / ".tools/media", item["version"])
        return
    if not (ROOT / "apps/web/dist/index.html").is_file():
        raise ValueError("Сначала npm run build")
    OUT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(OUT).free < 1500 * 1024**2:
        raise ValueError("Для сборки нужно хотя бы 1.5 ГБ свободного места")
    archives = {key: fetch(item, args.fetch) for key, item in inputs.items()}
    source_site = Path(sysconfig.get_path("purelib")).resolve()
    if args.refresh:
        bundle = args.refresh.resolve()
        if bundle.parent != OUT.resolve() or not bundle.name.startswith("0.6.0-preview.1-"):
            raise ValueError("Refresh разрешён только для собственного payload в artifacts/stage6")
        previous = json.loads((bundle / "release.json").read_text(encoding="utf8"))
        if previous["runtime_inputs"] != inputs or previous["lockfiles"] != {
            p: sha(ROOT / p) for p in ("uv.lock", "package-lock.json")
        }:
            raise ValueError("Изменились зависимости, нужна полная сборка")
        release_id = previous["release_id"]
        print("Обновление payload", release_id, flush=True)
        selected = distributions()
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        release_id = "0.6.0-preview.1-" + stamp
        bundle = OUT / release_id
        bundle.mkdir()
        print("Сборка", release_id, flush=True)
        with tarfile.open(archives["python"], "r:gz") as archive:
            archive.extractall(bundle / "runtime", filter="data")
        with zipfile.ZipFile(archives["node"]) as archive:
            for name in ("node.exe", "LICENSE"):
                target = bundle / "runtime/node" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read("node-v22.23.5-win-x64/" + name))
        selected = distributions()
        target_site = bundle / "runtime/python/Lib/site-packages"
        for name, distribution in selected.items():
            for file in distribution.files or []:
                source = distribution.locate_file(file).resolve()
                if not source.is_relative_to(source_site) or not source.is_file() or source.suffix == ".pyc":
                    continue
                target = target_site / source.relative_to(source_site)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
    remove_unused_videoio_backend(bundle)
    copy_tree(ROOT / "src/tab_refiner", bundle / "src/tab_refiner")
    copy_tree(ROOT / "packages/gp-adapter/src", bundle / "packages/gp-adapter/src")
    copy_tree(ROOT / "apps/web/dist", bundle / "apps/web/dist")
    copy_tree(ROOT / "node_modules/@coderline/alphatab", bundle / "node_modules/@coderline/alphatab")
    example = bundle / "tests/fixtures/stage0/reference.gp"
    example.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "tests/fixtures/stage0/reference.gp", example)
    media = bundle / "runtime/media"
    install_media(archives["media"], media, inputs["media"]["version"])
    for filename in ("entry.py", "launcher.py"):
        shutil.copyfile(ROOT / "packaging/windows" / filename, bundle / filename)
    compile_cs(ROOT / "packaging/windows/Launcher.cs", bundle / "Guitar Tab Refiner.exe")
    compile_cs(ROOT / "packaging/windows/Setup.cs", bundle / "Uninstall.exe", "UNINSTALL")
    if signer:
        for filename in ("Guitar Tab Refiner.exe", "Uninstall.exe"):
            signer.sign(bundle / filename)
    licenses = bundle / "licenses"
    licenses.mkdir(exist_ok=True)
    for package in ("react", "react-dom", "scheduler", "@coderline/alphatab"):
        source = ROOT / "node_modules" / package / "LICENSE"
        if source.exists():
            shutil.copyfile(source, licenses / (package.replace("/", "-").replace("@", "") + ".txt"))
    copy_tree(ROOT / "packaging/licenses", licenses)
    shutil.copyfile(ROOT / "benchmarks/basic-pitch-NOTICE.txt", licenses / "basic-pitch-NOTICE.txt")
    shutil.copyfile(
        ROOT / "node_modules/@coderline/alphatab/dist/soundfont/LICENSE",
        licenses / "SoundFont-Apache-notice.txt",
    )
    shutil.copyfile(ROOT / "packaging/THIRD_PARTY_NOTICES.md", bundle / "THIRD_PARTY_NOTICES.md")
    shutil.copyfile(ROOT / "docs/user-guide.md", bundle / "README.md")
    for guide in ("user-guide.md", "quick-start.md"):
        shutil.copyfile(ROOT / "docs" / guide, bundle / guide)
    binaries = {name: run([media / name, "-version"]) for name in ("ffmpeg.exe", "ffprobe.exe")}
    (licenses / "media-builds.txt").write_text(
        json.dumps(binaries, ensure_ascii=False, indent=2), encoding="utf8"
    )
    components = {
        name: {
            "version": d.version,
            "license": d.metadata.get("License-Expression")
            or d.metadata.get("License", "See bundled dist-info/licenses"),
            "source": "https://pypi.org/project/" + name + "/" + d.version + "/",
        }
        for name, d in selected.items()
    }
    (licenses / "python-components.json").write_text(
        json.dumps(components, ensure_ascii=False, indent=2), encoding="utf8"
    )
    # Dependency test suites, pip tooling and cached wheel archives are not runtime.
    python_root = (bundle / "runtime/python").resolve()
    removable = [
        p
        for p in python_root.rglob("*")
        if p.is_dir()
        and (p.name in {"tests", "test", "__pycache__"} or p.name == "pip" or p.name.startswith("pip-"))
    ]
    for path in sorted(removable, key=lambda p: len(p.parts), reverse=True):
        if path.exists():
            if not path.resolve().is_relative_to(python_root) or path.resolve() == python_root:
                raise ValueError("Неверная папка очистки runtime")
            shutil.rmtree(path)
    for path in python_root.rglob("*.whl"):
        if not path.resolve().is_relative_to(python_root):
            raise ValueError("Неверный путь wheel")
        path.unlink()
    # Fresh Python must resolve only its bundled packages before we publish a manifest.
    runtime_probe = run(
        [
            bundle / "runtime/python/python.exe",
            "-I",
            "-B",
            "-c",
            RUNTIME_PROBE,
        ]
    )
    native_manifest = {
        "groups": native_components(bundle, selected, source_site),
        "pyav_ffmpeg": json.loads(runtime_probe),
    }
    (licenses / "native-components.json").write_text(
        json.dumps(native_manifest, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print("Проверка файлов и запись манифеста", flush=True)
    files = {
        p.relative_to(bundle).as_posix(): {"sha256": sha(p), "size": p.stat().st_size}
        for p in sorted(bundle.rglob("*"))
        if p.is_file() and p.suffix != ".pyc" and p.name != "release.json"
    }
    git = run(["git", "rev-parse", "HEAD"], cwd=ROOT)
    manifest = {
        "format": "guitar-tab-refiner-windows",
        "version": "0.6.0-preview.1",
        "release_id": release_id,
        "source_commit": git,
        "source_dirty": bool(run(["git", "status", "--porcelain"], cwd=ROOT)),
        "runtime_inputs": inputs,
        "lockfiles": {p: sha(ROOT / p) for p in ("uv.lock", "package-lock.json")},
        "distribution_status": "local-preview; independent GP7/mobile acceptance and complete redistribution source audit pending",
        "files": files,
    }
    manifest_file = bundle / "release.json"
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    generated = OUT / "Setup.generated.cs"
    generated.write_text(
        (ROOT / "packaging/windows/Setup.cs")
        .read_text(encoding="utf8")
        .replace("__MANIFEST_SHA256__", sha(manifest_file)),
        encoding="utf8",
    )
    setup = OUT / (release_id + "-Setup.exe")
    compile_cs(generated, setup)
    print("Сжатие установщика", flush=True)
    with zipfile.ZipFile(setup, "a", zipfile.ZIP_DEFLATED, compresslevel=5, allowZip64=True) as archive:
        for name in [*files, "release.json"]:
            archive.write(bundle / name, name)
    if signer:
        signer.sign(setup)
        verify_zip_manifest(setup, manifest_file)
    result = {
        "authenticode": "verified-with-timestamp" if signer else "unsigned",
        "release_id": release_id,
        "directory": str(bundle.relative_to(ROOT)),
        "installer": str(setup.relative_to(ROOT)),
        "installer_sha256": sha(setup),
        "installer_bytes": setup.stat().st_size,
        "unpacked_bytes": sum(v["size"] for v in files.values()),
        "files": len(files),
        "manifest_sha256": sha(manifest_file),
    }
    (OUT / "latest.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    (OUT / (setup.name + ".sha256")).write_text(
        result["installer_sha256"] + "  " + setup.name + "\n", encoding="ascii"
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
