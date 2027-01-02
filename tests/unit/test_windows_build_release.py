import argparse
import struct
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build_windows


def test_windows_entrypoints_embed_multisize_ritsu_icon(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(build_windows, "run", calls.append)
    windows = build_windows.ROOT / "packaging/windows"
    icon = windows / "ritsu.ico"
    for program, define in (("Launcher", None), ("Setup", None), ("Setup", "UNINSTALL")):
        build_windows.compile_cs(windows / (program + ".cs"), tmp_path / "test.exe", define)
        assert "/win32icon:" + str(icon) in calls[-1]

    data = icon.read_bytes()
    assert struct.unpack_from("<HHH", data) == (0, 1, 7)
    for index, size in enumerate((16, 24, 32, 48, 64, 128, 256)):
        entry = 6 + index * 16
        length, offset = struct.unpack_from("<II", data, entry + 8)
        assert offset + length <= len(data)
        assert struct.unpack_from(">II", data, offset + 16) == (size, size)


def test_signing_is_explicit_and_verifies_timestamped_authenticode(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(build_windows, "run", lambda args, **kwargs: calls.append(args))
    tool = tmp_path / "signtool.exe"
    tool.touch()
    args = SimpleNamespace(sign_tool=None, sign_thumbprint=None, timestamp_url=None, media_only=False)
    parser = argparse.ArgumentParser()
    assert build_windows.signing_options(args, parser) is None

    args.sign_tool = tool
    with pytest.raises(SystemExit):
        build_windows.signing_options(args, parser)

    args.sign_thumbprint = "5" * 40
    args.timestamp_url = "https://timestamp.example.org"
    signer = build_windows.signing_options(args, parser)
    target = tmp_path / "My Setup.exe"
    signer.sign(target)
    assert calls == [
        [
            tool,
            "sign",
            "/sha1",
            args.sign_thumbprint,
            "/fd",
            "SHA256",
            "/tr",
            args.timestamp_url,
            "/td",
            "SHA256",
            target,
        ],
        [tool, "verify", "/pa", "/all", "/tw", target],
    ]


def test_installer_payload_manifest_still_matches_after_signature_stage(tmp_path):
    payload = tmp_path / "Setup.exe"
    manifest = tmp_path / "release.json"
    manifest.write_bytes(b'{"files": {}}')
    payload.write_bytes(b"test prefix")
    with zipfile.ZipFile(payload, "a") as archive:
        archive.write(manifest, "release.json")
    build_windows.verify_zip_manifest(payload, manifest)

    manifest.write_bytes(b'{"files": {"a.txt": {}}}')
    with pytest.raises(ValueError, match="манифест"):
        build_windows.verify_zip_manifest(payload, manifest)


def test_native_inventory_assigns_vendored_dll_and_omits_unused_backend(tmp_path):
    source_site = tmp_path / "environment"
    bundle = tmp_path / "bundle"
    site = bundle / "runtime/python/Lib/site-packages"
    media = bundle / "runtime/media/ffprobe.exe"
    for path in (
        site / "cv2/opencv_videoio_ffmpeg510_64.dll",
        site / "cv2/cv2.pyd",
        site / "av.libs/avcodec.dll",
        media,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def distribution(name):
        return SimpleNamespace(files=[Path(name)], locate_file=lambda entry: source_site / entry)

    selected = {
        "av": distribution("av.libs/avcodec.dll"),
        "opencv-python-headless": distribution("cv2/cv2.pyd"),
    }
    build_windows.remove_unused_videoio_backend(bundle)
    assert not (site / "cv2/opencv_videoio_ffmpeg510_64.dll").exists()
    assert build_windows.native_components(bundle, selected, source_site) == {
        "runtime:media": ["runtime/media/ffprobe.exe"],
        "wheel:av": ["runtime/python/Lib/site-packages/av.libs/avcodec.dll"],
        "wheel:opencv-python-headless": ["runtime/python/Lib/site-packages/cv2/cv2.pyd"],
    }
    with pytest.raises(ValueError, match="wheel"):
        build_windows.native_components(bundle, {}, source_site)
