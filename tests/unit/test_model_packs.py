import hashlib
import json
import sys
import zipfile
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from tab_refiner import model_pack as pack
from tab_refiner import model_runtime as runtime
from tab_refiner import model_transport as transport
from tab_refiner.errors import Cancelled
from tab_refiner.model_worker import FRAME


def archive(tmp_path, monkeypatch):
    files = {"weights": b"data", "lib/one.py": b"optional", "license": b"terms"}
    manifest = json.dumps(
        {"files": {k: [len(v), hashlib.sha256(v).hexdigest()] for k, v in files.items()}}
    ).encode()
    monkeypatch.setitem(pack.PINS, "audio", hashlib.sha256(manifest).hexdigest())
    p = tmp_path / "pack.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("manifest.json", manifest)
        for k, v in files.items():
            z.writestr(k, v)
    return p


def test_offline_install_components_are_independent_and_idempotent(tmp_path, monkeypatch):
    p = archive(tmp_path, monkeypatch)
    root = tmp_path / "packs"
    pack.install("audio", p, root)
    pack.install("audio", p, root)
    assert pack.verify("audio", root / "audio").read_bytes() == b"data"
    assert not (root / "hand").exists()
    with pytest.raises(ValueError):
        pack.install("hand", p, root)
    with zipfile.ZipFile(p, "a") as z:
        z.writestr("../outside", b"x")
    with pytest.raises(ValueError):
        pack.install("audio", p, root)
    assert not (tmp_path / "outside").exists()
    assert pack.verify("audio", root / "audio").is_file()


@pytest.mark.parametrize("bad", ["weights", "lib/one.py", "license", "manifest.json", "unlisted.py"])
def test_untrusted_installation_fails_before_cache_or_launch(tmp_path, monkeypatch, bad):
    root = tmp_path / "runtime/python/optional"
    root.parent.mkdir(parents=True)
    pack.install("audio", archive(tmp_path, monkeypatch), root)
    (root / "audio" / bad).write_bytes(b"oops")
    monkeypatch.setattr(pack, "HOME", root)
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "executable", str(root.parent / "python.exe"))
    monkeypatch.setenv("TAB_REFINER_DECODER_APPCONTAINER", "1")
    monkeypatch.setattr(runtime, "model_manifest", lambda: pytest.fail("No external interpreter config"))
    assert not runtime.model_availability()["audio"]
    report = runtime.asset_audio_model(None, None, None, None, None, None, Event(), None)
    assert report["status"] == "unavailable" and report["reason"]


def test_reject_replaced_inventory(tmp_path, monkeypatch):
    p = archive(tmp_path, monkeypatch)
    monkeypatch.setitem(pack.PINS, "audio", "0" * 64)
    with pytest.raises(ValueError):
        pack.install("audio", p, tmp_path / "packs")
    assert not (tmp_path / "packs/audio").exists()


def test_production_models_do_not_depend_on_benchmark_tree():
    src = Path(runtime.__file__).parent
    for f in src.glob("*.py"):
        assert "from benchmarks." not in f.read_text(encoding="utf8")
    assert (
        json.loads((src / "protocol-issue8.json").read_text(encoding="utf8"))["model_sha256"]
        == runtime.HAND_MODEL_SHA
    )


def test_hand_crops_keep_pts_and_exclude_project_paths(monkeypatch):
    frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    item = {
        "width": 5,
        "height": 4,
        "source_start_us": 10,
        "frames": [
            {"source_pts_us": 300, "valid": False, "matrix": None},
            {"source_pts_us": 400, "valid": True, "matrix": 1, "roi": (1, 1, 3, 4)},
        ],
    }

    def decode(*args):
        assert args[4] == {400}
        yield 400, frame

    def invoke(rt, name, chunks, cancel):
        assert name == "hand"
        head, body = chunks(cancel)
        assert FRAME.unpack(head) == (400, 5, 4, 1, 1, 3, 4)
        assert body == frame[1:4, 1:3].tobytes()
        return b"[[400,[]]]"

    monkeypatch.setattr(transport, "invoke", invoke)
    monkeypatch.setattr(transport, "iter_indexed_frames", decode)
    result = transport.hand_inference(None, "private.mp4", item, Event(), lambda *_: None)
    assert [f["decoded"] for f in result["frames"]] == [False, True]


def test_isolated_worker_gets_only_bounded_input(monkeypatch, tmp_path):
    def capture(args, **kwargs):
        assert "-I" in args and "-S" in args and "-B" in args
        assert kwargs["windows_commit_limit"] and kwargs["timeout"] == 120
        assert kwargs["input_file"].read() == b"pcm"
        assert all("benchmarks" not in x for x in args)
        return SimpleNamespace(returncode=0, stdout=b"ok")

    monkeypatch.setattr(transport, "capture_process", capture)
    rt = (Path(sys.executable).resolve(), tmp_path / "optional/audio/weights")
    assert transport.invoke(rt, "audio", lambda _: [b"pcm"], Event()) == b"ok"


def test_cancelled_analysis_cannot_publish_model_results(monkeypatch):
    cancel = Event()
    cancel.set()
    monkeypatch.setattr(runtime, "resolve_model", lambda _: (Path(sys.executable), Path("weights")))
    features = {"channel": {"selected": 0}, "preprocess": {"dc": 0.0, "gain": 1.0}}
    with pytest.raises(Cancelled):
        runtime.audio_model(np.zeros(44100), features, cancel, lambda *_: None)
