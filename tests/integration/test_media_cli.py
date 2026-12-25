import json
import os
import subprocess
import sys
import threading
import time
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from tab_refiner.gp import ROOT
from tab_refiner.media import Cancelled, binaries, prepare_media, run_process, source_frame
from tab_refiner.video_frames import iter_indexed_frames


def test_vfr_media_preserves_channels_and_source_frame_pts(tmp_path):
    ffmpeg, _ = binaries()
    source = tmp_path / "фрагмент с пробелами.mkv"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            "1.2",
            "-vf",
            "select='not(eq(mod(n,3),1))'",
            "-fps_mode",
            "vfr",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            str(source),
        ],
        check=True,
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    stages = []
    metadata = prepare_media(source, tmp_path, threading.Event(), lambda stage, message: stages.append(stage))
    times = metadata["frames_us"]
    assert len(times) >= 8
    assert len({b - a for a, b in pairwise(times)}) > 1
    assert metadata["channels"] == 1
    assert max(p[0] for p in metadata["peaks"]) > 0.01
    for target in (times[0], times[len(times) // 2], times[-1]):
        data, pts = source_frame(str(source), target, metadata["source_start_us"])
        assert abs(pts - target) <= 1
        assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (120, 160)
    assert stages == ["metadata", "waveform", "frames", "proxy", "done"]

    selected = times[::2]
    frames = list(
        iter_indexed_frames(
            source,
            metadata["source_start_us"],
            times[0],
            times[-1],
            selected,
            threading.Event(),
            max_width=80,
            pixel_format="gray",
        )
    )
    assert [timestamp for timestamp, _ in frames] == selected
    assert all(frame.shape == (60, 80) for _, frame in frames)


def test_cancel_terminates_native_process_promptly():
    cancelled = threading.Event()
    cancelled.set()
    started = time.monotonic()
    with pytest.raises(Cancelled):
        run_process([sys.executable, "-c", "import time;time.sleep(30)"], cancelled)
    assert time.monotonic() - started < 2


def test_cli_can_resume_and_export_without_browser(tmp_path):
    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "tab_refiner.cli", *map(str, args)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf8",
            check=True,
            env={**os.environ, "PYTHONUTF8": "1"},
        )

    created = run("create", "--tab", ROOT / "tests/fixtures/stage0/reference.gp", "--output", tmp_path)
    project = Path(created.stdout.strip())
    state = json.loads(run("inspect", project).stdout)
    event_id = state["events"][0]["id"]
    run("edit", project, "--event", event_id, "--patch", '{"fret":3}')
    assert json.loads(run("inspect", project).stdout)["events"][0]["fret"] == 3
    output = tmp_path / "result.gp"
    run("export", project, "--format", "gp", "--output", output)
    assert output.read_bytes().startswith(b"PK")
    run("undo", project)
    assert json.loads(run("inspect", project).stdout)["events"][0]["fret"] == 0
