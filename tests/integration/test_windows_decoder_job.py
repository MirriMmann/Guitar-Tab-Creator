import os
import sys
from contextlib import ExitStack

import pytest

from tab_refiner.process_io import capture_process

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
LIMIT = 64 * 1024**2


def test_decoder_job_keeps_seekable_input_and_enforces_commit_limit(tmp_path):
    source = tmp_path / "файл с пробелами.txt"
    source.write_bytes(b"skip retained input")
    script = """
import sys
sys.stdin.buffer.seek(5)
small = bytearray(1024**2)
try:
    bytearray(64 * 1024**2)
except MemoryError:
    sys.stdout.buffer.write(sys.stdin.buffer.read())
    sys.stderr.write("allocation denied")
else:
    sys.exit("expected the job to enforce its memory limit")
"""
    with source.open("rb") as file:
        result = capture_process(
            [sys._base_executable, "-I", "-S", "-c", script],
            input_file=file,
            windows_commit_limit=LIMIT,
            timeout=15,
        )
    assert result.returncode == 0
    assert result.stdout == b"retained input"
    assert result.stderr == b"allocation denied"


def test_failed_job_configuration_prevents_decoder_launch(tmp_path, monkeypatch):
    import ctypes

    from tab_refiner import windows_process

    def fail(*args):
        ctypes.set_last_error(5)
        return 0

    monkeypatch.setattr(windows_process, "_set_job_information", fail)
    monkeypatch.setattr(
        windows_process, "_launch", lambda *args: pytest.fail("decoder started without limits")
    )

    source = tmp_path / "input.txt"
    source.touch()
    with source.open("rb") as file, pytest.raises(ValueError, match="с ограничениями Windows"):
        capture_process(
            [sys._base_executable, "-I", "-S", "-c", "print('ready')"],
            input_file=file,
            windows_commit_limit=LIMIT,
        )


def test_job_scope_exit_terminates_running_decoder(tmp_path):
    import _winapi

    from tab_refiner.windows_process import start_in_job

    source = tmp_path / "input.txt"
    source.touch()
    args = [sys._base_executable, "-I", "-S", "-c", "import time; time.sleep(30)"]
    with ExitStack() as cleanup, source.open("rb") as file:
        with start_in_job(args, input_file=file, cwd=tmp_path, commit_limit=LIMIT) as process:
            current = _winapi.GetCurrentProcess()
            observer = _winapi.DuplicateHandle(
                current, process.handle, current, 0, False, _winapi.DUPLICATE_SAME_ACCESS
            )
            cleanup.callback(_winapi.CloseHandle, observer)
            assert _winapi.WaitForSingleObject(observer, 100) == _winapi.WAIT_TIMEOUT
        assert _winapi.WaitForSingleObject(observer, 1000) == _winapi.WAIT_OBJECT_0
