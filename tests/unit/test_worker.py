import os
import threading
import time

import pytest

from tab_refiner.media import Cancelled
from tab_refiner.worker import execute


def work(value, cancel, progress):
    progress("work", "Working", 1, 1)
    return {"pid": os.getpid(), "value": value, "threads": os.environ.get("OPENBLAS_NUM_THREADS")}


def stuck(cancel, progress):
    time.sleep(20)


def crash(cancel, progress):
    os._exit(7)


def test_worker_is_a_separate_process_with_progress_and_bounded_threads():
    seen = []
    result = execute(work, (42,), threading.Event(), lambda *args: seen.append(args))
    assert result["pid"] != os.getpid() and result["value"] == 42 and result["threads"] == "1"
    assert seen == [("work", "Working", 1, 1)]


def test_blocked_work_cancels_within_two_seconds():
    cancel = threading.Event()
    timer = threading.Timer(0.15, cancel.set)
    timer.start()
    started = time.monotonic()
    with pytest.raises(Cancelled):
        execute(stuck, (), cancel, lambda *args: None)
    assert time.monotonic() - started < 2
    timer.join()


def test_native_crash_is_reported_without_hanging():
    with pytest.raises(ValueError, match="прерван"):
        execute(crash, (), threading.Event(), lambda *args: None)


def test_large_job_cancels_during_slow_imports_without_blocking_startup():
    from slow_worker_fixture import work as slow_work

    cancel = threading.Event()
    timer = threading.Timer(0.15, cancel.set)
    timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(Cancelled):
            execute(slow_work, (b"x" * 1024 * 1024,), cancel, lambda *args: None)
        assert time.monotonic() - started < 2
    finally:
        timer.join()
