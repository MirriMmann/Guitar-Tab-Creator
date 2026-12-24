import os
import queue
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from tab_refiner import worker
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


def test_windows_blocked_work_keeps_cleanup_within_cancellation_budget(monkeypatch):
    # Model a heavily loaded Windows runner: taskkill consumes its full
    # timeout plus scheduling delay, and the process needs the kill fallback.
    elapsed = 0.0
    calls = []
    child_cancel = threading.Event()

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    class Process:
        pid = 123
        alive = True
        killed = False

        def start(self):
            advance(0.1)

        def is_alive(self):
            return self.alive

        def join(self, timeout):
            advance(timeout)
            if self.killed:
                self.alive = False

        def terminate(self):
            calls.append("terminate")

        def kill(self):
            calls.append("kill")
            self.killed = True

        def close(self):
            assert not self.alive
            calls.append("close")

    def get(timeout):
        advance(timeout)
        raise queue.Empty

    def taskkill(args, *, timeout, **kwargs):
        assert args[-4:] == ["/PID", "123", "/T", "/F"]
        calls.append("taskkill-tree")
        advance(timeout + 0.15)
        raise subprocess.TimeoutExpired(args, timeout)

    process = Process()
    messages = SimpleNamespace(get=get, close=lambda: None, cancel_join_thread=lambda: None)
    context = SimpleNamespace(Event=lambda: child_cancel, Queue=lambda: messages, Process=lambda **_: process)
    monkeypatch.setattr(worker.multiprocessing, "get_context", lambda _: context)
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(worker, "os", SimpleNamespace(name="nt", environ=os.environ, path=os.path))
    monkeypatch.setattr(
        worker,
        "subprocess",
        SimpleNamespace(run=taskkill, TimeoutExpired=subprocess.TimeoutExpired, CREATE_NO_WINDOW=0),
    )
    with pytest.raises(Cancelled):
        execute(stuck, (), SimpleNamespace(is_set=lambda: elapsed >= 0.15), lambda *_: None)
    assert child_cancel.is_set()
    assert calls == ["taskkill-tree", "terminate", "kill", "close"]
    assert elapsed < 2


def test_worker_result_survives_delayed_process_exit(monkeypatch):
    calls = []
    pending = []

    class Process:
        alive = True

        def start(self):
            pass

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            if timeout is None:
                self.alive = False

        def close(self):
            assert not self.alive
            calls.append("close-process")

    process = Process()
    messages = SimpleNamespace(
        get=lambda timeout: ("result", {"value": 42}),
        close=lambda: calls.append("close-queue"),
        cancel_join_thread=lambda: None,
    )
    context = SimpleNamespace(Event=threading.Event, Queue=lambda: messages, Process=lambda **_: process)
    monkeypatch.setattr(worker.multiprocessing, "get_context", lambda _: context)
    monkeypatch.setattr(worker, "stop_process", lambda process: calls.append("stop-requested"))

    def thread(*, target, args, daemon):
        assert daemon
        return SimpleNamespace(start=lambda: pending.append((target, args)))

    monkeypatch.setattr(worker, "threading", SimpleNamespace(Thread=thread))
    assert execute(work, (42,), threading.Event(), lambda *args: None) == {"value": 42}
    assert calls == ["stop-requested", "close-queue"]
    target, args = pending.pop()
    target(*args)
    assert calls[-1] == "close-process"
