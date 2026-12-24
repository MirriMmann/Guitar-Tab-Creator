"""Spawned CPU work with progress forwarding and bounded cancellation."""

import multiprocessing
import os
import pickle
import queue
import signal
import subprocess
import threading
import time

from .errors import Cancelled


def child_main(payload, cancel, messages):
    if os.name != "nt":
        os.setsid()
    trace = None
    if os.environ.get("TAB_REFINER_WORKER_TRACE"):
        import faulthandler
        from pathlib import Path

        folder = Path(os.environ["TAB_REFINER_WORKER_TRACE"])
        folder.mkdir(parents=True, exist_ok=True)
        trace = (folder / f"worker-{os.getpid()}.log").open("w", encoding="utf8")
        trace.write(f"child started {time.time()}\n")
        trace.flush()
        faulthandler.dump_traceback_later(10, repeat=True, file=trace)
    try:
        # Only the trusted parent constructs this payload. Delay dependency imports
        # until spawn has drained its startup pipe, so cancellation can run.
        function, args = pickle.loads(payload)
        import cv2

        cv2.setNumThreads(1)
        local_cancel, done = threading.Event(), threading.Event()

        def forward_cancel():
            while not done.is_set():
                if cancel.wait(0.05):
                    local_cancel.set()
                    return

        watcher = threading.Thread(target=forward_cancel, daemon=True)
        watcher.start()

        def progress(*items):
            messages.put(("progress", items))

        try:
            result = function(*args, local_cancel, progress)
            messages.put(("result", result))
        finally:
            done.set()
            watcher.join(0.15)
    except Exception as error:  # noqa: BLE001 -- send a bounded error, no private traceback over IPC
        messages.put(("cancelled" if isinstance(error, Cancelled) else "error", str(error)))
    finally:
        if trace is not None:
            faulthandler.cancel_dump_traceback_later()
            trace.close()


def stop_process(process):
    if not process.is_alive():
        return
    if os.name == "nt":
        try:
            subprocess.run(
                [
                    os.path.join(os.environ.get("SystemRoot", "C:/Windows"), "System32/taskkill.exe"),
                    "/PID",
                    str(process.pid),
                    "/T",
                    "/F",
                ],
                capture_output=True,
                timeout=0.5,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired):
            process.terminate()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.terminate()
    process.join(0.2)
    if process.is_alive():
        process.kill()
        process.join(0.2)


def reap_process(process):
    process.join()
    process.close()


def execute(function, args, cancel, progress):
    from .runtime import configure_threads

    configure_threads()
    if cancel.is_set():
        raise Cancelled("Задача отменена")
    context = multiprocessing.get_context("spawn")
    child_cancel, messages = context.Event(), context.Queue()
    process = context.Process(
        target=child_main, args=(pickle.dumps((function, args)), child_cancel, messages), daemon=False
    )
    started = time.monotonic()
    process.start()
    requested = None
    received_result = False
    # Windows tree termination can consume 0.5s plus two joins. Reserve
    # more of the two-second cancellation budget for that cleanup.
    cooperative_grace = 0.5 if os.name == "nt" else 0.8
    try:
        if cancel.is_set():
            process.terminate()
            raise Cancelled("Задача отменена до начала расчёта")
        while True:
            if cancel.is_set():
                child_cancel.set()
                requested = requested or time.monotonic()
                if time.monotonic() - requested >= cooperative_grace:
                    raise Cancelled("Задача отменена; завершённые стадии сохранены")
            try:
                kind, value = messages.get(timeout=0.05)
            except queue.Empty:
                if not process.is_alive():
                    raise ValueError(
                        "Процесс анализа прерван. Сохранённые правки и завершённый кэш доступны; повторите запуск"
                    )
                continue
            if kind == "progress":
                if os.environ.get("TAB_REFINER_WORKER_TRACE"):
                    import logging

                    logging.getLogger(__name__).info(
                        "Worker %s progress at %.3fs: %s", process.pid, time.monotonic() - started, value[:1]
                    )
                progress(*value)
            elif kind == "cancelled" or cancel.is_set():
                raise Cancelled(value if isinstance(value, str) else "Задача отменена")
            elif kind == "error":
                raise ValueError(value)
            elif kind == "result":
                received_result = True
                return value
    finally:
        try:
            # The child can send the result before its queue and runtime have exited.
            process.join(1.0 if received_result else 0.1)
            stop_process(process)
            if process.is_alive():
                threading.Thread(target=reap_process, args=(process,), daemon=True).start()
            else:
                process.close()
        finally:
            messages.close()
            messages.cancel_join_thread()
