"""Small service control window; the editing UI stays in the local browser."""

import argparse
import ctypes
import hashlib
import json
import os
import secrets
import socket
import subprocess
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(
    os.environ.get("TAB_REFINER_DATA", Path(os.environ["LOCALAPPDATA"]) / "GuitarTabRefiner/data/projects")
).resolve()


def health(url):
    try:
        # No system proxy, external host or telemetry even with proxy env vars.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/health", timeout=0.5) as response:
            return json.load(response)
    except (OSError, ValueError):
        return {}


def start():
    DATA.mkdir(parents=True, exist_ok=True)
    data_identity = hashlib.sha256(str(DATA).casefold().encode()).hexdigest()[:24]
    descriptor = DATA.parent / "instance-session.json"
    if descriptor.exists():
        try:
            saved = json.loads(descriptor.read_text(encoding="utf8"))
            if saved["url"].startswith("http://127.0.0.1:") and health(saved["url"]).get("data_key") == data_identity:
                return None, saved["url"], saved.get("token")
        except (ValueError, KeyError, OSError):
            pass
    for port in range(8765, 8786):
        url = f"http://127.0.0.1:{port}"
        if health(url).get("data_key") == data_identity:
            return None, url, None
    with socket.socket() as candidate:
        try:
            candidate.bind(("127.0.0.1", 8765))
            port = 8765
        except OSError:
            candidate.bind(("127.0.0.1", 0))
            port = candidate.getsockname()[1]
    token = secrets.token_urlsafe(32)
    env = {
        **os.environ,
        "TAB_REFINER_DATA": str(DATA),
        "TAB_REFINER_PORT": str(port),
        "TAB_REFINER_SESSION": token,
        "PYTHONUTF8": "1",
    }
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "TAB_REFINER_APP_ROOT"):
        env.pop(key, None)
    process = subprocess.Popen(
        [str(ROOT / "runtime/python/pythonw.exe"), "-I", "-B", str(ROOT / "entry.py")],
        cwd=ROOT,
        env=env,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(200):
        if health(url).get("data_key") == data_identity:
            temporary = descriptor.with_suffix(".tmp")
            temporary.write_text(json.dumps({"url": url, "token": token, "data_key": data_identity}), encoding="utf8")
            temporary.replace(descriptor)
            return process, url, token
        if process.poll() is not None:
            break
        time.sleep(0.1)
    process.terminate()
    raise RuntimeError("Приложение не запустилось. Журнал: " + str(DATA.parent / "logs/application.log"))


def stop(process, url, token):
    if not token or process is not None and process.poll() is not None:
        return
    request = urllib.request.Request(
        url + "/api/v1/shutdown", method="POST", headers={"Authorization": "Bearer " + token, "Origin": url}
    )
    try:
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=2).close()
        if process is not None:
            process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        if process is not None:
            subprocess.run(
                [
                    os.path.join(os.environ["SystemRoot"], "System32/taskkill.exe"),
                    "/PID",
                    str(process.pid),
                    "/T",
                    "/F",
                ],
                timeout=3,
                capture_output=True,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="Package acceptance automation only")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    mutex = None
    try:
        DATA.mkdir(parents=True, exist_ok=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.restype = ctypes.c_void_p
        kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        data_identity = hashlib.sha256(str(DATA).casefold().encode()).hexdigest()[:24]
        mutex = kernel.CreateMutexW(None, False, "Local\\GuitarTabRefiner-" + data_identity)
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        if kernel.WaitForSingleObject(mutex, 0) not in (0, 128):
            for _ in range(100):
                descriptor = DATA.parent / "instance-session.json"
                if descriptor.exists():
                    saved = json.loads(descriptor.read_text(encoding="utf8"))
                    if (
                        saved["url"].startswith("http://127.0.0.1:")
                        and health(saved["url"]).get("data_key") == data_identity
                    ):
                        if not args.no_browser:
                            webbrowser.open(saved["url"])
                        return
                time.sleep(0.1)
            raise RuntimeError("Первый экземпляр ещё запускается. Повторите через несколько секунд")
        process, url, token = start()
        if not args.no_browser:
            webbrowser.open(url)
        if args.headless:
            (DATA.parent / "smoke-session.json").write_text(
                json.dumps({"url": url, "pid": process.pid if process else None}), encoding="utf8"
            )
            if process:
                try:
                    process.wait()
                finally:
                    stop(process, url, token)
            return
        if process is None and not token:
            return
        import tkinter as tk
        from tkinter import messagebox

        window = tk.Tk()
        window.title("Guitar Tab Refiner")
        window.geometry("540x290")
        window.resizable(False, False)
        tk.Label(window, text="Guitar Tab Refiner", font=("Segoe UI", 19, "bold")).pack(pady=(24, 8))
        tk.Label(
            window,
            text="Рабочее место открыто в браузере.\nЗаписи остаются на этом компьютере.",
            font=("Segoe UI", 11),
        ).pack(pady=5)
        tk.Button(window, text="Открыть рабочее место", width=32, command=lambda: webbrowser.open(url)).pack(
            pady=5
        )
        tk.Button(
            window, text="Папка проектов и журналов", width=32, command=lambda: os.startfile(DATA.parent)
        ).pack(pady=5)

        def close():
            if messagebox.askokcancel(
                "Завершение",
                "Остановить приложение? Незавершённый анализ будет отменён. Сохранённые правки останутся.",
            ):
                stop(process, url, token)
                window.destroy()

        tk.Button(window, text="Завершить приложение", width=32, command=close).pack(pady=5)
        window.protocol("WM_DELETE_WINDOW", close)
        window.mainloop()
    except Exception as error:
        if args.headless:
            (DATA.parent / "launcher-error.txt").write_text(str(error), encoding="utf8")
            raise
        ctypes.windll.user32.MessageBoxW(None, str(error), "Guitar Tab Refiner", 0x10)
    finally:
        if mutex:
            kernel.ReleaseMutex.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel.ReleaseMutex(mutex)
            kernel.CloseHandle(mutex)


if __name__ == "__main__":
    main()
