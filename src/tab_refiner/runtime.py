"""Local runtime identity, bounded native threads, diagnostics and rotating logs."""

import hashlib
import importlib.metadata
import logging
import logging.handlers
import os
import platform
import shutil
import sys

VERSION = "0.6.0-preview.1"


def configure_threads():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")


def configure_logging(data):
    folder = data.parent / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        folder / "application.log", maxBytes=2 * 1024**2, backupCount=3, encoding="utf8"
    )
    handlers = [handler]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=handlers,
        force=True,
    )


def data_key(path):
    return hashlib.sha256(str(path.resolve()).casefold().encode()).hexdigest()[:24]


def diagnostics(store):
    versions = {}
    for name in ("fastapi", "uvicorn", "numpy", "scipy", "opencv-python-headless", "av", "pillow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    projects = store.list()
    return {
        "application": "Guitar Tab Refiner",
        "version": VERSION,
        "python": platform.python_version(),
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "dependencies": versions,
        "free_disk_bytes": shutil.disk_usage(store.root).free,
        "project_count": len(projects),
        "unavailable_projects": len(store.issues()),
        "active_jobs": sum(
            j["status"] in ("queued", "running") for p in projects for j in store.jobs(p["id"])
        ),
        "telemetry": False,
        "native_threads": 1,
        "worker_processes": int(os.environ.get("TAB_REFINER_WORKERS", "1")),
        "scope": "No media, titles, file paths, session tokens or musical content included",
    }
