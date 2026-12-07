"""Isolated Node adapter process; bounded local-file import."""

import base64
import io
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(os.environ.get("TAB_REFINER_APP_ROOT", Path(__file__).resolve().parents[2])).resolve()
NODE = os.environ.get("TAB_REFINER_NODE") or shutil.which("node") or "node"
WORKER = ROOT / "packages/gp-adapter/src/worker.mjs"


class GpError(ValueError):
    pass


def validate_gp(data: bytes):
    if not data or len(data) > 32 * 1024 * 1024:
        raise GpError("Размер GP должен быть от 1 байта до 32 МБ")
    if data[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                entries = archive.infolist()
                if len(entries) > 2048 or sum(e.file_size for e in entries) > 64 * 1024 * 1024:
                    raise GpError("Архив GP превышает допустимый распакованный размер или число файлов")
                names = [e.filename for e in entries]
                if len(names) != len(set(names)):
                    raise GpError("Архив содержит повторяющиеся имена")
                for name in names:
                    path = PurePosixPath(name.replace("\\", "/"))
                    if path.is_absolute() or ".." in path.parts or len(path.parts) > 12 or ":" in name:
                        raise GpError("Небезопасный путь внутри GP-архива")
        except zipfile.BadZipFile as error:
            raise GpError("Повреждённый GP-архив") from error


def call_worker(action: str, **payload) -> dict:
    try:
        completed = subprocess.run(
            [NODE, str(WORKER)],
            input=json.dumps({"action": action, **payload}).encode(),
            capture_output=True,
            timeout=30,
            cwd=ROOT,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        response = json.loads(completed.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        raise GpError("GP-адаптер не ответил. Проверьте Node.js и целостность файла") from error
    if not response.get("ok"):
        raise GpError(response.get("error", "Ошибка GP-адаптера"))
    return response["result"]


def import_gp(data: bytes) -> dict:
    validate_gp(data)
    return call_worker("import", data=base64.b64encode(data).decode())
