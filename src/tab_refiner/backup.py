"""Checksummed, bounded project archives; restore always creates a separate project."""

import hashlib
import json
import os
import shutil
import sqlite3
import stat
import zipfile
from contextlib import closing
from pathlib import PurePosixPath
from uuid import UUID, uuid4

from .migrations import migrate
from .project import Conflict, utc_now
from .research_partial_review import validate_review_decision_history
from .research_partial_storage import validate_draft_history

MAX_BYTES = 16 * 1024**3
MAX_FILES = 50000


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def available_space(path, required):
    if shutil.disk_usage(path).free < required + 64 * 1024**2:
        raise ValueError("Недостаточно места. Освободите диск и повторите; проект сохранён")


def export_backup(store, project_id, destination, expected_revision=None):
    with store.lock:
        state = store.get(project_id)
        if expected_revision is not None and state["revision"] != expected_revision:
            raise Conflict("Перед резервным копированием обновите ревизию проекта")
        if any(j["status"] in ("running", "queued") for j in store.jobs(project_id)):
            raise Conflict("Дождитесь завершения задачи перед созданием резервной копии")
        folder = store.directory(project_id)
        files = []
        for path in folder.rglob("*"):
            relative = path.relative_to(folder)
            if any(
                p
                in (
                    "exports",
                    "backups",
                    "analysis-cache",
                    "vision-cache",
                    "auto-hand-cache",
                    "model-evidence-cache",
                    "__pycache__",
                )
                for p in relative.parts
            ):
                continue
            if (
                path.is_file()
                and path.name != "project.sqlite"
                and path.suffix not in (".tmp", ".sqlite-journal", ".sqlite-wal", ".sqlite-shm")
            ):
                if path.is_symlink() or not path.resolve().is_relative_to(folder):
                    raise ValueError("Ссылка за пределы проекта не включается в резервную копию")
                files.append((relative.as_posix(), path))
        available_space(destination.parent, sum(p.stat().st_size for _, p in files))
        temporary = destination.with_suffix(f".{uuid4()}.tmp")
        snapshot = destination.with_suffix(f".{uuid4()}.sqlite")
        try:
            with store.connect(project_id) as source, closing(sqlite3.connect(snapshot)) as target:
                source.backup(target)
            files.append(("project.sqlite", snapshot))
            manifest = {
                "format": "guitar-tab-refiner-project",
                "version": 1,
                "project_id": project_id,
                "revision": state["revision"],
                "files": {name: {"sha256": digest(p), "size": p.stat().st_size} for name, p in files},
            }
            with zipfile.ZipFile(
                temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
            ) as archive:
                for name, path in files:
                    archive.write(path, name)
                archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
            if store.get(project_id)["revision"] != state["revision"]:
                raise Conflict("Проект изменился во время архивации. Повторите резервное копирование")
            temporary.replace(destination)
            return destination
        finally:
            temporary.unlink(missing_ok=True)
            snapshot.unlink(missing_ok=True)


def safe_entries(archive):
    entries = archive.infolist()
    if len(entries) > MAX_FILES or sum(e.file_size for e in entries) > MAX_BYTES:
        raise ValueError("Архив проекта превышает лимиты: 16 ГБ или 50000 файлов")
    names = set()
    for entry in entries:
        path = PurePosixPath(entry.filename)
        name = entry.filename
        if (
            not name
            or len(name) > 1024
            or "\\" in name
            or ":" in name
            or path.is_absolute()
            or ".." in path.parts
            or len(path.parts) > 16
            or any(p.endswith((".", " ")) for p in path.parts)
            or any(len(p) > 240 for p in path.parts)
            or stat.S_ISLNK(entry.external_attr >> 16)
            or entry.flag_bits & 1
            or name.casefold() in names
            or entry.is_dir()
            or any(
                p.split(".")[0].upper()
                in {
                    "CON",
                    "PRN",
                    "AUX",
                    "NUL",
                    *{f"COM{i}" for i in range(10)},
                    *{f"LPT{i}" for i in range(10)},
                }
                for p in path.parts
            )
        ):
            raise ValueError("Небезопасный или повторяющийся путь в архиве проекта")
        names.add(name.casefold())
    return entries


def validate_state(state, project_id):
    if state["id"] != project_id or not isinstance(state["score"]["score_json"], str):
        raise ValueError("Неверная структура проекта")
    for value in state["event_ids"].values():
        UUID(value)
    for asset in state["assets"]:
        UUID(asset["id"])
        filename = asset["source_file"]
        if (
            PurePosixPath(filename).name != filename
            or any(c in filename for c in "\\:")
            or filename in (".", "..")
        ):
            raise ValueError("Небезопасное имя медиаресурса")


def restore_backup(store, source):
    if source.stat().st_size > MAX_BYTES:
        raise ValueError("Архив проекта больше 16 ГБ")
    staging = store.root / f".restore-{uuid4()}"
    staging.mkdir()
    try:
        with zipfile.ZipFile(source) as archive:
            entries = safe_entries(archive)
            info = archive.getinfo("manifest.json")
            if info.file_size > 16 * 1024**2:
                raise ValueError("Слишком большой манифест проекта")
            manifest = json.loads(archive.read(info))
            if manifest.get("format") != "guitar-tab-refiner-project" or manifest.get("version") != 1:
                raise ValueError("Неподдерживаемый формат резервной копии")
            original_id = str(UUID(manifest["project_id"]))
            expected = manifest["files"]
            if set(expected) != {e.filename for e in entries} - {"manifest.json"} or not {
                "original.gp",
                "project.sqlite",
            } <= set(expected):
                raise ValueError("Манифест не соответствует содержимому архива")
            available_space(store.root, sum(e.file_size for e in entries))
            for entry in entries:
                if entry.filename == "manifest.json":
                    continue
                target = staging / entry.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as data, target.open("xb") as output:
                    shutil.copyfileobj(data, output, 1024 * 1024)
                if (
                    target.stat().st_size != expected[entry.filename]["size"]
                    or digest(target) != expected[entry.filename]["sha256"]
                ):
                    raise ValueError("Контрольная сумма резервной копии не совпадает")
        new_id = str(uuid4())
        restored_at = utc_now()
        with closing(sqlite3.connect(staging / "project.sqlite")) as db, db:
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("Повреждена база резервной копии")
            if db.execute("PRAGMA user_version").fetchone()[0] not in (1, 2):
                raise ValueError("Версия проекта не поддерживается")
            for table in ("project", "history"):
                key = "id" if table == "project" else "ordinal"
                for row in db.execute(f"SELECT {key},state FROM {table}").fetchall():
                    state = json.loads(row[1])
                    validate_state(state, original_id)
                    state.setdefault("recovery", {}).update(
                        restored_from=original_id,
                        original_name=state["name"],
                        original_created_at=state["created_at"],
                    )
                    state["id"] = new_id
                    state["name"] = state["name"][:96] + " (восстановлено)"
                    state["created_at"] = restored_at
                    db.execute(
                        f"UPDATE {table} SET state=? WHERE {key}=?",
                        (json.dumps(state, ensure_ascii=False), row[0]),
                    )
            state = json.loads(db.execute("SELECT state FROM project").fetchone()[0])
            ledger = validate_draft_history(db, staging, state)
            validate_review_decision_history(db, state, ledger)
            if digest(staging / "original.gp") != state["original"]["sha256"]:
                raise ValueError("Исходный GP не соответствует проекту")
            for asset in state["assets"]:
                folder = staging / "assets" / asset["id"]
                source_file = folder / asset["source_file"]
                if not source_file.is_file():
                    raise ValueError("В архиве отсутствует исходный медиаресурс")
                if asset.get("source_sha256") and digest(source_file) != asset["source_sha256"]:
                    raise ValueError("Контрольная сумма исходного медиа не совпадает")
            for row in db.execute("SELECT id,body FROM jobs").fetchall():
                job = json.loads(row[1])
                job["project_id"] = new_id
                if job["status"] in ("running", "queued"):
                    job.update(status="interrupted", message="Восстановлено из копии. Повторите задачу")
                db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(job), row[0]))
        for path in staging.rglob("*.json"):
            if any(
                p in ("analyses", "rhythm-plans", "vision-tracks") for p in path.relative_to(staging).parts
            ):
                result = json.loads(path.read_text(encoding="utf8"))
                if result.get("project_id") == original_id:
                    result["project_id"] = new_id
                    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
        with closing(sqlite3.connect(staging / "project.sqlite")) as db:
            migrate(db, staging)
        os.replace(staging, store.root / new_id)
        return store.get(new_id)
    except (zipfile.BadZipFile, KeyError, sqlite3.DatabaseError, TypeError) as error:
        raise ValueError("Повреждённая или неполная резервная копия проекта") from error
    finally:
        if staging.exists():
            if staging.resolve().parent != store.root or not staging.name.startswith(".restore-"):
                raise ValueError("Неверный каталог восстановления")
            shutil.rmtree(staging)
