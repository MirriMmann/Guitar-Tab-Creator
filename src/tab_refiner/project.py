"""Transactional, revisioned project storage with persistent undo/redo."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from .domain import events_with_time
from .migrations import migrate


class Conflict(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Projects:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def __getstate__(self):
        return {"root": self.root}

    def __setstate__(self, state):
        self.root = state["root"]
        self.lock = threading.RLock()

    def directory(self, project_id: str) -> Path:
        try:
            canonical = str(UUID(project_id))
        except ValueError as error:
            raise FileNotFoundError("Проект не найден") from error
        path = self.root / canonical
        if not (path / "project.sqlite").is_file():
            raise FileNotFoundError("Проект не найден")
        return path

    @contextmanager
    def connect(self, project_id: str):
        with self.lock:
            connection = sqlite3.connect(self.directory(project_id) / "project.sqlite", timeout=15)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            try:
                migrate(connection, self.directory(project_id))
                yield connection
            finally:
                connection.close()

    def create(
        self, score: dict, gp_data: bytes, name: str, filename: str, *, _project_id=None, _initialize=None
    ) -> dict:
        # Internal preallocated identity for staged publication, never an API parameter.
        project_id = str(uuid4()) if _project_id is None else _project_id
        if type(project_id) is not str or str(UUID(project_id)) != project_id:
            raise ValueError("invalid project identity")
        directory = self.root / project_id
        directory.mkdir()
        (directory / "assets").mkdir()
        (directory / "exports").mkdir()
        (directory / "original.gp").write_bytes(gp_data)
        state = {
            "schema_version": 2,
            "recovery": {},
            "id": project_id,
            "name": name.strip() or score["title"] or "Новый проект",
            "created_at": utc_now(),
            "score": score,
            "original_events": score["events"],
            "event_ids": {e["address"]: str(uuid4()) for e in score["events"]},
            "selected_track": next((t["index"] for t in score["tracks"] if t["editable"]), 0),
            "fret_count": 24,
            "anchors": [],
            "timing": {},
            "locks": {},
            "assets": [],
            "range": {"start_us": 0, "end_us": 20_000_000},
            "range_auto": True,
            "original": {"filename": Path(filename).name, "sha256": hashlib.sha256(gp_data).hexdigest()},
        }
        if _initialize is not None:
            state = _initialize(state, directory)
        with closing(sqlite3.connect(directory / "project.sqlite")) as db, db:
            db.executescript("""
                PRAGMA user_version=2;
                CREATE TABLE project (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER, cursor INTEGER, state TEXT);
                CREATE TABLE history (ordinal INTEGER PRIMARY KEY, state TEXT NOT NULL, label TEXT NOT NULL);
                CREATE TABLE requests (key TEXT PRIMARY KEY, digest TEXT NOT NULL);
                CREATE TABLE jobs (id TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE schema_migrations(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
                INSERT INTO schema_migrations VALUES(2, strftime('%Y-%m-%dT%H:%M:%fZ','now'));
            """)
            encoded = json.dumps(state, ensure_ascii=False)
            db.execute("INSERT INTO project VALUES(1,0,0,?)", (encoded,))
            db.execute("INSERT INTO history VALUES(0,?,?)", (encoded, "Создание проекта"))
        return self.get(project_id)

    def get(self, project_id: str) -> dict:
        with self.connect(project_id) as db:
            row = db.execute("SELECT * FROM project").fetchone()
            maximum = db.execute("SELECT MAX(ordinal) FROM history").fetchone()[0]
            state = json.loads(row["state"])
            state.update(
                revision=row["revision"], can_undo=row["cursor"] > 0, can_redo=row["cursor"] < maximum
            )
            return state

    def list(self) -> list[dict]:
        result = []
        for directory in self.root.iterdir():
            if not (directory / "project.sqlite").is_file():
                continue
            try:
                state = self.get(directory.name)
            except (ValueError, sqlite3.DatabaseError, OSError, KeyError, TypeError):
                continue
            result.append({k: state[k] for k in ("id", "name", "created_at", "revision")})
        return sorted(result, key=lambda p: p["created_at"], reverse=True)

    def issues(self):
        issues = []
        for directory in self.root.iterdir():
            if (directory / "project.sqlite").is_file():
                try:
                    self.get(directory.name)
                except (ValueError, sqlite3.DatabaseError, OSError, KeyError, TypeError):
                    issues.append(
                        {
                            "directory": directory.name,
                            "message": "Проект недоступен: повреждение или неподдерживаемая версия. Исходные файлы сохранены; восстановите резервную копию",
                        }
                    )
        return issues

    def change(
        self, project_id: str, expected: int | None, key: str, command: dict, transform, label: str
    ) -> dict:
        digest = hashlib.sha256(json.dumps(command, sort_keys=True).encode()).hexdigest()
        with self.connect(project_id) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                previous = db.execute("SELECT digest FROM requests WHERE key=?", (key,)).fetchone()
                if previous:
                    if previous[0] != digest:
                        raise Conflict("Этот ключ запроса уже использован для другого действия")
                    db.rollback()
                    return self.get(project_id)
                row = db.execute("SELECT * FROM project").fetchone()
                if expected is not None and expected != row["revision"]:
                    raise Conflict("Проект изменился в другом окне. Обновите его перед повторной правкой")
                state = json.loads(row["state"])
                if command.get("kind") in ("undo", "redo"):
                    cursor = row["cursor"] + (-1 if command["kind"] == "undo" else 1)
                    history = db.execute("SELECT state FROM history WHERE ordinal=?", (cursor,)).fetchone()
                    if history is None:
                        raise Conflict("В истории нет следующего действия")
                    encoded = history[0]
                elif command.get("kind") == "media_ready":
                    state = transform(state)
                    cursor = row["cursor"]
                    encoded = json.dumps(state, ensure_ascii=False)
                    # Preparation is a system update, not an undo step. Redoing
                    # an import must restore a ready asset, not a dead pending job.
                    for history in db.execute("SELECT ordinal,state FROM history").fetchall():
                        historical = json.loads(history["state"])
                        if any(a["id"] == command["id"] for a in historical["assets"]):
                            updated = transform(historical)
                            db.execute(
                                "UPDATE history SET state=? WHERE ordinal=?",
                                (json.dumps(updated, ensure_ascii=False), history["ordinal"]),
                            )
                else:
                    state = transform(state)
                    cursor = row["cursor"] + 1
                    encoded = json.dumps(state, ensure_ascii=False)
                    db.execute("DELETE FROM history WHERE ordinal>?", (row["cursor"],))
                    db.execute("INSERT INTO history VALUES(?,?,?)", (cursor, encoded, label))
                db.execute(
                    "UPDATE project SET revision=?,cursor=?,state=? WHERE id=1",
                    (row["revision"] + 1, cursor, encoded),
                )
                db.execute("INSERT INTO requests VALUES(?,?)", (key, digest))
                db.commit()
            except Exception:
                db.rollback()
                raise
        return self.get(project_id)

    def put_job(self, project_id: str, job: dict):
        with self.connect(project_id) as db, db:
            db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?)", (job["id"], json.dumps(job)))

    def jobs(self, project_id: str) -> list[dict]:
        with self.connect(project_id) as db:
            return [json.loads(row[0]) for row in db.execute("SELECT body FROM jobs")]

    def recover_jobs(self):
        for project in self.list():
            for job in self.jobs(project["id"]):
                if job["status"] in ("queued", "running"):
                    job.update(
                        status="interrupted",
                        message=(
                            "Анализ прерван при закрытии приложения. Повторите запуск на сохранённом проекте"
                            if job.get("kind") in ("analysis", "vision")
                            else "Подготовка прервана при закрытии приложения. Импортируйте файл повторно"
                        ),
                    )
                    self.put_job(project["id"], job)


def public_project(state: dict) -> dict:
    result = dict(state)
    result["events"] = events_with_time(state)
    result.pop("timing", None)
    result.pop("locks", None)
    return result
