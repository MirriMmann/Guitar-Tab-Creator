"""Versioned SQLite upgrades with a consistent pre-upgrade snapshot."""

import json
import sqlite3
from contextlib import closing
from uuid import uuid4

SCHEMA_VERSION = 2


def migrate(db, directory):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        return
    if version != 1:
        raise ValueError(f"Версия проекта {version} не поддерживается. Нужна другая версия приложения")
    backup_dir = directory / "backups"
    backup_dir.mkdir(exist_ok=True)
    snapshot = backup_dir / f"before-v2-{uuid4()}.sqlite"
    with closing(sqlite3.connect(snapshot)) as target:
        db.backup(target)
    db.execute("BEGIN IMMEDIATE")
    try:
        if db.execute("PRAGMA user_version").fetchone()[0] == 1:
            for table in ("project", "history"):
                key = "id" if table == "project" else "ordinal"
                for row in db.execute(f"SELECT {key},state FROM {table}").fetchall():
                    state = json.loads(row[1])
                    state["schema_version"] = 2
                    state.setdefault("recovery", {})
                    db.execute(
                        f"UPDATE {table} SET state=? WHERE {key}=?",
                        (json.dumps(state, ensure_ascii=False), row[0]),
                    )
            db.execute(
                "CREATE TABLE schema_migrations(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            db.execute("INSERT INTO schema_migrations VALUES(2, strftime('%Y-%m-%dT%H:%M:%fZ','now'))")
            db.execute("PRAGMA user_version=2")
        db.commit()
    except Exception:
        db.rollback()
        raise
