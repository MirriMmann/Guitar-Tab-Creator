"""Versioned SQLite upgrades with a consistent pre-upgrade snapshot."""

import json
import sqlite3
from contextlib import closing
from uuid import uuid4

SCHEMA_VERSION = 2
BASE_SCHEMA = (
    "CREATE TABLE project (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER, cursor INTEGER, state TEXT)",
    "CREATE TABLE history (ordinal INTEGER PRIMARY KEY, state TEXT NOT NULL, label TEXT NOT NULL)",
    "CREATE TABLE requests (key TEXT PRIMARY KEY, digest TEXT NOT NULL)",
    "CREATE TABLE jobs (id TEXT PRIMARY KEY, body TEXT NOT NULL)",
)
MIGRATION_SCHEMA = "CREATE TABLE schema_migrations(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"


def initialize_schema(db):
    for statement in (*BASE_SCHEMA, MIGRATION_SCHEMA):
        db.execute(statement)
    db.execute("INSERT INTO schema_migrations VALUES(2, strftime('%Y-%m-%dT%H:%M:%fZ','now'))")
    db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")


def validate_imported_schema(db):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version not in (1, SCHEMA_VERSION):
        raise ValueError("Версия проекта не поддерживается")
    statements = BASE_SCHEMA if version == 1 else (*BASE_SCHEMA, MIGRATION_SCHEMA)
    with closing(sqlite3.connect(":memory:")) as expected:
        for sql in statements:
            expected.execute(sql)
        schema = "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name"
        if db.execute(schema).fetchall() != expected.execute(schema).fetchall():
            raise ValueError("Схема базы резервной копии отличается от схемы приложения")
    if db.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
        raise ValueError("Повреждена база резервной копии")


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
            db.execute(MIGRATION_SCHEMA)
            db.execute("INSERT INTO schema_migrations VALUES(2, strftime('%Y-%m-%dT%H:%M:%fZ','now'))")
            db.execute("PRAGMA user_version=2")
        db.commit()
    except Exception:
        db.rollback()
        raise
