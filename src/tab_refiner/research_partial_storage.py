"""A6b1 internal publication of server-owned initial draft evidence."""

import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

from .audio_draft import MAX_AUDIO_BYTES
from .gp import import_gp
from .project import Conflict, Projects
from .research_partial_ledger import MAX_GP_BYTES, MAX_LEDGER_BYTES, decode_ledger

ORIGIN_SCHEMA = "partial-draft-origin-a6b.v1"
WAV = "evidence/original.wav"
LEDGER = "evidence/partial-draft-ledger.json"
GP = "original.gp"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _metadata(wav, gp, ledger):
    return {
        "schema": ORIGIN_SCHEMA,
        "provisional": True,
        "audio_sha256": _sha(wav),
        "gp_sha256": _sha(gp),
        "ledger_sha256": _sha(ledger),
    }


def _linked(path):
    return path.is_symlink() or path.is_junction()


def _read(folder, relative, limit):
    path = folder / relative
    if _linked(folder) or _linked(path.parent) or _linked(path) or not path.is_file():
        raise ValueError("initial evidence is missing or linked")
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("initial evidence leaves project directory")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("initial evidence exceeds size bounds")
    return data


def validate_draft_bundle(folder, state):
    """Validate fixed initial files against origin metadata, not the edited score."""
    if "draft_evidence" not in state:
        if any(os.path.lexists(folder / name) for name in (WAV, LEDGER)):
            raise ValueError("undeclared initial draft evidence")
        return None
    origin = state["draft_evidence"]
    if type(origin) is not dict or origin.get("provisional") is not True:
        raise ValueError("invalid initial draft origin")
    wav = _read(folder, WAV, MAX_AUDIO_BYTES)
    gp = _read(folder, GP, MAX_GP_BYTES)
    ledger = _read(folder, LEDGER, MAX_LEDGER_BYTES)
    if origin != _metadata(wav, gp, ledger) or state["original"]["sha256"] != origin["gp_sha256"]:
        raise ValueError("initial draft origin digest differs")
    return decode_ledger(ledger, wav, gp)


def validate_draft_history(db, folder, state):
    """Restore and staging must agree with every stored history origin."""
    declared = "draft_evidence" in state
    origin = state.get("draft_evidence")
    if declared and (type(origin) is not dict or origin.get("provisional") is not True):
        raise ValueError("invalid initial draft origin")
    for (encoded,) in db.execute("SELECT state FROM history"):
        historical = json.loads(encoded)
        if ("draft_evidence" in historical) != declared or historical.get("draft_evidence") != origin:
            raise ValueError("initial draft origin differs in history")
        if declared and (
            historical["draft_evidence"].get("provisional") is not True
            or historical["original"]["sha256"] != state["original"]["sha256"]
        ):
            raise ValueError("initial draft origin differs in history")
    return validate_draft_bundle(folder, state)


def _remove_staging(stage, root, identity):
    current = stage.lstat()
    if (
        _linked(stage)
        or stage.resolve().parent != root
        or not stage.name.startswith(".draft-stage-")
        or (current.st_dev, current.st_ino) != identity
    ):
        raise OSError("draft staging ownership changed; retained for recovery")
    shutil.rmtree(stage)


def create_draft_project(store, wav, gp, ledger, name, *, _publication_id=None):
    """Validate before visibility; no external score, path, media job or HTTP endpoint."""
    report = decode_ledger(ledger, wav, gp)["report"]
    score = import_gp(gp)
    origin = _metadata(wav, gp, ledger)
    with store.lock:
        stage = Path(tempfile.mkdtemp(prefix=".draft-stage-", dir=store.root))
        info = stage.lstat()
        identity = (info.st_dev, info.st_ino)
        published = False
        try:
            isolated = Projects(stage)
            initial = isolated.create(score, gp, name, "audio-draft.gp", _project_id=_publication_id)
            project_id = initial["id"]
            folder = isolated.directory(project_id)
            (folder / "evidence").mkdir()
            (folder / WAV).write_bytes(wav)
            (folder / LEDGER).write_bytes(ledger)
            with isolated.connect(project_id) as db, db:
                for table in ("project", "history"):
                    row = db.execute(f"SELECT state FROM {table}").fetchone()
                    state = json.loads(row[0])
                    state["draft_evidence"] = origin
                    if report["grid"]["origin_us"]:
                        state["anchors"] = [
                            {"beat": {"num": 0, "den": 1}, "time_us": report["grid"]["origin_us"]}
                        ]
                    if _publication_id is not None:
                        state["draft_publication_id"] = project_id
                    db.execute(f"UPDATE {table} SET state=?", (json.dumps(state, ensure_ascii=False),))
            state = isolated.get(project_id)
            with isolated.connect(project_id) as db:
                validate_draft_history(db, folder, state)
            # Flush owned files before publication. Directory fsync/power-loss guarantees
            # are deliberately outside this slice; SQLite connections are already closed.
            for relative in (GP, WAV, LEDGER, "project.sqlite"):
                with (folder / relative).open("r+b") as stream:
                    os.fsync(stream.fileno())
            destination = store.root / project_id
            if (
                _linked(stage)
                or _linked(folder)
                or folder.resolve().parent != stage
                or os.path.lexists(destination)
            ):
                raise Conflict("draft publication destination is unavailable")
            folder.rename(destination)
            published = True
            return state
        finally:
            try:
                _remove_staging(stage, store.root, identity)
            except OSError as error:
                if not published:
                    raise
                # Do not report a completed publication as a failed create.
                logging.getLogger(__name__).warning(
                    "Published draft; staging cleanup failed (errno=%s)", error.errno
                )


def evidence_status(store, project_id):
    """Read bounded status independently of score availability; never confirm notes."""
    with store.lock:
        state = store.get(project_id)
        folder = store.directory(project_id)
        try:
            ledger = validate_draft_bundle(folder, state)
        except (ValueError, OSError, KeyError, TypeError):
            return {"status": "unavailable", "provisional": True, "write_authority": False}
        if ledger is None:
            return {"status": "not_applicable", "write_authority": False}
        report = ledger["report"]
        return {
            "status": "available",
            "observations": len(report["all_observations"]),
            "retained": len(report["grid"]["notes"]),
            "excluded": len(report["excluded"]),
            "provisional": True,
            "write_authority": False,
        }
