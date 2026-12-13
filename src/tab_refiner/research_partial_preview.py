"""A6b2a: one bounded server-owned preview, explicit publication and replay."""

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from uuid import UUID, uuid4

from .project import Conflict
from .research_partial_ledger import decode_ledger
from .research_partial_storage import (
    _linked,
    _metadata,
    create_draft_project,
    validate_draft_history,
)

TTL_SECONDS = 900
MAX_PAYLOAD_BYTES = 51 * 1024 * 1024


@dataclass(frozen=True)
class _Prepared:
    identifier: str
    wav: bytes
    gp: bytes
    ledger: bytes
    name: str
    expires: float
    summary: dict
    origin: dict


def _valid_identity(value):
    try:
        return type(value) is str and str(UUID(value)) == value
    except ValueError:
        return False


def _status(identifier, state):
    result = {"preview_id": identifier, "status": state}
    if state == "committed":
        result["project_id"] = identifier
    return result


class DraftPreviews:
    """Internal lifecycle; IDs identify operations, not authenticated callers."""

    def __init__(self, store, *, clock=None):
        self.store = store
        self.clock = time.monotonic if clock is None else clock
        self._gate = threading.Lock()
        self._prepared = None
        self._committing = None

    def _enter(self):
        if not self._gate.acquire(blocking=False):
            raise Conflict("draft preview operation is in progress")

    def _expire(self):
        if self._prepared is not None and self.clock() >= self._prepared.expires:
            self._prepared = None

    def prepare(self, wav, gp, ledger, name):
        self._enter()
        try:
            self._expire()
            if (any(type(data) is not bytes for data in (wav, gp, ledger))
                    or len(wav) + len(gp) + len(ledger) > MAX_PAYLOAD_BYTES
                    or type(name) is not str or len(name) > 128):
                raise ValueError("invalid preview payload")
            checked = decode_ledger(ledger, wav, gp)
            report = checked["report"]
            identifier = str(uuid4())
            summary = {
                "preview_id": identifier, "status": "prepared",
                "observations": len(report["all_observations"]),
                "retained": len(report["grid"]["notes"]),
                "excluded": len(report["excluded"]),
                "subdivision": report["grid"]["subdivision"],
                "recognizer": checked["recognizer"],
                "provisional": True, "write_authority": False,
            }
            # Replace only after validation. Retain no decoded report or score.
            self._prepared = _Prepared(identifier, wav, gp, ledger, name,
                                       self.clock() + TTL_SECONDS, summary,
                                       _metadata(wav, gp, ledger))
            return dict(summary)
        finally:
            self._gate.release()

    def _receipt(self, identifier, expected=None):
        """Distinguish absence, unrelated project, verified publication, ambiguity."""
        folder = self.store.root / identifier
        with self.store.lock:
            try:
                folder.lstat()
            except FileNotFoundError:
                return "absent"
            except OSError:
                return "recovery_required"
            try:
                if _linked(folder) or not folder.is_dir() or folder.resolve().parent != self.store.root:
                    return "recovery_required"
                database = folder / "project.sqlite"
                if _linked(database) or not database.is_file():
                    return "recovery_required"
                state = self.store.get(identifier)
                if state.get("id") != identifier:
                    return "recovery_required"
                # A restored copy carries the old publication ID and is not its receipt.
                if state.get("draft_publication_id") != identifier:
                    return "unrelated"
                if expected is not None and state.get("draft_evidence") != expected:
                    return "recovery_required"
                with self.store.connect(identifier) as db:
                    if validate_draft_history(db, folder, state) is None:
                        return "recovery_required"
                    for (encoded,) in db.execute("SELECT state FROM history"):
                        # Validate the marker as well as origin across every snapshot.
                        if json.loads(encoded).get("draft_publication_id") != identifier:
                            return "recovery_required"
                return "committed"
            except (ValueError, OSError, sqlite3.DatabaseError, KeyError, TypeError, RuntimeError):
                return "recovery_required"

    def status(self, preview_id):
        if not _valid_identity(preview_id):
            return _status(preview_id, "unavailable")
        if not self._gate.acquire(blocking=False):
            return _status(preview_id, "committing" if self._committing == preview_id else "busy")
        try:
            self._expire()
            active = self._prepared
            if active is not None and active.identifier == preview_id:
                return dict(active.summary)
            receipt = self._receipt(preview_id)
            return _status(preview_id, receipt if receipt in ("committed", "recovery_required") else "unavailable")
        finally:
            self._gate.release()

    def commit(self, preview_id):
        if not _valid_identity(preview_id):
            raise ValueError("invalid preview identity")
        self._enter()
        try:
            self._expire()
            active = self._prepared
            if active is None or active.identifier != preview_id:
                receipt = self._receipt(preview_id)
                if receipt in ("committed", "recovery_required"):
                    return _status(preview_id, receipt)
                raise ValueError("preview unavailable")
            self._committing = preview_id
            # Do not retry an occupied or uninspectable destination.
            receipt = self._receipt(preview_id, active.origin)
            if receipt != "absent":
                self._prepared = None
                return _status(preview_id, "committed" if receipt == "committed" else "recovery_required")
            try:
                create_draft_project(self.store, active.wav, active.gp, active.ledger,
                                     active.name, _publication_id=preview_id)
            except Exception:
                # An exception is not evidence that no effect occurred.
                receipt = self._receipt(preview_id, active.origin)
                if receipt == "absent":
                    raise
                self._prepared = None
                return _status(preview_id, "committed" if receipt == "committed" else "recovery_required")
            self._prepared = None
            receipt = self._receipt(preview_id, active.origin)
            return _status(preview_id, "committed" if receipt == "committed" else "recovery_required")
        finally:
            self._committing = None
            self._gate.release()

    def discard(self, preview_id):
        if not _valid_identity(preview_id):
            raise ValueError("invalid preview identity")
        self._enter()
        try:
            self._expire()
            if self._prepared is not None and self._prepared.identifier == preview_id:
                self._prepared = None
        finally:
            self._gate.release()
