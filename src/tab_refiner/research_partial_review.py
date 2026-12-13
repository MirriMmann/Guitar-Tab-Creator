"""Read-only review of the immutable initial draft, not the edited score."""

import json
import logging

from .research_partial_storage import validate_draft_bundle

_SCOPE = {"scope": "initial_draft", "provisional": True, "write_authority": False}
DECISION_SCHEMA = "initial-review-decisions-a7.v1"
DECISION_FIELD = "initial_review_decisions"
_DECISIONS = ("reviewed", "deferred")


def _item(observation, disposition, reasons, competitor=None):
    return {
        "source_id": observation["source_id"],
        "onset_us": observation["onset_us"],
        "offset_us": observation["offset_us"],
        "measured_midi": observation["measured_midi"],
        "measured_alternatives": list(observation["measured_alternatives"]),
        "disposition": disposition,
        "reasons": reasons,
        "retained_source_id": competitor,
    }


def _review_items(report):
    notes = report["grid"]["notes"]
    excluded = report["excluded"]
    items = [
        _item(entry["observation"], "excluded", [entry["reason"]], entry["retained_source_id"])
        for entry in excluded
    ]
    for note in notes:
        reasons = []
        if note["review_priority"] == "uncertain":
            reasons.append("uncertain_observation")
        if note["duration_shortened"]:
            reasons.append("duration_shortened")
        if reasons:
            items.append(_item(note, "retained", reasons))
    items.sort(key=lambda item: (item["disposition"] != "excluded", item["onset_us"], item["source_id"]))
    return items


def _queued_ids(ledger):
    return {item["source_id"] for item in _review_items(ledger["report"])} if ledger is not None else set()


def _validate_decisions(state, queued_ids, ledger_sha):
    """Validate declared historical attention status, never musical correctness."""
    if DECISION_FIELD not in state:
        return {}
    metadata = state[DECISION_FIELD]
    if (
        ledger_sha is None
        or type(metadata) is not dict
        or set(metadata) != {"schema", "ledger_sha256", "items"}
        or metadata["schema"] != DECISION_SCHEMA
        or metadata["ledger_sha256"] != ledger_sha
        or type(metadata["items"]) is not dict
    ):
        raise ValueError("invalid initial review decisions")
    items = metadata["items"]
    if len(items) > len(queued_ids) or any(
        source_id not in queued_ids or type(decision) is not str or decision not in _DECISIONS
        for source_id, decision in items.items()
    ):
        raise ValueError("invalid initial review decision item")
    return items


def apply_initial_review_decision(state, folder, payload):
    """Called only within the existing revision/idempotency transaction."""
    if (
        type(payload) is not dict
        or set(payload) != {"source_id", "decision", "ledger_sha256"}
        or type(payload["source_id"]) is not str
        or type(payload["decision"]) is not str
        or payload["decision"] not in _DECISIONS
        or type(payload["ledger_sha256"]) is not str
    ):
        raise ValueError("invalid initial review decision")
    try:
        ledger = validate_draft_bundle(folder, state)
    except (OSError, KeyError, TypeError, RuntimeError) as error:
        raise ValueError("initial draft evidence unavailable") from error
    if ledger is None:
        raise ValueError("project has no initial draft evidence")
    ledger_sha = state["draft_evidence"]["ledger_sha256"]
    queued_ids = _queued_ids(ledger)
    if payload["ledger_sha256"] != ledger_sha or payload["source_id"] not in queued_ids:
        raise ValueError("initial review decision does not match queued evidence")
    previous = _validate_decisions(state, queued_ids, ledger_sha)
    return {
        **state,
        DECISION_FIELD: {
            "schema": DECISION_SCHEMA,
            "ledger_sha256": ledger_sha,
            "items": {**previous, payload["source_id"]: payload["decision"]},
        },
    }


def validate_review_decision_history(db, state, ledger):
    """Restore admission after the entire initial draft history was validated."""
    queued_ids = _queued_ids(ledger)
    ledger_sha = state["draft_evidence"]["ledger_sha256"] if ledger is not None else None
    _validate_decisions(state, queued_ids, ledger_sha)
    for (encoded,) in db.execute("SELECT state FROM history"):
        _validate_decisions(json.loads(encoded), queued_ids, ledger_sha)


def initial_review(store, project_id, offset=0, limit=50):
    """Project a bounded page of validated historical evidence without edit authority."""
    if type(offset) is not int or not 0 <= offset <= 2400 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("invalid review pagination")
    with store.lock:
        state = store.get(project_id)
        folder = store.directory(project_id)
        try:
            ledger = validate_draft_bundle(folder, state)
        except (ValueError, OSError, KeyError, TypeError, RuntimeError):
            logging.getLogger(__name__).warning("Initial review evidence unavailable")
            return {"status": "unavailable", **_SCOPE}
        if ledger is None:
            return {"status": "not_applicable", "write_authority": False}

        report = ledger["report"]
        notes = report["grid"]["notes"]
        excluded = report["excluded"]
        items = _review_items(report)
        end = offset + limit
        return {
            "status": "available", **_SCOPE,
            "observations": len(report["all_observations"]),
            "retained": len(notes), "excluded": len(excluded),
            "review_items": len(items), "offset": offset,
            "next_offset": end if end < len(items) else None,
            "items": items[offset:end],
        }
