"""Read-only review of the immutable initial draft, not the edited score."""

import logging

from .research_partial_storage import validate_draft_bundle

_SCOPE = {"scope": "initial_draft", "provisional": True, "write_authority": False}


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
        end = offset + limit
        return {
            "status": "available", **_SCOPE,
            "observations": len(report["all_observations"]),
            "retained": len(notes), "excluded": len(excluded),
            "review_items": len(items), "offset": offset,
            "next_offset": end if end < len(items) else None,
            "items": items[offset:end],
        }
