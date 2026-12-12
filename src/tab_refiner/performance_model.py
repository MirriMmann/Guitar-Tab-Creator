"""Read-only links from the written score to existing analysis evidence.

A projection of trusted server snapshots, not a new inference or write gate.
"""

from collections import Counter
from copy import deepcopy

DRAFT_FIELDS = (
    "address",
    "beat_position",
    "duration_beats",
    "base_midi",
    "string",
    "fret",
    "onset_us",
    "offset_us",
    "locked_fields",
    "tie_origin",
)


def _identifier(value):
    if not isinstance(value, str) or not value:
        raise ValueError("invalid evidence identity")
    return value


def _index(rows, field):
    result = {}
    for row in rows:
        key = _identifier(row[field])
        if key in result:
            raise ValueError("duplicate evidence identity")
        result[key] = row
    return result


def _roots(events):
    roots = {}
    for key in events:
        chain = set()
        current = key
        while current not in roots:
            if current not in events or current in chain:
                raise ValueError("dangling or cyclic tie origin")
            chain.add(current)
            parent = events[current]["tie_origin"]
            if parent is None:
                roots[current] = current
                break
            current = _identifier(parent)
        for member in chain:
            roots[member] = roots[current]
    return roots


def _references(values, known):
    if not isinstance(values, list):
        raise TypeError("expected a reference list")
    refs = [_identifier(value) for value in values]
    if len(set(refs)) != len(refs) or any(ref not in known for ref in refs):
        raise ValueError("duplicate or dangling evidence reference")
    return refs


def build_performance_model(project, analysis):
    """Link notes and evidence at the exact original input revision.

    The caller must obtain public_project and load_analysis from a consistent
    server snapshot. A fresh continued review session can still be excluded
    here, deliberately, because its current score is not the input score.
    """
    revision = project["revision"]
    if (
        _identifier(project["id"]) != analysis["project_id"]
        or type(revision) is not int
        or revision < 0
        or type(analysis["input_revision"]) is not int
        or revision != analysis["input_revision"]
        or analysis.get("stale") is not False
    ):
        raise ValueError("analysis is not an exact fresh input snapshot")
    asset_id = _identifier(analysis["asset_id"])
    if asset_id not in _index(project["assets"], "id"):
        raise ValueError("analysis asset is absent from project")
    all_events = _index(project["events"], "id")
    events = {key: row for key, row in all_events.items() if row["track"] == project["selected_track"]}
    roots = _roots(events)
    members = {}
    for key in events:
        members.setdefault(roots[key], []).append(key)
    evidence = {
        root: {
            "alignment": "not_assessed",
            "observation_ids": [],
            "proposal_ids": [],
            "fusion_event_id": None,
            "technique_event_id": None,
        }
        for root in members
    }
    observations = _index(analysis["features"]["observations"], "id")
    used = Counter()
    for root, match in _index(analysis["matches"], "event_id").items():
        if root not in evidence:
            raise ValueError("match must reference a selected-track root")
        refs = _references(match["observation_ids"], observations)
        if not refs:
            raise ValueError("empty matched observation list")
        evidence[root]["alignment"] = "matched"
        evidence[root]["observation_ids"] = refs
        used.update(refs)
    unlinked = []
    for proposal_id, proposal in _index(analysis["proposals"], "id").items():
        root = proposal["event_id"]
        refs = _references(proposal.get("observation_ids", []), observations)
        linked_members = _references(proposal["member_ids"], events)
        if root is None:
            if linked_members or proposal["kind"] != "extra_audio" or not refs:
                raise ValueError("invalid unlinked proposal")
            unlinked.append(proposal_id)
            continue
        if root not in evidence or set(linked_members) != set(members[root]):
            raise ValueError("proposal must reference its selected-track group")
        entry = evidence[root]
        if proposal["kind"] == "unmatched":
            if entry["alignment"] == "matched":
                raise ValueError("conflicting alignment evidence")
            entry["alignment"] = "unmatched"
        entry["proposal_ids"].append(proposal_id)
    for section, rows, field in (
        ("fusion", (analysis.get("fusion") or {}).get("segments", []), "fusion_event_id"),
        ("technique", (analysis.get("technique_report") or {}).get("measurements", []), "technique_event_id"),
    ):
        for root in _index(rows, "event_id"):
            if root not in evidence or evidence[root]["alignment"] != "matched":
                raise ValueError(f"{section} must refer to a matched root")
            evidence[root][field] = root
    return {
        "schema": "performance-model.v1",
        "project_id": project["id"],
        "project_revision": revision,
        "selected_track": project["selected_track"],
        "analysis_id": _identifier(analysis["id"]),
        "asset_id": asset_id,
        "range": {key: analysis["range"][key] for key in ("start_us", "end_us")},
        "notes": [
            {
                "event_id": key,
                "evidence_root": roots[key],
                "draft": {field: deepcopy(event[field]) for field in DRAFT_FIELDS},
            }
            for key, event in events.items()
        ],
        "evidence": evidence,
        "shared_observation_ids": sorted(key for key, count in used.items() if count > 1),
        "unlinked_observation_ids": sorted(set(observations) - used.keys()),
        "unlinked_proposal_ids": unlinked,
        "write_authority": False,
    }
