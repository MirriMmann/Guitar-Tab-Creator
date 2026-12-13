"""A5 preserves an explicit partition of acoustic evidence."""

import base64
from copy import deepcopy

from tab_refiner.audio_draft import make_adaptive_grid, render_gp
from tab_refiner.gp import import_gp
from tab_refiner.research_draft_free import candidates
from tab_refiner.research_partial_grid import partial_grid

TUNING = [64, 59, 55, 50, 45, 40]


def item(identity, midi, start, end, periodicity=.99):
    return {
        "id": identity, "midi": midi, "onset_us": start, "offset_us": end,
        "periodicity": periodicity, "spread_cents": 10., "frames": 15, "alternatives": [],
    }


def measured(rows):
    return candidates(rows, TUNING, 24, 0)


def test_existing_success_preserved():
    items = measured([item("a", 64, 125000, 250000), item("b", 67, 500000, 750000)])
    result = partial_grid(items, TUNING, 24, 0, 120, 0)
    assert result["grid"] == make_adaptive_grid(items, TUNING, 24, 0, 120, 0)
    assert result["excluded"] == []


def test_recovery_keeps_full_exclusion_evidence_and_roundtrips():
    items = measured([item("a", 64, 10000, 90000, .8), item("b", 67, 20000, 100000),
                      item("c", 35, 400000, 500000), item("d", 69, 500000, 700000)])
    before = deepcopy(items)
    result = partial_grid(items, TUNING, 24, 0, 120, 0)
    assert result["grid"]["exportable"]
    assert result["grid"]["subdivision"] == 32
    assert [n["source_id"] for n in result["grid"]["notes"]] == ["b", "d"]
    assert result["excluded"] == [
        {"observation": items[0], "reason": "attack_collision", "retained_source_id": "b"},
        {"observation": items[2], "reason": "unplayable_pitch", "retained_source_id": None},
    ]
    assert result["all_observations"] == items
    assert items == before
    assert result["strict_issue_counts"] == {"attack_collision": 2, "unplayable_pitch": 1}
    score = import_gp(base64.b64decode(render_gp(result["grid"])["data"], validate=True))
    assert [n["base_midi"] for n in score["events"] if not n["tie"]] == [67, 69]


def test_all_excluded_does_not_generate_empty_gp():
    items = measured([item("a", 35, 10000, 90000)])
    result = partial_grid(items, TUNING, 24, 0, 120, 0)
    assert not result["grid"]["exportable"]
    assert result["excluded"][0]["observation"] == items[0]


def test_input_order_does_not_change_collision_winner():
    items = measured([item("z", 64, 10000, 90000), item("a", 67, 10000, 100000)])
    forward = partial_grid(items, TUNING, 24, 0, 120, 0)
    reverse = partial_grid(items[::-1], TUNING, 24, 0, 120, 0)
    assert forward == reverse
    assert [n["source_id"] for n in forward["grid"]["notes"]] == ["a"]
