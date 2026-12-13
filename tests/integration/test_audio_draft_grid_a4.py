"""A4: finer provisional grid only when nearest sixteenths collide."""

import base64
from copy import deepcopy

from tab_refiner.audio_draft import make_adaptive_grid, make_grid, render_gp
from tab_refiner.gp import import_gp
from tab_refiner.research_draft_free import candidates

TUNING = [64, 59, 55, 50, 45, 40]


def item(identity, midi, start, end):
    return {
        "id": identity, "midi": midi, "onset_us": start, "offset_us": end,
        "periodicity": .99, "spread_cents": 10., "frames": 15, "alternatives": [],
    }


def measured(rows):
    return candidates(rows, TUNING, 24, 0)


def test_coarse_grid_preserved_when_valid():
    items = measured([item("a", 64, 125000, 250000), item("b", 67, 500000, 750000)])
    baseline = make_grid(items, TUNING, 24, 0, 120, 0)
    result = make_adaptive_grid(items, TUNING, 24, 0, 120, 0)
    assert result == baseline
    assert result["subdivision"] == 16


def test_fine_grid_rescues_two_attacks_and_roundtrips_real_gp():
    items = measured([item("a", 64, 90000, 145000), item("b", 67, 160000, 250000)])
    before = deepcopy(items)
    baseline = make_grid(items, TUNING, 24, 0, 120, 0)
    assert not baseline["exportable"]
    result = make_adaptive_grid(items, TUNING, 24, 0, 120, 0)
    assert result["exportable"] and result["subdivision"] == 32
    assert [n["source_id"] for n in result["notes"]] == ["a", "b"]
    assert [n["start_tick"] for n in result["notes"]] == [1, 3]
    assert items == before
    gp = base64.b64decode(render_gp(result)["data"], validate=True)
    score = import_gp(gp)
    attacks = [n for n in score["events"] if not n["tie"]]
    assert [n["base_midi"] for n in attacks] == [64, 67]
    assert [n["beat_position"]["num"] / n["beat_position"]["den"] for n in attacks] == [.125, .375]
    assert score["bar_count"] == 1
    assert not score["diagnostics"]


def test_fine_grid_does_not_hide_remaining_collision_or_unplayable_pitch():
    items = measured([item("a", 64, 10000, 90000), item("b", 67, 20000, 100000)])
    assert not make_adaptive_grid(items, TUNING, 24, 0, 120, 0)["exportable"]
    items = measured([item("a", 64, 90000, 145000), item("b", 67, 160000, 250000),
                      item("c", 35, 400000, 500000)])
    result = make_adaptive_grid(items, TUNING, 24, 0, 120, 0)
    assert not result["exportable"]
    assert any(n["reason"] == "unplayable_pitch" for n in result["issues"])
