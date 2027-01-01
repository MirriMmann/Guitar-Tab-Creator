"""Independent score expectations for a single repeated open string."""

import base64
import json

import pytest

from benchmarks.phrase_rhythm import controls, exercise, summary
from tab_refiner.gp import import_gp
from tab_refiner.phrase_preview import phrase_preview
from tab_refiner.phrase_rhythm import guide_bonus, local_clock, score_guide, triplet_path
from tab_refiner.recording_tempo import tempo_options


@pytest.mark.parametrize(("name", "spans", "bpm", "pickup"), list(controls()))
def test_phrase_rhythm_gp_roundtrip(name, spans, bpm, pickup):
    data = exercise(name, spans)
    result = phrase_preview(**data, fret_count=24, bpm=bpm)
    score = import_gp(base64.b64decode(result["gp_base64"]))
    assert not score["diagnostics"]
    stats = summary(result, score, spans, pickup)
    assert stats["onset_mae_beats"] == stats["duration_mae_beats"] == stats["wrong_bar"] == 0
    assert result["leading_silence_us"] == 1_000_000
    assert [a["time_us"] for a in result["anchors"][:-1]] == [n["onset_us"] for n in data["phrase"]["notes"]]
    if name == "drift":
        assert stats["pickup_eighths"] == 1 and stats["local_clock"]
        assert stats["bpm"] == 120
    if name == "triplets":
        assert result["triplet_count"] == 1
        beats = json.loads(score["score_json"])["tracks"][0]["staves"][0]["bars"][0]["voices"][0]["beats"]
        assert [(b["tupletnumerator"], b["tupletdenominator"]) for b in beats[:3]] == [(3, 2)] * 3
    if name == "pause":
        assert stats["cross_bar"] == 1 and stats["rests"] == 3
    if name == "short":
        assert stats["rests"] == 2 and stats["resolution"] == 32


def test_chord_release_grouping_preserves_audio_tails_and_sustained_voice():
    data = exercise("chord", [(0, 0.9), (0, 1.1), (0, 4.5), (5, 6)])
    for i, n in enumerate(data["phrase"]["notes"][:3]):
        n.update(string=i + 1, midi=data["track"]["tuning"][i], attack_group="chord")
    result = phrase_preview(**data, fret_count=24, bpm=120)
    score = import_gp(base64.b64decode(result["gp_base64"]))
    assert not score["diagnostics"]
    initial = [e for e in score["events"] if not e["tie"] and e["string"] in (1, 2) and e["bar"] == 0]
    assert len(initial) == 2 and all(e["duration_beats"] == {"num": 1, "den": 1} for e in initial)
    assert any(e["bar"] == 1 and e["string"] == 3 and e["tie"] for e in score["events"])
    timing = result["event_timing"].values()
    for n in data["phrase"]["notes"]:
        assert (
            max(t["offset_us"] for t in timing if t["observation_id"] == n["observation_id"])
            == n["offset_us"]
        )


def test_guarded_clock_and_partial_triplets():
    assert local_clock([0, 250000, 500000, 750000, 1110000, 1150000, 1500000, 1750000], 500000) is None
    assert triplet_path([0, 166667, 500000, 1000000], 500000) is None
    assert triplet_path([0, 166667, 333333], 500000) is None
    assert triplet_path([0, 125000, 250000, 375000, 500000], 500000) is None


def test_only_valid_linked_score_intervals_give_a_bounded_bonus():
    events = [
        {"address": str(i), "track": 0, "tie": False, "beat_position": {"num": i, "den": 2}} for i in range(5)
    ]
    state = {
        "score": {"diagnostics": [], "events": events},
        "selected_track": 0,
        "event_ids": {str(i): i for i in range(5)},
    }
    guide = score_guide(state)
    items = [{"source_id": i, "onset_us": 100 * i} for i in range(5)]
    ticks = {100 * i: 2 * i for i in range(5)}
    assert guide_bonus(items, ticks, 4, guide) == 5
    assert guide_bonus(items, ticks, 8, guide) == 0
    assert guide_bonus(items[:3], ticks, 4, guide) == 0
    state["score"]["diagnostics"].append("incomplete")
    assert not score_guide(state)


def test_tempo_octaves_are_evaluated_and_manual_tempo_cannot_be_overruled():
    tried = []

    def quality(value):
        tried.append(value)
        return 0

    times = list(range(0, 4000000, 250000))
    tempo_options(times, grid_quality=quality, compare_octaves=True)
    assert {60, 120, 240} <= set(tried)
    tried.clear()
    assert tempo_options(times, 110, grid_quality=quality, compare_octaves=True)["bpm"] == 110
    assert not tried
