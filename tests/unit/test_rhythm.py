import pytest

from tab_refiner.rhythm import (
    RhythmGrid,
    clock_beat,
    clock_time,
    duration_parts,
    quantize_events,
    tempo_candidates,
)


def test_piecewise_rubato_clock_roundtrip_and_invalid_anchors():
    grid = RhythmGrid(
        bpm=120.0,
        origin_us=100000,
        beat_times=[
            {"beat": {"num": 0, "den": 1}, "time_us": 100000},
            {"beat": {"num": 4, "den": 1}, "time_us": 2100000},
            {"beat": {"num": 8, "den": 1}, "time_us": 5100000},
        ],
    )
    for beat in (0, 1.5, 4, 6, 9):
        assert clock_beat(clock_time(beat, grid), grid) == pytest.approx(beat)
    with pytest.raises(ValueError):
        RhythmGrid(origin_us=0, beat_times=[{"beat": {"num": 1, "den": 1}, "time_us": 0}])


def test_tempos_include_half_double_and_phase_not_a_single_answer():
    candidates = tempo_candidates([300000 + i * 500000 for i in range(12)])
    assert {60, 120, 240} <= {c["bpm"] for c in candidates}
    assert all(0 <= c["origin_us"] <= 300000 for c in candidates)
    assert any(c["origin_us"] == 50000 for c in candidates)
    assert tempo_candidates([0, 500000]) == []


def test_quantization_preserves_raw_times_and_exposes_alternatives():
    grid = RhythmGrid(bpm=120.0, origin_us=300000)
    events = [
        {"event_id": str(i), "onset_us": 300000 + i * 500000 + 10000, "offset_us": 650000 + i * 500000}
        for i in range(4)
    ]
    next_notes, _ = quantize_events(events, grid)
    gated, _ = quantize_events(events, grid, sustain="acoustic")
    assert [e["start_tick"] for e in next_notes] == [0, 4, 8, 12]
    assert next_notes[0]["end_tick"] == 4 and gated[0]["end_tick"] == 3
    assert next_notes[0]["onset_us"] == 310000 and next_notes[0]["onset_error_ms"] == -10


def test_duration_parts_use_dots_and_ties_and_never_cross_bar():
    parts = duration_parts(14, 37)
    assert sum(p["ticks"] for p in parts) == 23
    assert all(p["start_tick"] // 16 == (p["start_tick"] + p["ticks"] - 1) // 16 for p in parts)
    assert duration_parts(0, 6)[0]["dots"] == 1
    assert len(duration_parts(0, 32)) == 2


def test_unrepresentable_dense_notes_raise_instead_of_dropping():
    events = [{"onset_us": i * 100, "offset_us": 1000 + i * 100} for i in range(40)]
    with pytest.raises(ValueError, match="близки"):
        quantize_events(events, RhythmGrid())
