from threading import Event

import pytest

from tab_refiner import alignment
from tab_refiner.alignment import align_sequence, constrained_dtw
from tab_refiner.audio import AudioConfig


def group(midi, index):
    return {
        "base_midi": midi,
        "beat_position": {"num": index, "den": 1},
        "onset_us": index * 500000,
        "offset_us": (index + 1) * 500000,
        "locked_fields": [],
    }


def obs(midi, time):
    return {"midi": midi, "onset_us": time, "offset_us": time + 400000, "periodicity": 0.99}


def test_order_alignment_models_missing_and_extra_events():
    groups = [group(m, i) for i, m in enumerate([60, 62, 64])]
    state = {"anchors": []}
    path, _ = align_sequence(groups, [obs(60, 0), obs(64, 1000000)], state, AudioConfig(), Event())
    assert (1, []) in path
    path, _ = align_sequence(
        groups,
        [obs(60, 0), obs(82, 250000), obs(62, 500000), obs(64, 1000000)],
        state,
        AudioConfig(),
        Event(),
    )
    assert (None, [1]) in path


def test_order_does_not_scatter_a_short_draft_across_repeated_phrases():
    groups = [group(m, i) for i, m in enumerate([61, 63, 65])]
    observations = [obs(m, i * 500000) for i, m in enumerate([60, 62, 64, 60, 62, 64])]
    path, _ = align_sequence(groups, observations, {"anchors": []}, AudioConfig(), Event())
    assert [indexes[0] for index, indexes in path if index is not None] == [0, 1, 2]


def test_rhythm_dtw_has_clock_band_hard_anchors_and_bounded_steps():
    groups = [group(m, i) for i, m in enumerate([60, 62, 64])]
    observations = [obs(m, i * 500000 + 40000) for i, m in enumerate([60, 62, 64])]
    state = {"anchors": [{"beat": {"num": 1, "den": 1}, "time_us": 500000}]}
    path, _ = constrained_dtw(groups, observations, state, AudioConfig(alignment="rhythm"), Event())
    assert path == [(0, [0]), (1, [1]), (2, [2])]
    observations[1]["onset_us"] = 900000
    assert constrained_dtw(groups, observations, state, AudioConfig(alignment="rhythm"), Event()) is None


def test_weak_subharmonic_does_not_shift_the_rest_of_the_phrase():
    groups = [group(m, i) for i, m in enumerate([75, 75, 73, 74, 75, 63])]
    observations = [obs(m, i * 500000) for i, m in enumerate([75, 74, 49, 73, 74, 75, 63])]
    observations[2]["periodicity"] = 0.85
    path, _ = align_sequence(groups, observations, {"anchors": []}, AudioConfig(), Event())
    assert (None, [2]) in path
    assert (5, [6]) in path


def test_global_pitch_disagreement_requires_manual_check(monkeypatch):
    groups = []
    for i in range(8):
        g = {
            **group(40 + i % 3, i),
            "id": str(i),
            "string": 3,
            "fret": 7 + i % 3,
            "bend_points": [],
            "slide_out": 0,
            "vibrato": 0,
        }
        g["members"] = [g.copy()]
        groups.append(g)
    monkeypatch.setattr(alignment, "draft_groups", lambda *args: groups)
    observations = [
        {
            **obs(g["base_midi"] - 2, i * 500000),
            "id": str(i),
            "spread_cents": 1,
            "frames": 30,
            "alternatives": [],
        }
        for i, g in enumerate(groups)
    ]
    result = alignment.compare_draft(
        {
            "anchors": [],
            "selected_track": 0,
            "fret_count": 24,
            "score": {"tracks": [{"index": 0, "tuning": [43, 38, 33, 28], "capo": 0}], "diagnostics": []},
        },
        {"observations": observations, "frames": []},
        AudioConfig(),
        0,
        5000000,
        Event(),
    )
    pitches = [p for p in result["proposals"] if p["kind"] == "pitch"]
    assert pitches and all(not p["actionable"] for p in pitches)
    assert any("смещены" in warning for warning in result["warnings"])


def measured(time, midi, strength=1.1):
    return {
        **obs(midi, time),
        "id": f"sound-{time}",
        "offset_us": time + 160_000,
        "onset_strength": strength,
        "spread_cents": 4,
        "frames": 16,
        "alternatives": [midi],
    }


def compare_gap(monkeypatch, notes, observations, *, quiet=None, mode="order", locked=False):
    groups = [
        {
            **group(midi, i),
            "id": f"note-{i}",
            "string": 1,
            "fret": 0,
            "bend_points": [],
            "slide_out": 0,
            "vibrato": 0,
        }
        for i, midi in enumerate(notes)
    ]
    if locked:
        groups[1]["locked_fields"] = ["pitch"]
    for g in groups:
        g["members"] = [g.copy()]
    monkeypatch.setattr(alignment, "draft_groups", lambda *args: groups)
    state = {
        "anchors": [],
        "selected_track": 0,
        "fret_count": 24,
        "score": {"tracks": [{"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": 0}], "diagnostics": []},
    }
    frames = [
        {"time_us": t, "rms": 0 if quiet and quiet[0] <= t < quiet[1] else 0.1, "midi": None}
        for t in range(0, 2_000_000, 10_000)
    ]
    result = alignment.compare_draft(
        state,
        {"observations": observations, "frames": frames},
        AudioConfig(alignment=mode),
        0,
        2_000_000,
        Event(),
    )
    return result


@pytest.mark.parametrize("mode", ["order", "rhythm"])
def test_repeated_attack_remains_before_next_note_instead_of_merging(monkeypatch, mode):
    observations = [measured(t, m) for t, m in [(0, 64), (500_000, 67), (620_000, 67), (1_000_000, 69)]]
    result = compare_gap(monkeypatch, [64, 67, 69], observations, mode=mode)
    gaps = [p for p in result["proposals"] if p["kind"] == "extra_audio"]
    assert len(gaps) == 1
    assert gaps[0]["gap"]["status"] == "possible_missing_draft"
    assert "повтор" in gaps[0]["reason"]
    assert gaps[0]["alternatives"] and not gaps[0]["actionable"]
    assert all(len(m["observation_ids"]) == 1 for m in result["matches"])
    assert result["matches"][-1]["observation_ids"] == ["sound-1000000"]
    assert result["alignment"]["mode"] == mode


def test_weak_repeated_fragment_stays_in_the_original_note():
    observations = [
        measured(0, 64),
        measured(500_000, 67),
        measured(620_000, 67, 0.08),
        measured(1_000_000, 69),
    ]
    groups = [group(midi, i) for i, midi in enumerate([64, 67, 69])]
    path, _ = align_sequence(groups, observations, {"anchors": []}, AudioConfig(), Event())
    assert path == [(0, [0]), (1, [1, 2]), (2, [3])]


@pytest.mark.parametrize(
    "quiet,locked,expected",
    [
        ((630_000, 850_000), False, "possible_extra_draft"),
        ((630_000, 850_000), True, "protected_draft"),
        (None, False, "uncertain_draft"),
    ],
)
@pytest.mark.parametrize("mode", ["order", "rhythm"])
def test_draft_gap_requires_a_quiet_local_window(monkeypatch, quiet, locked, expected, mode):
    result = compare_gap(
        monkeypatch,
        [64, 67, 69],
        [measured(180_000, 64), measured(1_180_000, 69)],
        quiet=quiet,
        locked=locked,
        mode=mode,
    )
    gap = next(p for p in result["proposals"] if p["kind"] == "unmatched")
    assert gap["gap"]["status"] == expected
    assert gap["time_us"] == 680_000
    assert gap["before"]["onset_us"] == 500_000
    assert not gap["actionable"] and gap["alternatives"] == []


def test_tail_and_out_of_phrase_attacks_are_not_missing_notes(monkeypatch):
    observations = [
        measured(0, 64),
        measured(240_000, 40, 0.08),
        measured(500_000, 67),
        measured(1_000_000, 69),
        measured(1_500_000, 69),
    ]
    observations[1]["periodicity"] = 0.8
    result = compare_gap(monkeypatch, [64, 67, 69], observations)
    extras = {
        p["observation_ids"][0]: p["gap"]["status"] for p in result["proposals"] if p["kind"] == "extra_audio"
    }
    assert extras == {"sound-240000": "uncertain_audio", "sound-1500000": "outside_alignment"}


def test_order_checks_an_internal_omission_when_a_near_pitch_can_shift_the_phrase(monkeypatch):
    observations = [
        measured(t, m) for t, m in [(0, 64), (200_000, 65), (500_000, 66), (1_000_000, 68), (1_500_000, 70)]
    ]
    result = compare_gap(monkeypatch, [64, 66, 68, 70], observations)
    gap = next(p for p in result["proposals"] if p.get("gap", {}).get("status") == "possible_missing_draft")
    assert gap["observation_ids"] == ["sound-200000"]
    assert [m["observation_ids"][0] for m in result["matches"]] == [
        "sound-0",
        "sound-500000",
        "sound-1000000",
        "sound-1500000",
    ]
