from threading import Event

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
    import tab_refiner.alignment as module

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
    monkeypatch.setattr(module, "draft_groups", lambda *args: groups)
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
    result = module.compare_draft(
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
