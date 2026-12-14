from copy import deepcopy
from threading import Event

import pytest

from tab_refiner import alignment
from tab_refiner.audio import AudioConfig
from tab_refiner.synchronization import activity_report, anchor_candidate, phrase_anchors, tempo_report


def exercise():
    groups, observations = [], []
    for i, midi in enumerate((60, 62, 64, 65)):
        g = {
            "id": str(i),
            "track": 0,
            "base_midi": midi,
            "beat_position": {"num": i, "den": 1},
            "onset_us": i * 500000,
            "offset_us": (i + 1) * 500000,
            "locked_fields": [],
        }
        g["members"] = [g.copy()]
        groups.append(g)
        observations.append(
            {
                "id": f"obs-{i}",
                "midi": midi,
                "onset_us": 1800000 + i * 500000,
                "offset_us": 2200000 + i * 500000,
                "periodicity": 0.99,
                "frames": 30,
            }
        )
    state = {
        "anchors": [],
        "timing": {},
        "selected_track": 0,
        "score": {"events": groups, "tempo": [{"beat": 0, "bpm": 120}], "diagnostics": []},
    }
    return state, groups, {"observations": observations, "frames": []}


def test_quiet_energy_is_separate_from_unknown_pitch_and_timeline_is_kept():
    features = {
        "frames": [
            {"time_us": i * 10000, "rms": 0 if i < 150 or i >= 250 else 0.1, "midi": None} for i in range(300)
        ],
        "step_us": 10000,
        "observations": [
            {
                "id": "first",
                "onset_us": 1500000,
                "offset_us": 2500000,
                "midi": 63,
                "periodicity": 0.99,
                "frames": 100,
            }
        ],
    }
    before = deepcopy(features)
    report = activity_report(features, 0, 3000000)
    assert report["quiet_intervals"] == [
        {"start_us": 0, "end_us": 1500000},
        {"start_us": 2500000, "end_us": 3000000},
    ]
    assert report["first_attack"]["onset_us"] == 1500000
    assert features == before
    features["observations"] = []
    assert activity_report(features, 0, 3000000)["quiet_duration_us"] == 2000000
    assert activity_report(features, 0, 3000000)["first_attack"] is None
    for frame in features["frames"]:
        frame["rms"] = 0
    assert activity_report(features, 0, 3000000)["quiet_duration_us"] == 3000000


def test_leading_quiet_uses_provisional_clock_without_rewriting_times(monkeypatch):
    state, groups, features = exercise()
    before = deepcopy((state, groups))
    monkeypatch.setattr(alignment, "draft_groups", lambda *args: groups)
    _, path, _, sync = alignment.alignment_context(
        state, features, AudioConfig(alignment="rhythm"), 0, 4000000, Event()
    )
    assert path == [(i, [i]) for i in range(4)]
    assert sync["effective_mode"] == "rhythm" and sync["provisional_clock_offset_us"] == 1800000
    assert (state, groups) == before


def test_bad_rhythm_fallback_is_explicit_and_other_track_does_not_trigger_it(monkeypatch):
    state, groups, features = exercise()
    monkeypatch.setattr(alignment, "draft_groups", lambda *args: groups)
    state["score"]["diagnostics"] = [{"track": 0, "type": "bar_duration", "message": "7.5 из 4"}]
    _, path, _, sync = alignment.alignment_context(
        state, features, AudioConfig(alignment="rhythm"), 0, 4000000, Event()
    )
    assert path == [(i, [i]) for i in range(4)]
    assert sync["effective_mode"] == "order" and "размерам" in sync["fallback_reason"]
    state["score"]["diagnostics"][0]["track"] = 1
    assert (
        alignment.alignment_context(state, features, AudioConfig(alignment="rhythm"), 0, 4000000, Event())[3][
            "effective_mode"
        ]
        == "rhythm"
    )


def test_continuation_keeps_its_first_attack_at_the_same_anchor():
    state, groups, _ = exercise()
    groups = groups[:2]
    state["anchors"] = [{"beat": {"num": 0, "den": 1}, "time_us": 0}]
    observations = [
        {"midi": midi, "onset_us": time, "offset_us": time + 400000, "periodicity": 0.99}
        for midi, time in ((60, 0), (60, 150000), (62, 500000))
    ]
    path, _ = alignment.align_sequence(groups, observations, state, AudioConfig(), Event())
    assert path == [(0, [0, 1]), (1, [2])]


def test_merge_cannot_cross_a_later_hard_anchor():
    state, groups, _ = exercise()
    groups = groups[:3]
    groups[1]["base_midi"], groups[2]["base_midi"] = 72, 80
    state["anchors"] = [{"beat": {"num": 1, "den": 1}, "time_us": 200000}]
    observations = [
        {"midi": midi, "onset_us": time, "offset_us": time + 400000, "periodicity": 0.99}
        for midi, time in ((60, 0), (60, 350000), (80, 500000))
    ]
    path, _ = alignment.align_sequence(groups, observations, state, AudioConfig(), Event())
    assert (0, [0]) in path and (2, [2]) in path
    assert all(1 not in indexes for index, indexes in path if index == 0)


def test_anchor_candidate_preserves_existing_anchors_locks_and_cropped_excerpt():
    state, groups, features = exercise()
    activity = activity_report(features, 0, 4000000)
    candidate = lambda: anchor_candidate(state, groups[0], activity, 0, 4000000, 100000)
    assert not candidate()["blocked"]
    state["anchors"] = [{"beat": {"num": 0, "den": 1}, "time_us": 0}]
    assert "уже есть" in candidate()["blocked"]
    state["anchors"] = [{"beat": {"num": 2, "den": 1}, "time_us": 1000000}]
    assert "противоречат" in candidate()["blocked"]
    state["anchors"] = []
    groups[0]["members"][0]["locked_fields"] = ["time"]
    assert "закреплено" in candidate()["blocked"]
    assert anchor_candidate(state, groups[1], activity, 0, 4000000, 100000) is None


def test_tempo_difference_is_diagnostic_and_variable_tempo_has_no_single_bpm():
    state, groups, features = exercise()
    for i, observation in enumerate(features["observations"]):
        observation["onset_us"] = 1800000 + i * 625000
    before = deepcopy(state)
    path = [(i, [i]) for i in range(4)]
    report = tempo_report(state, groups, features["observations"], path)
    assert report["duration_ratio"] == pytest.approx(1.25)
    assert report["recording_bpm"] == 96 and state == before
    state["score"]["tempo"].append({"beat": 2, "bpm": 140})
    assert tempo_report(state, groups, features["observations"], path)["recording_bpm"] is None


def test_phrase_clock_uses_the_full_recording_timeline_and_preserves_manual_sync():
    state, groups, features = exercise()
    observations = features["observations"]
    path = [(i, [i]) for i in range(len(groups))]
    anchors = phrase_anchors(state, groups, observations, path, 0, 4000000)
    assert len(anchors) == len(groups)
    assert [a["time_us"] for a in anchors] == [o["onset_us"] for o in observations]
    assert not phrase_anchors(state, groups, observations, [(0, [0, 1]), *path[1:]], 0, 4000000)
    state["anchors"] = anchors[:1]
    assert not phrase_anchors(state, groups, observations, path, 0, 4000000)
