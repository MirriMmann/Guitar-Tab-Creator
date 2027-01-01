from copy import deepcopy
from threading import Event

import numpy as np
import pytest

from tab_refiner.fusion import (
    AnalysisConfig,
    automatic_event_evidence,
    candidate_states,
    foreground_range,
    measured_pitch_costs,
    phrase_note_review,
    range_evidence,
    rank_existing_choices,
    recording_phrase,
    rectify_neck,
    save_hand_range,
    search_paths,
    transition,
)
from tab_refiner.media import Cancelled


def example(capo=0):
    state = {
        "selected_track": 0,
        "fret_count": 24,
        "score": {"tracks": [{"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": capo}]},
        "assets": [
            {
                "id": "video",
                "status": "ready",
                "has_video": True,
                "duration_us": 1000000,
                "offset_us": 100000,
                "scale": 0.5,
            }
        ],
    }
    group = {"base_midi": 72, "string": 1, "fret": 8 - capo, "locked_fields": []}
    group["members"] = [group.copy()]
    observation = {"midi": 72.0, "periodicity": 0.99, "alternatives": [{"midi": 71.0}]}
    return state, group, observation


def tracking():
    return {
        "asset_id": "video",
        "calibrations": [{"id": "key", "frets": [{"fret": f, "role": "fit"} for f in (0, 24)]}],
        "frames": [
            {
                "time_us": t,
                "valid_until_us": t + 100000,
                "valid": True,
                "matrix": np.eye(3).tolist(),
                "calibration_id": "key",
            }
            for t in range(100000, 600000, 100000)
        ],
    }


def mark(state, lo=12, hi=16):
    return save_hand_range(
        state,
        {
            "asset_id": "video",
            "track": 0,
            "start_pts_us": 0,
            "end_pts_us": 1000000,
            "min_fret": lo,
            "max_fret": hi,
        },
    )


def test_hand_ranges_validate_bounds_overlaps_and_source_identity():
    state, _, _ = example()
    mark(state)
    with pytest.raises(ValueError, match="перекрываться"):
        mark(state)
    bad = deepcopy(state["vision"]["hand_ranges"][0])
    bad["max_fret"] = 30
    with pytest.raises(ValueError):
        save_hand_range(state, bad)
    with pytest.raises(ValueError):
        AnalysisConfig(fusion="manual")
    save_hand_range(state, {"remove_id": state["vision"]["hand_ranges"][0]["id"]})
    assert not state["vision"]["hand_ranges"]


def test_pts_time_transform_and_continuous_geometry_are_required():
    state, _, _ = example()
    mark(state)
    t = tracking()
    assert range_evidence(state, t, 150000, 590000)["weight"] == 1
    assert range_evidence(state, t, 0, 200000)["weight"] == 0
    assert range_evidence(state, t, 550000, 650000)["weight"] == 0
    t["frames"][2].update(valid=False, matrix=None)
    assert range_evidence(state, t, 150000, 450000)["weight"] == 0
    t = tracking()
    t["calibrations"][0]["frets"][-1]["fret"] = 10
    assert range_evidence(state, t, 150000, 450000)["weight"] == 0


def test_multiple_marks_inside_one_note_are_unknown():
    state, _, _ = example()
    save_hand_range(
        state,
        {
            "asset_id": "video",
            "track": 0,
            "start_pts_us": 0,
            "end_pts_us": 500000,
            "min_fret": 2,
            "max_fret": 5,
        },
    )
    save_hand_range(
        state,
        {
            "asset_id": "video",
            "track": 0,
            "start_pts_us": 500000,
            "end_pts_us": 1000000,
            "min_fret": 12,
            "max_fret": 15,
        },
    )
    assert range_evidence(state, tracking(), 200000, 450000)["weight"] == 0


def test_physical_capo_open_strings_and_tied_member_locks():
    state, group, obs = example(capo=2)
    visual = {"weight": 1.0, "min_fret": 12, "max_fret": 16}
    choices = candidate_states(state, group, obs, visual)
    assert next(c for c in choices if c.get("string") == 2 and c.get("midi") == 72)["physical_fret"] == 13
    group["members"].append({**group["members"][0], "locked_fields": ["string", "fret"]})
    choices = candidate_states(state, group, obs, visual)
    assert all(c["kind"] != "note" or (c["string"], c["fret"]) == (1, 6) for c in choices)
    obs["midi"] = 66.0
    group["members"] = [{**group["members"][0], "locked_fields": []}]
    choices = candidate_states(state, group, obs, visual)
    assert (
        next(c for c in choices if c.get("string") == 1 and c.get("midi") == 66)["components"]["visual"] == 0
    )


def test_beam_preserves_alternatives_unknown_and_soft_large_jumps():
    state, group, obs = example()
    candidates = candidate_states(state, group, obs, {"weight": 1.0, "min_fret": 12, "max_fret": 16})
    segments = [{"onset_us": t, "candidates": candidates} for t in (0, 500000, 1000000)]
    paths = search_paths(segments, Event())
    assert len(paths) == 3 and all(len(p["steps"]) == 3 for p in paths)
    best = candidates[paths[0]["steps"][0]["candidate_index"]]
    assert (best["string"], best["fret"]) == (2, 13)
    assert {c["kind"] for c in candidates} == {"note", "unknown", "noise"}
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        search_paths(segments, cancel)


def test_motion_is_experimental_unknown_at_rest_and_not_contact():
    rng = np.random.default_rng(438)
    background = rng.integers(20, 130, (96, 512), dtype=np.uint8)
    assert foreground_range(background, background, 0, 24)["status"] == "unknown"
    current = background.copy()
    current[10:85, 220:300] = 220
    motion = foreground_range(background, current, 0, 24)
    assert motion["status"] == "experimental_motion" and motion["weight"] == 0
    assert motion["min_fret"] < motion["max_fret"]
    assert foreground_range(background, np.zeros_like(background), 0, 24)["weight"] == 0
    image = rectify_neck(background, np.eye(3), 0, 12)
    assert image.shape == (96, 512)


@pytest.mark.parametrize("tuning", [[43, 38, 33, 28], [43, 38, 33, 28, 23], [64, 59, 55, 50, 45, 40]])
def test_candidates_cover_every_instrument_string_and_physical_fret_limit(tuning):
    state, group, observation = example(capo=2)
    state["score"]["tracks"][0]["tuning"] = tuning
    observation["midi"] = min(tuning) + 7
    group.update(base_midi=min(tuning) + 7, string=len(tuning), fret=5)
    group["members"] = [group.copy()]
    candidates = candidate_states(state, group, observation, {"weight": 0.0})
    heard = [c for c in candidates if c["kind"] == "note" and c["midi"] == round(observation["midi"])]
    assert any(c["string"] == len(tuning) and c["fret"] == 5 for c in heard)
    assert all(1 <= c["string"] <= len(tuning) and c["fret"] + 2 <= 24 for c in heard)


def test_bounded_candidates_keep_at_least_one_pair_from_each_pitch_source():
    state, group, obs = example()
    group.update(base_midi=64, fret=0)
    group["members"] = [group.copy()]
    obs.update(midi=65.0, alternatives=[63, 62, 61])
    candidates = candidate_states(state, group, obs, {"weight": 0.0})
    assert len(candidates) <= 24
    assert {c["midi"] for c in candidates if c["kind"] == "note"} == {61, 62, 63, 64, 65}


def auto_sample(at, lo, hi, *, visible=True, key="one"):
    return {
        "time_us": at,
        "valid_until_us": at + 50_000,
        "calibration_id": key,
        "status": "visible_range" if visible else "unknown",
        "reason": "fixture",
        "min_fret": lo,
        "max_fret": hi,
        "contact": {"status": "unknown", "occluded_strings": []},
    }


def test_attack_window_keeps_position_when_hand_moves_during_sustain():
    frames = [auto_sample(t, 9, 12) if t < 150000 else auto_sample(t, 2, 5) for t in range(0, 400000, 50000)]
    ranged = automatic_event_evidence({"frames": frames}, [f["time_us"] for f in frames], 10000, 380000)
    assert ranged["window"] == "attack" and ranged["end_us"] == 130000
    assert (ranged["min_fret"], ranged["max_fret"]) == (9, 12)


@pytest.mark.parametrize("gap", ["loss", "key", "start"])
def test_attack_range_does_not_cross_missing_geometry_or_keys(gap):
    frames = [auto_sample(t, 9, 12) for t in range(0, 400000, 50000)]
    start = 0
    if gap == "loss":
        frames[1]["status"] = "unknown"
    elif gap == "key":
        frames[0]["calibration_id"] = "previous"
    else:
        start = -1
    assert not automatic_event_evidence({"frames": frames}, [f["time_us"] for f in frames], start, 250000)[
        "weight"
    ]


@pytest.mark.parametrize(
    "status, measured_lower, expected",
    [
        ("alternatives", True, (63, 1, 0)),
        ("strong_audio", True, (87, 1, 24)),
        ("alternatives", False, (87, 1, 24)),
    ],
)
def test_open_first_string_competes_with_24_only_with_acoustic_evidence(status, measured_lower, expected):
    state, group, obs = example()
    state["score"]["tracks"][0]["tuning"] = [63, 58, 54, 49, 44, 39]
    group.update(base_midi=75, fret=12)
    group["members"] = [group.copy()]
    obs.update(midi=87, alternatives=[63, 75])
    acoustic = [{"midi": 87, "periodicity": 0.99, "harmonic": 0.8, "score": 0.95}]
    if measured_lower:
        acoustic.append({"midi": 63, "periodicity": 0.97, "harmonic": 0.45, "score": 0.8})
    frames = [{"candidates": acoustic, "harmonic_midi": 63 if measured_lower else 87} for _ in range(12)]
    costs = measured_pitch_costs(state, group, obs, {"pitch_status": status}, frames)
    visible = {"weight": 0.5, "min_fret": 9, "max_fret": 13}
    choices = candidate_states(state, group, obs, visible, pitch_costs=costs)
    best = choices[
        search_paths([{"onset_us": 0, "candidates": choices}], Event())[0]["steps"][0]["candidate_index"]
    ]
    assert (best["midi"], best["string"], best["fret"]) == expected
    assert any(c.get("midi") == 75 for c in choices)


def test_open_string_does_not_imply_hand_travel_to_nut():
    opened = {"kind": "note", "string": 1, "fret": 0}
    fretted = {"kind": "note", "string": 1, "fret": 15}
    assert transition(fretted, opened, 100000) == 0
    assert transition(fretted, {**fretted, "fret": 2}, 100000) > 0


def test_path_ranks_existing_options_within_pitch_without_changing_gates():
    old = {"midi": 72, "string": 1, "fret": 8}
    chosen = {"midi": 72, "string": 2, "fret": 13}
    other = {"midi": 60, "string": 2, "fret": 1, "requires_pitch_confirmation": True}
    proposal = {
        "target_midi": 72,
        "actionable": False,
        "manual_reviewable": True,
        "alternatives": [old, other, chosen],
    }
    visuals = {"weight": 0.5, "min_fret": 8, "max_fret": 15, "conflict": False}
    rank_existing_choices(proposal, chosen, visuals, 0)
    assert proposal["alternatives"] == [chosen, old, other]
    rank_existing_choices(proposal, other, visuals, 0)
    assert proposal["target_midi"] == 72 and not proposal["actionable"] and proposal["manual_reviewable"]
    assert proposal["alternatives"][-1] == other


def test_possible_tip_is_small_same_height_bonus_and_ignores_ambiguous_contact():
    state, group, obs = example()
    possible = {
        "weight": 0.5,
        "min_fret": 8,
        "max_fret": 15,
        "window": "attack",
        "contact": {
            "status": "possible",
            "candidates": [{"string": 2, "physical_fret": 13}],
        },
    }
    costs = {72: 0.0, 71: 0.4}
    result = candidate_states(state, group, obs, possible, pitch_costs=costs)
    assert [(c["midi"], c["string"], c["fret"]) for c in result if c["components"].get("contact", 0) < 0] == [
        (72, 2, 13)
    ]
    possible["contact"]["candidates"].append({"string": 1, "physical_fret": 8})
    assert all(
        c["components"].get("contact", 0) == 0
        for c in candidate_states(state, group, obs, possible, pitch_costs=costs)
    )


def test_strong_primary_cannot_lose_to_close_open_alternative_outside_visual_range():
    state, group, obs = example()
    state["score"]["tracks"][0]["tuning"] = [63, 58, 54, 49, 44, 39]
    group.update(base_midi=63, fret=0)
    group["members"] = [group.copy()]
    obs.update(midi=64, alternatives=[63])
    frames = [
        {
            "harmonic_midi": 64,
            "candidates": [{"midi": 63, "periodicity": 0.97, "harmonic": 0.4, "score": 0.8}],
        }
        for _ in range(12)
    ]
    costs = measured_pitch_costs(state, group, obs, {"pitch_status": "strong_audio"}, frames)
    choices = candidate_states(
        state, group, obs, {"weight": 0.5, "min_fret": 23, "max_fret": 24}, pitch_costs=costs
    )
    assert choices[0]["midi"] == 64
    assert any(c.get("midi") == 63 and c.get("fret") == 0 for c in choices)


def test_approximate_automatic_region_has_a_one_fret_margin():
    state, group, obs = example()
    group.update(string=2, fret=13)
    group["members"] = [group.copy()]
    visual = {"source": "automatic_visible_range", "weight": 0.5, "min_fret": 8, "max_fret": 12}
    choices = candidate_states(state, group, obs, visual, pitch_costs={72: 0})
    chosen = choices[0]
    assert (chosen["string"], chosen["fret"]) == (2, 13)
    assert chosen["components"]["visual"] == 0
    manual = candidate_states(state, group, obs, {**visual, "source": "manual_range"}, pitch_costs={72: 0})
    assert next(c for c in manual if c.get("string") == 2 and c.get("fret") == 13)["components"]["visual"] > 0


def test_recording_phrase_uses_visible_position_for_an_attack_absent_from_draft():
    state, _, _ = example()
    state["score"]["events"] = []
    state["anchors"] = []
    attack = {
        "id": "attack",
        "onset_us": 50_000,
        "offset_us": 220_000,
        "midi": 69.0,
        "periodicity": 0.98,
        "spread_cents": 5,
        "frames": 15,
        "onset_strength": 1.0,
        "alternatives": [],
    }
    tail = {**attack, "id": "tail", "onset_us": 230_000, "offset_us": 320_000, "onset_strength": 0.1}
    features = {"observations": [attack, tail], "frames": []}
    comparison = {"matches": [], "alignment": {"mode": "order"}}
    args = (state, features, comparison, AnalysisConfig(), Event(), 0, 400_000)
    before = deepcopy((state, features, comparison))
    audio = recording_phrase(*args)
    video = recording_phrase(
        *args,
        fusion={
            "segments": [],
            "automatic_hand": {"frames": [auto_sample(t, 9, 11) for t in range(0, 250_000, 50_000)]},
        },
    )
    assert [(n["midi"], n["string"], n["fret"]) for n in audio["notes"]] == [(69, 1, 5)]
    assert [(n["midi"], n["string"], n["fret"]) for n in video["notes"]] == [(69, 2, 10)]
    assert video["notes"][0]["source_event_id"] is None
    assert video["excluded"] == [
        {"observation_id": "tail", "onset_us": 230_000, "reason": "unconfirmed_attack"}
    ]
    assert (state, features, comparison) == before


@pytest.mark.parametrize(
    "provenance",
    ["unreviewed", "imported", "audio_only", "reviewed", "edited", "accepted", "locked", "applied"],
)
def test_recording_phrase_drops_only_unreviewed_mp4_position_prior(provenance):
    state, _, _ = example()
    event = {
        "address": "current-address",
        "track": 0,
        "base_midi": 64,
        "string": 2,
        "fret": 5,
        "beat_position": {"num": 0, "den": 1},
        "duration_beats": {"num": 1, "den": 2},
        "tie_origin": None,
        "tie_destination": None,
        "slide_target": None,
    }
    original = {**event, "address": "original-address"}
    state["score"].update(events=[event], tempo=[{"beat": 0, "bpm": 120}])
    state.update(
        original_events=[original],
        event_ids={event["address"]: "note"},
        event_origins={"note": original["address"]},
        anchors=[],
        timing={},
        locks={},
    )
    if provenance != "imported":
        state["recording_publication"] = {
            "review": {"reviewed": ["attack"] if provenance == "reviewed" else []}
        }
    if provenance == "edited":
        original.update(string=1, fret=0)
    if provenance == "accepted":
        state["reviews"] = {
            "proposal": {"status": "accepted", "event_id": "note", "accepted_patch": {"string": 2, "fret": 5}}
        }
    if provenance == "locked":
        state["locks"] = {"note": ["pitch"]}
    if provenance == "applied":
        state["phrase_applications"] = [{"analysis_id": "applied"}]

    attack = {
        "id": "attack",
        "onset_us": 50_000,
        "offset_us": 220_000,
        "midi": 64.0,
        "periodicity": 0.98,
        "spread_cents": 5,
        "frames": 15,
        "onset_strength": 1.0,
        "alternatives": [],
    }
    features = {"observations": [attack], "frames": []}
    comparison = {
        "matches": [{"event_id": "note", "observation_ids": ["attack"], "pitch_status": "strong_audio"}],
        "alignment": {"mode": "order"},
    }
    video = {
        "segments": [],
        "automatic_hand": {"frames": [auto_sample(t, 0, 10) for t in range(0, 250_000, 50_000)]},
    }
    phrase = recording_phrase(
        state,
        features,
        comparison,
        AnalysisConfig(),
        Event(),
        0,
        300_000,
        fusion=None if provenance == "audio_only" else video,
    )
    (note,) = phrase["notes"]
    assert (note["midi"], note["onset_us"], note["offset_us"]) == (64, 50_000, 220_000)
    assert (note["string"], note["fret"]) == ((1, 0) if provenance == "unreviewed" else (2, 5))


@pytest.mark.parametrize("gap", [None, "geometry", "key", "hand"])
def test_partial_hand_keeps_only_recurrent_in_range_frets(gap):
    sample = {
        "status": "unknown",
        "handedness": "Left",
        "fret_candidates": [{"finger": "index", "physical_fret": 10}],
    }
    frames = [
        {**auto_sample(t, 5, 14, visible=False), "raw": dict(sample), "weight": 0.0}
        for t in (50_000, 100_000)
    ]
    if gap == "geometry":
        frames[1]["raw"] = {}
    elif gap == "key":
        frames[1]["calibration_id"] = "replacement"
    elif gap == "hand":
        frames[1]["raw"]["handedness"] = "Right"
    visual = automatic_event_evidence(
        {"detector": "mediapipe", "frames": frames}, [50_000, 100_000], 60_000, 280_000
    )
    assert visual["weight"] == 0
    if gap:
        assert "fret_proximity" not in visual
        return
    assert visual["fret_proximity"]["physical_frets"] == [10]
    state, group, obs = example()
    group.update(base_midi=69, string=None, fret=0, members=[])
    obs["midi"] = 69
    candidates = candidate_states(state, group, obs, visual, pitch_costs={69: 0.0})
    notes = [c for c in candidates if c["kind"] == "note"]
    assert all(c["components"]["visual"] == 0 for c in notes)
    assert [(c["string"], c["fret"]) for c in notes if c["components"]["fret_proximity"] < 0] == [(2, 10)]


def test_model_range_at_attack_does_not_cover_a_later_loss():
    frames = [
        {**auto_sample(50_000, 9, 12, visible=False), "raw": {"status": "candidate"}, "weight": 0.0},
        {**auto_sample(100_000, 9, 12), "weight": 0.5},
        {**auto_sample(150_000, 9, 12, visible=False), "weight": 0.0},
    ]
    visual = automatic_event_evidence(
        {"detector": "mediapipe", "frames": frames}, [50_000, 100_000, 150_000], 60_000, 230_000
    )
    assert visual["weight"] == 0.4
    assert visual["window"] == "attack" and visual["end_us"] == 150_000
    assert (visual["min_fret"], visual["max_fret"]) == (9, 12)


def test_open_review_card_offers_other_playable_positions_without_video():
    state, group, obs = example()
    candidates = candidate_states(state, group, obs, {"weight": 0}, pitch_costs={72: 0.0})
    chosen = candidates[0]
    segment = {
        "candidates": candidates,
        "primary_midi": 72,
        "attack_evidence": {"status": "ambiguous"},
    }
    review = phrase_note_review([segment], [chosen], 0)
    assert review["reasons"] == ["pitch"]
    assert {"midi": 72, "string": 2, "fret": 13} in review["alternatives"]
    segment["attack_evidence"]["status"] = "supported"
    assert phrase_note_review([segment], [chosen], 0) is None


def test_repeated_position_in_recording_path():
    state, _, _ = example()
    state["score"]["events"] = []
    state["anchors"] = []
    tuning = state["score"]["tracks"][0]["tuning"]
    tuning[:] = [43, 38, 33, 28]
    # Two string-crossing exercises. The middle pitch is also playable open.
    pitches = [tuning[1] + 13, tuning[0], tuning[2] + 13] * 2
    observations = [
        {
            "id": f"obs-{i}",
            "onset_us": i * 200000,
            "offset_us": i * 200000 + 180000,
            "midi": float(midi),
            "periodicity": 0.99,
            "spread_cents": 5,
            "frames": 15,
            "onset_strength": 1.0,
            "alternatives": [],
            "attack_evidence": {"status": "supported"},
        }
        for i, midi in enumerate(pitches)
    ]
    comparison = {"matches": [], "alignment": {"mode": "order"}}

    def run(repeats):
        return recording_phrase(
            state,
            {"observations": observations[: 3 * repeats], "frames": []},
            comparison,
            AnalysisConfig(),
            Event(),
            0,
            1200000,
            fusion={
                "segments": [],
                "automatic_hand": {"frames": [auto_sample(t, 10, 13) for t in range(0, 1200000, 50000)]},
            },
        )["notes"]

    single = run(1)
    both = run(2)
    assert single[1]["fret"] == 0
    assert [n["midi"] for n in both] == pitches
    assert [i for i, n in enumerate(both) if n.get("position_context")] == [1, 4]
    assert both[1]["fret"] == both[4]["fret"] == 10
