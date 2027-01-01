from copy import deepcopy

import pytest

from tab_refiner.repeated_position import resolve_repetitions


def passage(capo=0):
    notes = []
    for i in range(6):
        string, fret = [(2, 11), (1, 0), (3, 12)][i % 3]
        midi = (64, 59, 55)[string - 1] + fret + capo
        notes.append(
            {
                "observation_id": f"obs-{i}",
                "onset_us": i * 200000,
                "offset_us": i * 200000 + 180000,
                "midi": midi,
                "string": string,
                "fret": fret,
                "visual": {
                    "source": "automatic_visible_range",
                    "window": "attack",
                    "weight": 0.5,
                    "min_fret": 9 + capo,
                    "max_fret": 13 + capo,
                },
                "cost_components": {"audio": 0.0, "draft": 0.12},
                "attack_evidence": {"status": "supported"},
                "alternatives": [{"midi": midi, "string": 3, "fret": 9, "cost": 0.12, "weak": 0.0}]
                if fret == 0
                else [],
            }
        )
    return notes


@pytest.mark.parametrize("capo", [0, 2])
def test_repeated_crossing_is_simultaneous_and_preserves_original(capo):
    notes = passage(capo)
    before = deepcopy(notes)
    new = resolve_repetitions(notes, capo=capo)
    assert notes == before
    assert [i for i, n in enumerate(new) if n != notes[i]] == [1, 4]
    for i in (1, 4):
        assert (new[i]["string"], new[i]["fret"]) == (3, 9)
        assert new[i]["alternatives"][0]["fret"] == 0
        assert new[i]["position_context"]["reason"] == "repeated_crossing"
        for field in ("onset_us", "offset_us", "midi", "observation_id", "cost_components"):
            assert new[i][field] == notes[i][field]
    assert resolve_repetitions(new, capo=capo) == new
    if capo:
        assert resolve_repetitions(notes) == notes


@pytest.mark.parametrize(
    "barrier",
    [
        "missing_repeat",
        "open_neighbour",
        "same_string",
        "same_open_string",
        "attack_group",
        "held",
        "gap",
        "no_view",
        "weak_view",
        "different_window",
        "crossing_shift",
        "pitch",
        "review",
        "uncertain",
        "motion",
        "imported",
        "moved_both",
        "unequal",
        "weak",
        "different_pitch",
        "too_far",
        "conflicting",
        "overlap",
    ],
)
def test_no_automatic_change_without_independent_support(barrier):
    notes = passage()
    left, n, right = notes[:3]
    option = n["alternatives"][0]
    if barrier == "missing_repeat":
        notes = notes[:3]
    elif barrier == "open_neighbour":
        right["fret"] = 0
    elif barrier == "same_string":
        left["string"] = right["string"]
    elif barrier == "same_open_string":
        n["string"] = left["string"]
    elif barrier == "attack_group":
        right["attack_group"] = "chord"
    elif barrier == "held":
        left["offset_us"] = n["onset_us"] + 1
    elif barrier == "gap":
        left.update(onset_us=-500000, offset_us=-400000)
    elif barrier == "no_view":
        right.pop("visual")
    elif barrier == "weak_view":
        n["visual"]["weight"] = 0
    elif barrier == "different_window":
        left["visual"]["window"] = "sustain"
    elif barrier == "crossing_shift":
        right["visual"]["min_fret"] = 10
    elif barrier == "pitch":
        n["pitch_disagreement"] = True
    elif barrier == "review":
        n["review"] = {"reasons": ["pitch"]}
    elif barrier == "uncertain":
        n["attack_evidence"]["status"] = "ambiguous"
    elif barrier == "motion":
        n["motion"] = [{"hits": 2}]
    elif barrier == "imported":
        n["source_event_id"] = "event"
        assert resolve_repetitions(notes, provisional={"obs-1"})[1]["fret"] == 9
    elif barrier == "moved_both":
        for j in (0, 2):
            notes[j]["midi"] += 1
            notes[j]["fret"] += 1
    elif barrier == "unequal":
        option["cost"] += 0.1
    elif barrier == "weak":
        option["weak"] = -0.06
    elif barrier == "different_pitch":
        option["midi"] += 1
    elif barrier == "too_far":
        option["fret"] = 6
        for x in notes:
            x["visual"]["min_fret"] = 6
    elif barrier == "conflicting":
        n["alternatives"].append(dict(option, string=2, fret=10))
    elif barrier == "overlap":
        left["offset_us"] = notes[4]["onset_us"] + 1
    before = deepcopy(notes)
    assert resolve_repetitions(notes) == before
