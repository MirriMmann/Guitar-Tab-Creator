import base64

import pytest

from tab_refiner.gp import import_gp
from tab_refiner.phrase_preview import phrase_preview
from tab_refiner.phrase_review import PhraseChoice


def preview(notes, bpm=None):
    return phrase_preview(
        {"status": "provisional", "notes": notes, "excluded": []},
        {"tuning": [63, 58, 54, 49, 44, 39], "capo": 0},
        24,
        bpm,
    )


def note(identity, onset, end, midi, string, fret):
    return {
        "observation_id": identity,
        "onset_us": onset,
        "offset_us": end,
        "midi": midi,
        "string": string,
        "fret": fret,
    }


def test_preview_preserves_alternative_fingering_timing_rests_and_durations():
    result = preview(
        [
            note("a", 301_000_000, 301_500_000, 63, 2, 5),
            note("b", 302_000_000, 302_250_000, 63, 1, 0),
        ],
        bpm=120,
    )
    score = import_gp(base64.b64decode(result["gp_base64"]))
    assert not score["diagnostics"]
    assert score["bar_count"] == 1
    assert [
        (n["string"], n["fret"], n["beat_position"], n["duration_beats"], n["tie"]) for n in score["events"]
    ] == [
        (2, 5, {"num": 0, "den": 1}, {"num": 1, "den": 1}, False),
        (1, 0, {"num": 2, "den": 1}, {"num": 1, "den": 2}, False),
    ]
    assert [p["time_us"] for p in result["anchors"]] == [301_000_000, 302_000_000, 302_250_000]
    assert list(result["addresses"].values()) == [301_000_000, 302_000_000]


def test_preview_reports_tempo_fallback_and_refuses_unrepresentable_attacks():
    result = preview([note("a", 200_000, 450_000, 63, 1, 0)])
    assert (result["bpm"], result["tempo_source"]) == (120, "fallback")
    with pytest.raises(ValueError, match="не вмещает все атаки"):
        preview([note("a", 200_000, 240_000, 63, 1, 0), note("b", 210_000, 240_000, 64, 1, 1)], bpm=120)


def test_review_updates_only_chosen_pitch_and_preserves_clock():
    first = note("obs-0", 200_000, 450_000, 75, 1, 12)
    option = {"midi": 63, "string": 1, "fret": 0}
    first["review"] = {"reasons": ["pitch"], "alternatives": [option]}
    second = note("obs-1", 700_000, 950_000, 63, 1, 0)
    phrase = {
        "status": "provisional",
        "notes": [first, second],
        "excluded": [
            {"observation_id": "obs-2", "onset_us": 1_200_000, "reason": "unconfirmed_attack"},
            {"observation_id": "obs-3", "onset_us": 1_700_000, "offset_us": 1_900_000, "reason": "unknown"},
        ],
    }
    track = {"tuning": [63, 58, 54, 49, 44, 39], "capo": 0}
    original = phrase_preview(phrase, track, 24)
    choice = PhraseChoice(observation_id="obs-0", **option)
    corrected = phrase_preview(phrase, track, 24, choices=[choice])
    assert original["anchors"] == corrected["anchors"]
    assert original["review_points"] == corrected["review_points"]
    assert [p["observation_id"] for p in corrected["review_points"]] == ["obs-0", "obs-3"]
    score = import_gp(base64.b64decode(corrected["gp_base64"]))
    assert [(e["base_midi"], e["string"], e["fret"]) for e in score["events"]] == [(63, 1, 0), (63, 1, 0)]
    assert first["fret"] == 12
    with pytest.raises(ValueError, match="Вариант больше не доступен"):
        phrase_preview(phrase, track, 24, choices=[choice, choice])
    forged = choice.model_copy(update={"observation_id": "obs-1"})
    with pytest.raises(ValueError, match="Вариант больше не доступен"):
        phrase_preview(phrase, track, 24, choices=[forged])


def test_simultaneous_notes_and_recovered_string_survive_gp_roundtrip():
    track = {"tuning": [63, 58, 54, 49, 44, 39], "capo": 0}
    phrase = {
        "status": "provisional",
        "recognition": "polyphonic",
        "notes": [
            {**note("obs-0", 200_000, 700_000, 75, 1, 12), "attack_group": "a"},
            {**note("obs-1", 200_000, 450_000, 70, 2, 12), "attack_group": "a"},
            {**note("obs-2", 700_000, 950_000, 63, 1, 0), "attack_group": "b"},
        ],
        "excluded": [
            {
                "observation_id": "obs-3",
                "onset_us": 200_000,
                "offset_us": 450_000,
                "attack_group": "a",
                "reason": "unknown",
                "alternatives": [{"midi": 66, "string": 3, "fret": 12}],
            }
        ],
    }
    chosen = PhraseChoice(observation_id="obs-3", midi=66, string=3, fret=12)
    result = phrase_preview(phrase, track, 24, 120, choices=[chosen])
    score = import_gp(base64.b64decode(result["gp_base64"]))
    initial = [
        (n["base_midi"], n["string"], n["fret"]) for n in score["events"] if n["beat_position"]["num"] == 0
    ]
    assert set(initial) == {(75, 1, 12), (70, 2, 12), (66, 3, 12)}
    assert len(result["anchors"]) == 3 and result["note_count"] == 4
    attack_times = [values["onset_us"] for values in result["event_timing"].values()]
    assert attack_times.count(200_000) == 3
