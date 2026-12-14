import base64

import pytest

from tab_refiner.gp import import_gp
from tab_refiner.phrase_preview import phrase_preview


def preview(notes, bpm=None):
    return phrase_preview(
        {"status": "provisional", "notes": notes, "excluded": []},
        {"tuning": [63, 58, 54, 49, 44, 39], "capo": 0},
        24,
        bpm,
    )


def note(identity, onset, end, midi, string, fret):
    return {"observation_id": identity, "onset_us": onset, "offset_us": end, "midi": midi, "string": string, "fret": fret}


def test_preview_preserves_alternative_fingering_timing_rests_and_durations():
    result = preview([
        note("a", 301_000_000, 301_500_000, 63, 2, 5),
        note("b", 302_000_000, 302_250_000, 63, 1, 0),
    ], bpm=120)
    score = import_gp(base64.b64decode(result["gp_base64"]))
    assert not score["diagnostics"]
    assert score["bar_count"] == 1
    assert [
        (n["string"], n["fret"], n["beat_position"], n["duration_beats"], n["tie"])
        for n in score["events"]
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
