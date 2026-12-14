from tab_refiner.fusion import phrase_note_review


def candidate(midi, string, fret, cost=0.0, visual=0.0):
    return {
        "kind": "note", "pitch_source": "audio", "midi": midi, "string": string, "fret": fret, "cost": cost,
        "components": {"visual": visual},
    }


def review(selected, *options, primary=75):
    segments = [{
        "onset_us": 300_000, "offset_us": 550_000, "primary_midi": primary, "candidates": [selected, *options],
    }]
    return phrase_note_review(segments, [selected], 0)


def test_playable_alternative_alone_does_not_require_review():
    assert review(candidate(75, 1, 12), candidate(75, 2, 17), candidate(63, 1, 0, cost=0.60)) is None


def test_competing_height_surfaces_one_choice_per_pitch():
    result = review(candidate(75, 1, 12), candidate(63, 1, 0, cost=0.4), candidate(63, 2, 5, cost=0.42))
    assert result == {"reasons": ["pitch"], "alternatives": [{"midi": 63, "string": 1, "fret": 0}]}


def test_visual_disagreement_surfaces_better_fitting_position():
    result = review(candidate(75, 1, 12, cost=0.2, visual=0.2), candidate(75, 2, 17, cost=0.18))
    assert result == {"reasons": ["hand_position"], "alternatives": [{"midi": 75, "string": 2, "fret": 17}]}
