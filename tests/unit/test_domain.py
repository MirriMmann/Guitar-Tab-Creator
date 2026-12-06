from fractions import Fraction

import pytest

from tab_refiner.domain import NotePatch, Rational, beat_to_time_us, validate_anchors


def anchor(beat, time):
    return {"beat": {"num": beat, "den": 1}, "time_us": time}


def test_rational_and_piecewise_tempo_keep_musical_time_separate():
    assert Rational(num=1, den=3).value() == Fraction(1, 3)
    tempo = [{"beat": 0, "bpm": 120}, {"beat": 4, "bpm": 60}]
    assert beat_to_time_us(6, [], tempo) == 4_000_000
    assert beat_to_time_us(6, [anchor(4, 3_000_000)], tempo) == 5_000_000


def test_two_anchors_and_extrapolation_support_wrong_draft_tempo():
    anchors = validate_anchors([anchor(4, 4_000_000), anchor(0, 1_000_000)])
    assert beat_to_time_us(2, anchors, []) == 2_500_000
    assert beat_to_time_us(6, anchors, []) == 5_500_000
    assert beat_to_time_us(-1, anchors, []) == 250_000


@pytest.mark.parametrize("anchors", [[anchor(0, 1), anchor(0, 2)], [anchor(0, 2), anchor(1, 1)]])
def test_conflicting_anchors_are_rejected(anchors):
    with pytest.raises(ValueError, match="противоречат"):
        validate_anchors(anchors)


def test_unknown_open_string_bad_time_and_nonmonotone_bend_are_not_confused():
    assert NotePatch(fret=0).fret == 0
    with pytest.raises(ValueError):
        NotePatch(string=0)
    with pytest.raises(ValueError):
        NotePatch(onset_us=20, offset_us=10)
    with pytest.raises(ValueError):
        NotePatch(bend_points=[{"position": 0.5, "cents": 200}, {"position": 0.0, "cents": 0}])
