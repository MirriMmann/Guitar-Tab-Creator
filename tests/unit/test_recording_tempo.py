import pytest

from tab_refiner.recording_tempo import estimate_grid


def test_estimate_grid_keeps_leading_silence_on_recording_clock():
    origin = 1_875_000
    beats = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 14]
    assert estimate_grid([origin + beat * 312_500 for beat in beats]) == (96, origin)


def test_estimate_grid_requires_repeated_attacks():
    with pytest.raises(ValueError, match="BPM"):
        estimate_grid([400_000, 800_000])
