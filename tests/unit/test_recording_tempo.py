import pytest

from tab_refiner.recording_tempo import estimate_grid, recording_meter, tempo_options


def test_estimate_grid_keeps_leading_silence_on_recording_clock():
    origin = 1_875_000
    beats = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 14]
    assert estimate_grid([origin + beat * 312_500 for beat in beats]) == (96, origin)


def test_estimate_grid_requires_repeated_attacks():
    with pytest.raises(ValueError, match="BPM"):
        estimate_grid([400_000, 800_000])


@pytest.mark.parametrize("meter,length,phase", [("3/4", 6, 2), ("6/8", 6, 1), ("4/4", 8, 0)])
def test_meter_and_pickup_need_repeated_measured_accents(meter, length, phase):
    times = [1_700_000 + i * 250_000 for i in range(phase + 4 * length)]
    accents = [
        {
            "onset_us": t,
            "level": 1.0
            if (i - phase) % length == 0
            else 0.55
            if ((i - phase) % length == 3 if meter == "6/8" else (i - phase) % 2 == 0)
            else 0.25,
        }
        for i, t in enumerate(times)
    ]
    assert tempo_options(times)["bpm"] == 120
    choice = recording_meter(times, 120, accents)
    assert (choice["meter"], choice["pickup_eighths"], choice["meter_source"]) == (meter, phase, "estimated")
    no_accents = recording_meter(times, 120, [{"onset_us": t, "level": 1.0} for t in times])
    assert (no_accents["meter"], no_accents["pickup_eighths"], no_accents["meter_source"]) == (
        "4/4",
        0,
        "default",
    )
    with pytest.raises(ValueError, match="Затакт"):
        recording_meter(times, 120, meter="3/4", pickup_eighths=6)


def test_mixed_intervals_and_leading_silence_preserve_tempo_hypotheses():
    onset = 2_000_000
    times = [onset + tick * 125_000 for tick in (0, 2, 4, 5, 6, 8, 10, 16, 18, 20, 22)]
    result = tempo_options(times)
    assert result["bpm"] == 120 and result["origin_us"] == onset
    assert {60, 120, 240} <= {c["bpm"] for c in result["tempo_candidates"]}
    assert result["tempo_ambiguous"]
