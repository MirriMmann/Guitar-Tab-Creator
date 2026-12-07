import numpy as np
import pytest

from tab_refiner.techniques import measure_curve, notation_options


def frames(cents, base=64, step=10000):
    return [
        {"time_us": i * step, "midi": base + float(c) / 100, "periodicity": 0.99} for i, c in enumerate(cents)
    ]


@pytest.mark.parametrize("depth", [100, 200])
def test_bend_control_measures_cents_and_preserves_exact_samples(depth):
    contour = np.r_[np.zeros(15), np.linspace(0, depth, 45), np.full(25, depth)]
    measured = measure_curve(frames(contour), 64)
    assert measured["kind"] == "bend"
    assert abs(measured["depth_cents"] - depth) < 5
    assert len(measured["curve"]) == len(contour)
    choice = notation_options(measured)[1]
    assert choice["patch"]["bend_points"][-1]["cents"] == depth


def test_release_keeps_return_to_base_and_rounding_error():
    contour = np.r_[
        np.zeros(15), np.linspace(0, 175, 30), np.full(15, 175), np.linspace(175, 0, 30), np.zeros(10)
    ]
    measured = measure_curve(frames(contour), 64)
    assert measured["kind"] == "bend_release"
    choice = notation_options(measured)[1]
    assert choice["patch"]["bend_points"][-1]["cents"] == 0
    assert abs(choice["rounding_error_cents"]) == pytest.approx(25, abs=2)


def test_plain_pitch_noise_and_octave_jump_are_not_techniques():
    assert measure_curve(frames(np.zeros(80)), 64)["kind"] is None
    assert measure_curve(frames(np.r_[np.zeros(40), np.full(40, 1200)]), 64) is None
    bad = frames(np.linspace(0, 200, 80))
    for f in bad[:35]:
        f["midi"] = None
    assert measure_curve(bad, 64) is None


def test_vibrato_and_continuous_slide_have_separate_measurements():
    t = np.arange(120) / 100
    vibrato = measure_curve(frames(45 * np.sin(2 * np.pi * 6 * t)), 64)
    assert vibrato["kind"] == "vibrato"
    assert vibrato["frequency_hz"] == pytest.approx(6, abs=0.5)
    slide = measure_curve(frames(np.linspace(40, 260, 60)), 64)
    assert slide["kind"] == "slide"
    assert slide["depth_cents"] > 170
