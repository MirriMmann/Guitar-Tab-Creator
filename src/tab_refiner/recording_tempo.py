"""Provisional metrical grid inferred from recorded monophonic attacks."""

import numpy as np


def estimate_grid(onsets):
    times = np.array(sorted(set(onsets)), dtype=float)
    gaps = np.diff(times)
    gaps = gaps[(gaps >= 100_000) & (gaps <= 2_000_000)]
    if len(gaps) < 2:
        raise ValueError("Для оценки темпа нужны хотя бы три раздельные атаки. Укажите BPM вручную.")
    typical = float(np.quantile(gaps, 0.35))
    regular = gaps[(gaps >= typical * 0.8) & (gaps <= typical * 1.2)]
    pulse = float(np.median(regular)) if len(regular) else typical
    # Give the common interval an eighth-note interpretation. Half/double
    # time can describe the same attacks and remains an editorial choice.
    reference = 30_000_000 / pulse
    while reference < 40:
        reference *= 2
    while reference > 240:
        reference /= 2
    relative = times - times[0]

    def cost(bpm):
        ticks = relative * bpm / 15_000_000
        error = abs(ticks - np.round(ticks)) * 15_000_000 / bpm
        return float(np.median(error)) + abs(bpm - reference) * 2000

    rounded = round(reference)
    choices = range(max(40, rounded - 6), min(240, rounded + 6) + 1)
    bpm = min(choices, key=cost)
    return bpm, int(times[0])
