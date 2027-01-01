"""Isolated-note spectral features and conservative equal-pitch comparisons for #20."""

from dataclasses import dataclass
from math import log2

import numpy as np

from benchmarks.atlas.spectra import fit_costs, normalized

RATE = 44100
FFT = 16384
PARTIALS = np.arange(1, 13)
BINS = np.arange(0, 9000, 4)


@dataclass(frozen=True)
class Tone:
    stiffness: float
    power: np.ndarray
    decay: np.ndarray
    spectrum: np.ndarray


def partials(window, fundamental):
    """Parabolic peak interpolation, returning frequency and relative magnitude."""
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window)), FFT))
    if spectrum.max() < 1e-7:
        return None
    spectrum /= spectrum.max()
    peaks = np.flatnonzero((spectrum[1:-1] > spectrum[:-2]) & (spectrum[1:-1] >= spectrum[2:])) + 1
    peaks = peaks[spectrum[peaks] > 0.022]
    if len(peaks) < 4:
        return None
    hz = peaks * RATE / FFT
    # Permit tuning drift but keep search bands disjoint at high partials.
    targets = fundamental * PARTIALS
    distance = np.abs(hz[:, None] - targets)
    strengths = np.where(distance < np.minimum(fundamental * 0.33, targets * 0.04), spectrum[peaks, None], 0)
    selected = peaks[strengths.argmax(axis=0)]
    left, center, right = np.log(
        np.maximum(1e-12, spectrum[np.array([selected - 1, selected, selected + 1])])
    )
    delta = 0.5 * (left - right) / (left - 2 * center + right)
    frequency = (selected + delta) * RATE / FFT
    amplitude = strengths.max(axis=0)
    # Strong energy outside the fitted series suggests another source.
    band = hz < fundamental * (PARTIALS[-1] + 0.5)
    residual = np.abs(hz[band, None] - frequency[amplitude > 0]) > 1.6 * RATE / len(window)
    if np.sum(spectrum[peaks[band][residual.all(axis=1)]] ** 2) > 0.23 * np.sum(spectrum[peaks[band]] ** 2):
        return None
    return frequency, amplitude


def measure(samples, midi):
    """Input is the isolated onset-to-release mono PCM at 44.1 kHz."""
    fundamental = 440 * 2 ** ((midi - 69) / 12)
    x = np.asarray(samples[round(0.025 * RATE) : round(0.425 * RATE)], dtype=float)
    length = round(max(0.085, 7 / fundamental) * RATE)
    if len(x) < length + round(0.075 * RATE):
        return None, "short"
    peak = np.max(np.abs(x))
    if not np.isfinite(peak) or np.std(x) < 0.0003:
        return None, "quiet"
    if np.mean(np.abs(x) > 0.985) > 0.001 or np.mean(np.abs(x) > 0.98 * peak) > 0.07:
        return None, "overload"
    # Keep the third window off the release and the next attack.
    starts = np.linspace(0, min(round(0.085 * RATE), len(x) - length), 3, dtype=int)
    frames = [partials(x[i : i + length], fundamental) for i in starts]
    if any(frame is None for frame in frames):
        return None, "mixed"
    frequencies, levels = map(np.array, zip(*frames, strict=True))
    valid = np.all(levels > 0, axis=0)
    orders = PARTIALS[valid]
    if len(orders) < 4 or orders[0] > 2 or orders[-1] < 5:
        return None, "few_partials"
    # (f_k/k)^2 = f0^2 * (1 + B*k^2). Fit the tuning offset separately.
    values = (frequencies[:, valid] / orders) ** 2
    design = np.column_stack((np.ones(len(orders)), orders**2))
    offset, slope = np.linalg.lstsq(design, values.T, rcond=None)[0]
    if np.any(offset <= 0):
        return None, "unstable"
    tuning = 600 * np.log2(offset / fundamental**2)
    if np.ptp(tuning) > 15 or np.max(np.abs(tuning)) > 45:
        return None, "pitch_motion"
    beta = slope / offset
    fitted = (design @ np.stack([offset, slope])).T
    if (
        np.any(fitted <= 0)
        or np.max(np.abs(600 * np.log2(values / fitted))) > 14
        or np.ptp(beta) > 0.00018
        or not 0 < np.median(beta) < 0.0015
    ):
        return None, "unstable"
    amplitudes = np.where(valid, np.median(levels, axis=0), 0)
    # Relative decay removes the unknown recording gain and overall envelope.
    decay = np.zeros(len(PARTIALS))
    decay[valid] = 20 * np.log10(levels[-1, valid] / levels[0, valid]) * RATE / (starts[-1] - starts[0])
    decay[valid] -= np.median(decay[valid])
    # Register to nominal pitch before the Atlas fret interpolation.
    centers = np.median(frequencies[:, valid] / np.sqrt(offset[:, None]), axis=0) * fundamental
    bank = np.exp(-0.5 * ((BINS[:, None] - centers) / 6) ** 2)
    spectral = normalized((bank * amplitudes[valid]).sum(axis=1))
    if spectral is None:
        return None, "few_partials"
    return Tone(float(np.median(beta)), normalized(amplitudes**2), decay, spectral), None


def similarity(a, b, semitones):
    """Relative stiffness should follow fret distance on one string."""
    shared = (a.power > 0) & (b.power > 0)
    if shared.sum() < 4:
        return None
    stiffness = abs(log2(b.stiffness / a.stiffness) - semitones / 6)
    power = np.linalg.norm(a.power - b.power)
    decay = np.median(np.abs(a.decay[shared] - b.decay[shared]))
    return float(np.exp(-0.65 * stiffness - power - decay / 60))


def calibrated(tone, positions, profile, permuted=False):
    """Compare every playable position. Never let missing data eliminate a string."""
    if not profile or len(positions) < 2:
        return {}
    distances = []
    for string, fret in positions:
        anchors = [k for k in profile if k[0] == string and (k[1] == 0) == (fret == 0)]
        if not anchors:
            return {}
        anchor = min(anchors, key=lambda k: (abs(k[1] - fret), k[1]))
        delta = fret - anchor[1]
        match = similarity(profile[anchor], tone, delta)
        if abs(delta) > 5 or match is None:
            return {}
        distances.append(1 - match)
    # Separate open and stopped anchors during interpolation, too.
    allowed = {s: bool(f) for s, f in positions}
    bank = {
        k: t.spectrum
        for k, t in profile.items()
        if allowed.get(k[0]) == bool(k[1]) and abs(k[1] - dict(positions)[k[0]]) <= 5
    }
    residual = fit_costs(tone.spectrum, bank, [positions])
    if not residual:
        return {}
    cost = np.array([residual[0][pos] for pos in positions]) * 0.5 + np.array(distances) * 0.5
    if np.min(cost) > 0.42 or np.partition(cost, 1)[1] - np.min(cost) < 0.12:
        return {}
    if permuted:
        cost = np.roll(cost, 1)
    return {pos: float(0.05 * (cost.max() - value)) for pos, value in zip(positions, cost, strict=True)}
