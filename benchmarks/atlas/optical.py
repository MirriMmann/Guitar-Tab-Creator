"""Offline alias-mask control adapted from Ikymuco's alias_match_core (0759af1)."""

import numpy as np


def alias_frequency(f, fps):
    return abs((np.asarray(f, dtype=float) + fps / 2) % fps - fps / 2)


def alias_masks(pitches, hz, n, fps):
    """The independent frequency resolution is limited by actual window length."""
    f = 440 * 2 ** ((np.asarray(pitches, dtype=float) - 69) / 12)
    sigma = max(2.5, fps / n * 0.5)
    masks = np.zeros((len(f), len(hz)))
    for harmonic, weight in [(1, 0.6), (2, 0.25), (3, 0.15)]:
        alias = alias_frequency(harmonic * f, fps)
        band = np.exp(-0.5 * ((hz[None, :] - alias[:, None]) / sigma) ** 2)
        band[:, hz < 8] = 0
        band[alias < 8] = 0
        masks += weight * band / np.maximum(band.sum(axis=1, keepdims=True), 1e-12)
    return masks / np.maximum(masks.sum(axis=1, keepdims=True), 1e-12)


def vibration_control(pts_us, lanes, background, quiet, pitches):
    """Compare string and adjacent background motion for existing audio candidates.

    Input arrays have shape (windows, frames, strings), timestamps (windows, frames).
    Require a measured, nearly uniform cadence and independent quiet windows.
    Returns diagnostic evidence only, never a probability or a new note.
    """
    pts = np.asarray(pts_us, dtype=float)
    signal = np.asarray(lanes, dtype=float)
    bg = np.asarray(background, dtype=float)
    cal = np.asarray(quiet, dtype=bool)
    candidates = np.asarray(pitches, dtype=float)
    if (
        signal.ndim != 3
        or signal.shape != bg.shape
        or pts.shape != signal.shape[:2]
        or cal.shape != (len(signal),)
        or candidates.ndim != 1
        or not len(candidates)
        or np.any((candidates < 0) | (candidates > 127))
    ):
        raise ValueError("Incompatible motion windows or pitches")
    n = signal.shape[1]
    if (
        n < 12
        or not cal.any()
        or cal.all()
        or not all(np.isfinite(v).all() for v in (pts, signal, bg, candidates))
    ):
        return None
    gaps = np.diff(pts, axis=1)
    step = np.median(gaps)
    if step <= 0 or np.max(np.abs(gaps - step)) > 0.05 * step:
        return None
    fps = 1e6 / step
    hz = np.fft.rfftfreq(n, d=1 / fps)
    if not np.any(hz >= 8):
        return None
    masks = alias_masks(candidates, hz, n, fps)

    def energy(data):
        centered = data - data.mean(axis=1, keepdims=True)
        power = abs(np.fft.rfft(centered * np.hanning(n)[None, :, None], axis=1)) ** 2
        return np.swapaxes(power, 1, 2)

    def above_quiet(power):
        baseline = np.median(power[cal], axis=0)
        floor = max(1e-11, float(np.median(baseline)) * 0.05)
        return np.clip(np.log1p(np.maximum(power / (baseline + floor) - 1, 0)) / np.log(25), 0, 1)

    power = energy(signal)
    target = power @ masks.T
    average = power[..., hz >= 8].mean(axis=-1, keepdims=True)
    specificity = np.clip(target / (average + 1e-11) / 3, 0, 1)
    joint = above_quiet(target) * specificity
    reject = np.maximum(joint - above_quiet(energy(bg) @ masks.T), 0)
    return {"fps": float(fps), "matched": reject, "amplitude": above_quiet(average)}
