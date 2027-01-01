"""Independent spectral checks for dense audio with intermittent periodicity."""

from bisect import bisect_left, bisect_right

import numpy as np

from .audio import check_cancel

RATE = 22050
WINDOW = 2048
FFT_SIZE = 8192
HANN = np.hanning(WINDOW)
HARMONICS = np.arange(1, 7)


def fragmented(features, events):
    """Only revisit sustained passages where the single-pitch detector loses lock."""
    frames = features.get("frames", [])
    if not frames or len(events) < 2 * max(1, len(features["observations"])):
        return False
    levels = np.array([f["rms"] for f in frames])
    active = levels > max(0.001, np.percentile(levels, 98) * 0.08)
    valid = sum(f["midi"] is not None and on for f, on in zip(frames, active, strict=True))
    return bool(active.mean() >= 0.75 and valid < 0.70 * active.sum())


def spectra(pcm, start):
    # Two reference windows strictly before the attack, three during the note.
    centers = start + np.rint(RATE * np.array([-0.11, -0.055, 0.05, 0.08, 0.11])).astype(int)
    indices = centers[:, None] + np.arange(-WINDOW // 2, WINDOW // 2)
    valid = (indices >= 0) & (indices < len(pcm))
    windows = pcm[indices.clip(0, len(pcm) - 1)] * valid
    values = np.abs(np.fft.rfft(windows * HANN, n=FFT_SIZE))
    peaks = (values[:, 1:-1] > values[:, :-2]) & (values[:, 1:-1] >= values[:, 2:])
    return np.pad(values[:, 1:-1] * peaks, ((0, 0), (1, 1)))


def measure(peaks, midi):
    """Count persistent partials, excluding nearby shoulders and pre-existing sound."""
    bins = (440 * 2 ** ((midi - 69) / 12)) * HARMONICS * FFT_SIZE / RATE
    half_width = np.maximum(1.5, bins * 0.026)
    values = np.array(
        [
            peaks[:, max(1, int(np.ceil(b - width))) : int(b + width) + 1].max(axis=1, initial=0)
            for b, width in zip(bins, half_width, strict=True)
        ]
    )
    peak = max(float(peaks[2:].max()), 1e-8)
    level = np.median(values[:, 2:], axis=1) / peak
    rising = level >= 1.8 * (values[:, :2].max(axis=1) / peak + 0.015)
    present = level >= 0.08
    return level, present, rising & present


def mark_spectral_attacks(pcm, features, events, time_scale, pitch_scale, cancel):
    """Annotate fresh model events only. No change to YIN, raw profiles or saved scores."""
    if not fragmented(features, events) or not len(pcm):
        return
    observations = sorted(features["observations"], key=lambda o: o["onset_us"])
    times = [o["onset_us"] for o in observations]
    shift = 12 * np.log2(pitch_scale)
    for event in events:
        if cancel is not None:
            check_cancel(cancel)
        t = event["onset_us"]
        if event["onset_activation"] < 0.5 or event["activation"] < 0.3:
            continue
        start = round((t - features["start_us"]) * RATE / (time_scale * 1e6))
        if not 0 <= start < len(pcm):
            continue
        peaks = spectra(pcm, start)
        # A loud second/third partial alone should not override a measured
        # lower note when several *other* partials also fit that lower series.
        for obs in observations[bisect_left(times, t - 50_000) : bisect_right(times, t + 50_000)]:
            interval = event["midi"] - round(obs["midi"])
            if interval not in (12, 19) or obs["periodicity"] < 0.70:
                continue
            _, present, _ = measure(peaks, round(obs["midi"]) - shift)
            order = 2 if interval == 12 else 3
            if present[order - 1] and sum(present & (HARMONICS % order != 0)) >= 2:
                event.setdefault("lower_series", []).append(obs["id"])
        if event["offset_us"] - t < 120_000 * time_scale or event["activation"] < 0.33:
            continue
        level, present, rising = measure(peaks, event["source_midi"])
        if (
            level[0] >= 0.08
            and present.sum() >= 3
            and (rising.sum() >= 3 or (rising.sum() >= 2 and present.all()))
            and rising[:3].any()
            and present[2::2].any()
        ):
            # An upper-register model peak can also be part of a lower
            # series whose fundamental failed the model onset threshold.
            if competing_series(peaks, event["source_midi"]):
                continue
            event["spectral_attack"] = {
                "partials": int(present.sum()),
                "renewed": int(rising.sum()),
                "fundamental_peak": float(level[0]),
            }


def competing_series(peaks, midi):
    for order in (2, 3):
        lower = midi - 12 * np.log2(order)
        if lower < 21:
            continue
        level, present, rising = measure(peaks, lower)
        independent = HARMONICS % order != 0
        if level[0] >= 0.06 and sum(present & independent) >= 3 and sum(rising & independent) >= 2:
            return True
    return False
