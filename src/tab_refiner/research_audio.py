"""Research-only short-window YIN and harmonic candidate scoring."""

import numpy as np
from scipy import fft, signal

from .audio import (
    HOP,
    RATE,
    WINDOW,
    frequency_midi,
    harmonic_scores,
    segment_frames,
    smooth_path,
    yin_candidates,
)

ALGORITHM = "short-window-yin-r1"
SHORT_WINDOW = 2048


def short_window_frames(samples, config, baseline, *, harmonic=False):
    """Use the same channel, preprocessing, hop, flux and segmenter as baseline.

    Supports only unshifted mono-clean 44.1kHz inputs paired with their own
    baseline. Short analysis window is about 93ms vs baseline's 186ms.
    The optional bounded spectral score is a separate experimental variant.
    """
    samples = np.asarray(samples)
    if (
        config.profile != "mono-clean"
        or baseline["start_us"] != 0
        or abs(baseline["step_us"] - HOP / RATE * 1e6) > 1e-6
        or baseline["preprocess"]["pitch_scale"] != 1
    ):
        raise ValueError("only unshifted mono-clean baseline supported")
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("invalid PCM")
    channel = baseline["channel"]["selected"]
    mono = samples.mean(axis=1) if channel == "sum" else samples[:, channel]
    mono = signal.resample_poly(
        (mono - baseline["preprocess"]["dc"]) * baseline["preprocess"]["gain"], 1, 2
    ).astype(np.float32)
    padded = np.pad(mono, (SHORT_WINDOW // 2, SHORT_WINDOW // 2))
    noise = max(0.0003, float(np.quantile(np.abs(mono), 0.1)) * 0.3)
    window = signal.windows.hann(SHORT_WINDOW, sym=False)
    frames = []
    centers = range(0, len(mono), HOP)
    if len(centers) != len(baseline["frames"]) or len(centers) != len(baseline["flux"]):
        raise ValueError("baseline frame count mismatch")
    for i, center in enumerate(centers):
        frame = padded[center : center + SHORT_WINDOW]
        rms = baseline["frames"][i]["rms"]
        raw = yin_candidates(frame, config.fmin, config.fmax) if rms > noise else []
        supports = None
        if harmonic and raw:
            spectrum = np.abs(fft.rfft(frame * window, n=WINDOW))
            values = harmonic_scores(spectrum, [item[0] for item in raw])
            supports = values / max(float(np.max(values)), 1e-12)
        candidates = []
        for j, (frequency, periodicity, rank) in enumerate(raw):
            score = max(0.01, periodicity - rank * 0.12)
            if supports is not None:
                score *= 0.75 + 0.25 * float(supports[j])
            candidates.append(
                {"midi": float(frequency_midi(frequency, config.a4)),
                 "periodicity": periodicity, "score": score}
            )
        best = max((c["score"] for c in candidates), default=0)
        candidates.append({"midi": None, "periodicity": 0.0, "score": 0.85 if best < 0.78 else 0.18})
        frames.append({"rms": rms, "candidates": candidates})
    smooth_path(frames)
    return frames


def short_window_observations(samples, config, baseline, *, harmonic=False):
    frames = short_window_frames(samples, config, baseline, harmonic=harmonic)
    return segment_frames(frames, np.asarray(baseline["flux"]), 0, HOP / RATE * 1e6, bounded_onset=True)
