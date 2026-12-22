"""Local transients and pitch support within each possible note attack."""

from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage, signal

from .audio import (
    HOP,
    RATE,
    WINDOW,
    attack_flux,
    check_cancel,
    frequency_midi,
    harmonic_scores,
    lower_octave,
    midi_frequency,
    octave_evidence,
    yin_candidates,
)


@dataclass(frozen=True)
class PitchWindow:
    midi: float
    periodicity: float
    harmonic: float
    score: float
    rms: float
    begin: int
    length: int


def measure_attack_pitch(mono, begin, end, config, noise, pitch_scale):
    """Vote only with windows inside this attack, so adjacent notes cannot dominate YIN."""
    samples = mono[begin:end]
    if len(samples) < max(64, round(3 * RATE / config.fmax)):
        return None
    windows = []
    # Include a short window for muted/high notes and a longer one for low
    # strings. Windows shrink to fit the actual available signal.
    lengths = sorted(
        {
            min(len(samples), round(RATE * seconds))
            for seconds in (0.045, max(0.065, min(0.14, 4 / config.fmin)), WINDOW / (2 * RATE))
        }
    )
    for length in lengths:
        if length // 2 - 2 <= max(2, int(RATE / config.fmax)):
            continue
        limit = min(len(samples) - length, round(0.16 * RATE))
        starts = list(range(0, limit + 1, 2 * HOP))
        if starts[-1] != limit:
            starts.append(limit)
        taper = signal.windows.hann(length, sym=False)
        for start in starts:
            frame = samples[start : start + length]
            rms = float(np.std(frame))
            if rms <= noise:
                continue
            raw = yin_candidates(frame, config.fmin, config.fmax, include_lower_octave=True)
            if not raw:
                continue
            spectrum = np.abs(fft.rfft((frame - np.mean(frame)) * taper, n=WINDOW))
            strongest = max(float(np.max(spectrum)), 1e-12)
            harmonics = harmonic_scores(spectrum, [r[0] for r in raw]) / strongest
            leading_frequency, leading_periodicity, _ = raw[0]
            scores = []
            for (frequency, periodicity, rank), harmonic in zip(raw, harmonics):
                score = periodicity * (0.3 + 0.7 * min(1, harmonic)) - 0.07 * rank
                if (
                    rank > 0
                    and lower_octave(leading_frequency, frequency)
                    and periodicity >= max(0.9, leading_periodicity + 0.012)
                    and octave_evidence(spectrum, frequency, strongest)
                ):
                    score = max(score, leading_periodicity * (0.3 + 0.7 * min(1, harmonics[0])) + 0.02)
                scores.append(score)
            best = int(np.argmax(scores))
            frequency, periodicity, _ = raw[best]
            if length * frequency / RATE >= 3:
                windows.append(
                    PitchWindow(
                        float(frequency_midi(frequency * pitch_scale, config.a4)),
                        periodicity,
                        float(harmonics[best]),
                        float(scores[best]),
                        rms,
                        start,
                        length,
                    )
                )
    supported = [w for w in windows if w.periodicity >= 0.62 and w.score >= 0.25]
    if not supported:
        return None
    loudest = max(w.rms for w in windows)
    votes = {}
    for window in supported:
        # A quiet previous string ringing later in the interval must not win
        # by having more frames than the new, short plucked note.
        weight = window.score**2 * (window.rms / loudest) ** 0.7 / (1 + window.begin / RATE / 0.12)
        key = round(window.midi)
        votes[key] = votes.get(key, 0.0) + weight
    order = sorted(votes, key=votes.get, reverse=True)
    primary = [w for w in supported if round(w.midi) == order[0]]
    values = np.asarray([w.midi for w in primary])
    midi = float(np.median(values))
    centers = {round((begin + w.begin + w.length / 2) / HOP) for w in primary}
    return {
        "midi": midi,
        "periodicity": float(np.median([w.periodicity for w in primary])),
        "spread_cents": float(np.quantile(np.abs(values - midi), 0.8) * 100),
        "harmonic_support": float(np.median([w.harmonic for w in primary])),
        "consensus": float(votes[order[0]] / sum(votes.values())),
        "window_coverage": len(primary) / len(windows),
        "centers": centers,
        "alternatives": order[:3],
    }


def onset_rises(mono, center, noise):
    before = mono[max(0, center - round(0.02 * RATE)) : max(0, center - round(0.004 * RATE))]
    after = mono[center : center + round(0.02 * RATE)]
    if min(len(before), len(after)) < 2:
        return 1.0, 1.0
    rms_rise = np.std(after) / max(np.std(before), noise)
    treble_rise = np.std(np.diff(after)) / max(np.std(np.diff(before)), noise)
    return float(rms_rise), float(treble_rise)


def repeated_pitch_gain(mono, onset, following, pitch, config, pitch_scale, noise):
    """Measure re-excitation of this pitch after the transient, excluding a pick click."""
    frequency = float(midi_frequency(pitch["midi"], config.a4)) / pitch_scale
    before_end = max(0, onset - round(0.005 * RATE))
    after_begin = onset + round(0.008 * RATE)
    length = min(
        before_end,
        max(0, following - after_begin),
        round(RATE * min(0.09, max(0.025, 4 / frequency))),
    )
    if length * frequency / RATE < 2:
        return 0.0
    taper = signal.windows.hann(length, sym=False)
    bins = np.arange(WINDOW // 2 + 1) * RATE / WINDOW
    partials = frequency * np.arange(1, 7)

    def levels(frame):
        spectrum = np.abs(fft.rfft(frame * taper, n=WINDOW)) / np.sum(taper)
        return np.interp(partials, bins, spectrum, right=0)

    before = levels(mono[before_end - length : before_end])
    after = levels(mono[after_begin : after_begin + length])
    # Require more pitched energy or a renewed harmonic of appreciable
    # amplitude. A broadband click on an already ringing string is not a repeat.
    total_gain = np.linalg.norm(after) / max(np.linalg.norm(before), noise)
    harmonic_gain = np.max(
        np.where(after >= max(noise * 2, float(np.max(after)) * 0.12), after / np.maximum(before, noise), 0.0)
    )
    return float(max(total_gain, harmonic_gain / 1.5))


def immediate_pitch_change(mono, onset, following, pitch, config, pitch_scale, noise):
    """A pitch change without re-excitation must settle near its own onset."""
    frequency = float(midi_frequency(pitch["midi"], config.a4)) / pitch_scale
    begin = onset + round(0.002 * RATE)
    length = round(RATE * min(0.09, max(0.018, 4 / frequency)))
    initial = measure_attack_pitch(mono, begin, min(following, begin + length), config, noise, pitch_scale)
    return initial is not None and abs(initial["midi"] - pitch["midi"]) < 0.55


def candidate_transients(mono, noise):
    novelty = attack_flux(mono)
    if not len(novelty):
        return []
    hop = HOP // 2
    # Compare both with the typical strong changes in this recording and
    # with the local spectral floor. The second, quieter tier needs a
    # coincident rise in short-term signal energy or higher harmonics.
    typical = float(np.quantile(novelty, 0.99))
    background = ndimage.median_filter(novelty, size=2 * round(0.125 * RATE / hop) + 1)
    threshold = np.maximum(max(0.025, typical * 0.28), 3 * background)
    quiet_threshold = np.maximum(max(0.018, typical * 0.11), 4 * background)
    peaks, _ = signal.find_peaks(
        novelty,
        height=quiet_threshold,
        distance=max(1, round(0.025 * RATE / hop)),
        prominence=max(0.012, typical * 0.065),
    )
    result = []
    # A cropped selection may start inside a sounding note.
    head = mono[:HOP]
    if len(head) and float(np.sqrt(np.mean(head**2))) > 2 * noise:
        result.append(
            {
                "sample": 0,
                "novelty": 0.0,
                "relative_novelty": 0.0,
                "energy_rise": 1.0,
                "treble_rise": 1.0,
                "kind": "clip_boundary",
                "quiet": False,
            }
        )
    for peak in peaks:
        center = int(peak * hop)
        # Keep a real early transient alongside the tentative boundary.
        # If the boundary has no pitch support, the later attack can still win.
        rms_rise, high_rise = onset_rises(mono, center, noise)
        quiet = novelty[peak] < threshold[peak]
        if quiet and not (rms_rise >= 2.5 or (rms_rise >= 1.8 and high_rise >= 2.5)):
            continue
        result.append(
            {
                "sample": center,
                "novelty": float(novelty[peak]),
                "relative_novelty": float(novelty[peak] / threshold[peak]),
                "energy_rise": rms_rise,
                "treble_rise": high_rise,
                "kind": "transient",
                "quiet": bool(quiet),
            }
        )
    return result


def sustained_frames(frames, onset, end, pitch, noise):
    first = max(0, round(onset / HOP))
    limit = min(len(frames), max(first + 1, (end + HOP - 1) // HOP))
    peak = max((f["rms"] for f in frames[first : min(limit, first + 12)]), default=0)
    threshold = max(2 * noise, peak * 0.04)
    last = max(first, min(limit - 1, max(pitch["centers"])))
    for i in range(first, limit):
        frame = frames[i]
        sustained_pitch = (
            frame["midi"] is not None
            and abs(frame["midi"] - pitch["midi"]) <= 0.6
            and frame["periodicity"] >= 0.8
        )
        minimum_rms = 2 * noise if sustained_pitch else threshold
        if frame["rms"] >= minimum_rms and frame["midi"] is not None:
            last = max(last, i)
        elif i - last > 4:
            break
    supported = {
        i
        for i in range(first, min(last + 1, limit))
        if frames[i]["midi"] is not None and abs(frames[i]["midi"] - pitch["midi"]) <= 0.6
    }
    supported.update(pitch["centers"])
    return min(end, (last + 1) * HOP), len(supported), first, min(limit, last + 1)


def measured_alternatives(frames, primary, alternatives):
    weights = {}
    for frame in frames:
        for candidate in frame["candidates"]:
            if candidate["midi"] is not None:
                key = round(candidate["midi"])
                weight = candidate["score"] * (0.25 + 0.75 * min(1, candidate.get("harmonic", 1)))
                weights[key] = weights.get(key, 0.0) + weight
    return list(
        dict.fromkeys([round(primary), *alternatives, *sorted(weights, key=weights.get, reverse=True)])
    )[:3]


def attack_observations(mono, frames, flux, config, start_us, time_scale, pitch_scale, noise, cancel):
    """One observation per acoustically supported onset, plus rejected-attack diagnostics."""
    transients = candidate_transients(mono, noise)
    intervals, evidence = [], []

    def time(sample):
        return round(start_us + sample / RATE * time_scale * 1e6)

    for index, transient in enumerate(transients):
        if cancel is not None:
            check_cancel(cancel)
        onset = transient["sample"]
        following = transients[index + 1]["sample"] if index + 1 < len(transients) else len(mono)
        span = following - onset
        begin = onset + min(round(0.008 * RATE), span // 7)
        end = min(onset + round(0.24 * RATE), following - min(round(0.004 * RATE), span // 16))
        if transient["kind"] == "clip_boundary":
            # A pitched continuation must already be present at the left
            # edge. A later tone cannot backdate a boundary observation.
            begin = 0
            end = min(following, round(RATE * max(0.065, min(0.16, 4 / config.fmin))))
        pitch = measure_attack_pitch(mono, begin, end, config, noise, pitch_scale)
        entry = {**transient, "onset_us": time(onset), "status": "rejected"}
        evidence.append(entry)
        if pitch is None:
            entry["reason"] = "no_pitch_support"
            continue
        entry.update(
            midi=pitch["midi"],
            pitch_consensus=pitch["consensus"],
            pitch_window_coverage=pitch["window_coverage"],
            periodicity=pitch["periodicity"],
            harmonic_support=pitch["harmonic_support"],
        )
        reset = transient["energy_rise"] >= 1.8 or transient["treble_rise"] >= 2.8
        same_pitch = bool(intervals and abs(intervals[-1][1]["midi"] - pitch["midi"]) < 0.75)
        if same_pitch:
            pitch_gain = repeated_pitch_gain(mono, onset, following, pitch, config, pitch_scale, noise)
            entry["pitch_gain"] = pitch_gain
            if not reset or pitch_gain < 1.2:
                entry["reason"] = "sustained_pitch" if not reset else "transient_without_pitch_reset"
                continue
        # A new pitch may start with less energy than the preceding
        # note. A weak spectral change alone is insufficient.
        if (
            not reset
            and transient["kind"] != "clip_boundary"
            and (pitch["consensus"] < 0.8 or pitch["periodicity"] < 0.85 or transient["quiet"])
        ):
            entry["reason"] = "weak_change"
            continue
        if (
            intervals
            and not reset
            and transient["kind"] != "clip_boundary"
            and not immediate_pitch_change(mono, onset, following, pitch, config, pitch_scale, noise)
        ):
            entry["reason"] = "pitch_transition"
            continue
        if pitch["consensus"] < 0.5 or (
            transient["quiet"]
            and (pitch["consensus"] < 0.75 or pitch["periodicity"] < 0.85 or pitch["window_coverage"] < 0.5)
        ):
            entry["reason"] = "ambiguous_pitch_without_clear_attack"
            continue
        entry["status"] = (
            "supported"
            if pitch["consensus"] >= 0.8 and pitch["periodicity"] >= 0.85 and pitch["window_coverage"] >= 0.45
            else "ambiguous"
        )
        if same_pitch:
            entry["kind"] = "repeat"
        intervals.append((onset, pitch, entry))

    observations = []
    for index, (onset, pitch, entry) in enumerate(intervals):
        limit = intervals[index + 1][0] if index + 1 < len(intervals) else len(mono)
        end, count, first, last = sustained_frames(frames, onset, limit, pitch, noise)
        if time(end) <= time(onset):
            continue
        alternatives = measured_alternatives(frames[first:last], pitch["midi"], pitch["alternatives"])
        observations.append(
            {
                "id": f"obs-{len(observations)}",
                "onset_us": time(onset),
                "offset_us": time(end),
                "midi": pitch["midi"],
                "spread_cents": pitch["spread_cents"],
                "periodicity": pitch["periodicity"],
                "frames": max(1, count),
                "alternatives": alternatives,
                "onset_strength": float(flux[min(len(flux) - 1, onset // HOP)]),
                "attack_evidence": entry,
            }
        )
    return observations, evidence
