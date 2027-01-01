"""Infer a provisional musical pulse without treating silence as a beat."""

from bisect import bisect_left
from itertools import pairwise

import numpy as np
from pydantic import Field, model_validator

from .domain import StrictModel
from .notation_grid import METERS, MeterChoice, validate_pickup


class RhythmSelection(StrictModel):
    bpm: int | None = Field(default=None, ge=40, le=240)
    meter: MeterChoice = "auto"
    pickup_eighths: int | None = Field(default=None, ge=0, le=7)

    @model_validator(mode="after")
    def pickup(self):
        if self.meter != "auto" and self.pickup_eighths is not None:
            validate_pickup(self.meter, self.pickup_eighths)
        return self


def _loss(values):
    error = np.abs(values)
    return float(0.6 * np.mean(np.minimum(error, 100_000)) + 0.4 * np.median(error)) / 1000


def tempo_fits(onsets):
    times = np.asarray(sorted(set(onsets)), dtype=float)
    gaps = np.diff(times)
    eligible = gaps[(gaps >= 40_000) & (gaps <= 2_000_000)]
    if len(eligible) < 2:
        raise ValueError("Для оценки темпа нужны хотя бы три раздельные атаки. Укажите BPM вручную.")
    typical = float(np.quantile(eligible, 0.35))
    close = eligible[(eligible >= typical * 0.8) & (eligible <= typical * 1.25)]
    pulse = float(np.median(close)) if len(close) else typical
    # Eighth-note interpretation is a soft prior. The fit can choose another
    # pulse, and metrically equivalent half/double interpretations are retained.
    reference = 30_000_000 / pulse
    while reference < 40:
        reference *= 2
    while reference > 240:
        reference /= 2
    relative = times - times[0]
    pulse_support = len(close) / len(eligible)
    candidates = []
    for bpm in range(40, 241):
        for subdivision, complexity in ((8, 0), (16, 5), (32, 12)):
            tick = 240_000_000 / bpm / subdivision
            intervals = np.maximum(1, np.rint(gaps / tick))
            positions = np.rint(relative / tick)
            sequential = np.r_[0, np.cumsum(intervals)]
            local = _loss(gaps - intervals * tick)
            global_error = _loss(relative - positions * tick)
            drift = _loss(relative - sequential * tick)
            collision = float(np.mean(np.diff(positions) <= 0)) * 24
            cost = 0.48 * local + 0.42 * global_error + 0.10 * drift + complexity + collision
            cost += 15 * abs(float(np.log2(bpm / reference)))
            # A recurring local interval protects the pulse from missed or false attacks.
            octave = round(float(np.log2(bpm * pulse / 30_000_000)))
            local_pulse = 30_000_000 / bpm * 2**octave
            cost += pulse_support * min(60, abs(local_pulse - pulse) / 1000)
            candidates.append(
                {
                    "bpm": bpm,
                    "subdivision": subdivision,
                    "cost": cost,
                    "onset_fit_ms": global_error,
                    "interval_fit_ms": local,
                }
            )
    best = min(c["cost"] for c in candidates)
    # A nearly equivalent coarser interpretation is easier to read.
    chosen = min(
        (c for c in candidates if c["cost"] <= best + 2), key=lambda c: (c["subdivision"], c["cost"])
    )
    by_bpm = {}
    for candidate in sorted(candidates, key=lambda c: c["cost"]):
        by_bpm.setdefault(candidate["bpm"], candidate)
    return chosen, by_bpm


def estimate_grid(onsets):
    times = sorted(set(onsets))
    chosen, _ = tempo_fits(times)
    return chosen["bpm"], int(times[0])


def tempo_options(onsets, bpm=None, *, grid_quality=None, compare_octaves=False):
    times = sorted(set(onsets))
    if not times:
        raise ValueError("Нет распознанных атак")
    if bpm is not None and (type(bpm) is not int or not 40 <= bpm <= 240):
        raise ValueError("Темп предпросмотра должен быть целым числом от 40 до 240 BPM")
    estimated, fits = None, {}
    try:
        estimated, fits = tempo_fits(times)
    except ValueError:
        pass
    selected = int(bpm) if bpm is not None else estimated["bpm"] if estimated else 120
    if bpm is None and estimated and grid_quality is not None:
        # Nearby plausible pulses can be distinguished by the whole notated
        # phrase, including releases. Limit retries to a small neighborhood.
        nearby = sorted(
            (
                f
                for f in fits.values()
                if abs(f["bpm"] / selected - 1) <= 0.10 and f["cost"] <= estimated["cost"] + 8
            ),
            key=lambda f: f["cost"],
        )[:12]
        if compare_octaves:
            for value in (round(selected / 2), selected * 2):
                if value in fits:
                    nearby.append(fits[value])
        ranked = []
        for fit in nearby:
            quality = grid_quality(fit["bpm"])
            if quality is not None:
                ranked.append((fit["cost"] + quality, fit["subdivision"], fit["bpm"]))
        if ranked:
            selected = min(ranked)[2]
    candidates = []
    if fits:
        values = [selected]
        # Give the nearby metrical octaves priority over competing root fits.
        for multiplier in (0.5, 2, 0.25, 4):
            candidate = round(selected * multiplier)
            if 40 <= candidate <= 240 and candidate not in values:
                values.append(candidate)
        for fit in sorted(fits.values(), key=lambda f: f["cost"]):
            if all(abs(fit["bpm"] - value) > 4 for value in values):
                values.append(fit["bpm"])
            if len(values) >= 5:
                break
        for value in values[:5]:
            fit = fits.get(value)
            if fit:
                candidates.append({**fit, "origin_us": int(times[0])})
    return {
        "bpm": selected,
        "origin_us": int(times[0]),
        "tempo_source": "manual" if bpm is not None else "estimated" if estimated else "fallback",
        "tempo_candidates": candidates,
        "tempo_ambiguous": estimated is None
        or sum(b - a <= 66_000_000 / selected for a, b in pairwise(times)) < 3
        or any(
            c["bpm"] != selected
            and c["cost"] <= fits[selected]["cost"] + 4
            and abs(c["bpm"] / selected - 1) >= 0.05
            for c in candidates
        )
        or any(
            c["bpm"] != selected
            and (abs(c["bpm"] / selected - 2) < 0.04 or abs(c["bpm"] / selected - 0.5) < 0.02)
            and c["onset_fit_ms"] <= (fits.get(selected, c)["onset_fit_ms"] + 12)
            for c in candidates
        ),
    }


def measured_accents(notes, frames):
    """Use measured post-attack RMS, once per attack (including chords)."""
    times = [f["time_us"] for f in frames]
    spans = {}
    for n in notes:
        spans[n["onset_us"]] = max(spans.get(n["onset_us"], n["offset_us"]), n["offset_us"])
    onsets = sorted(spans)
    result = []
    for i, onset in enumerate(onsets):
        end = min(onset + 85_000, spans[onset], onsets[i + 1] if i + 1 < len(onsets) else spans[onset])
        first, last = bisect_left(times, onset), bisect_left(times, end)
        levels = [f["rms"] for f in frames[first:last] if f.get("rms", 0) > 0]
        if levels:
            result.append({"onset_us": onset, "level": float(np.median(levels))})
    return result


def meter_evidence(onsets, bpm, accents):
    """Require a repeating downbeat accent across complete measures."""
    times = sorted(set(onsets))
    if len(times) < 12 or not accents:
        return []
    origin = times[0]
    eighth_us = 30_000_000 / bpm
    selected = set(times)
    levels = {}
    for accent in accents:
        onset, level = accent["onset_us"], accent["level"]
        if onset not in selected or level <= 0 or not np.isfinite(level):
            continue
        tick = round((onset - origin) / eighth_us)
        if abs(onset - origin - tick * eighth_us) > 0.24 * eighth_us:
            continue
        levels[tick] = max(levels.get(tick, -200), 20 * float(np.log10(level)))
    if (
        len(levels) < 12
        or np.quantile(list(levels.values()), 0.9) - np.quantile(list(levels.values()), 0.1) < 3
    ):
        return []
    candidates = []
    last = max(levels)
    for length in (6, 8):
        for phase in range(length):
            bars = []
            for start in range(phase, last - length + 2, length):
                if start not in levels:
                    continue
                bar = {k - start: levels[k] for k in range(start, start + length) if k in levels}
                if len(bar) >= 3:
                    bars.append(bar)
            if len(bars) < 3:
                continue
            contrast = [b[0] - float(np.median([v for k, v in b.items() if k])) for b in bars]
            strength = float(np.median(contrast))
            if strength < 3 or sum(c >= 2 for c in contrast) / len(bars) < 0.8:
                continue
            meter = "4/4"
            if length == 6:
                secondary = [
                    b[3] - float(np.median([v for k, v in b.items() if k not in (0, 3)]))
                    for b in bars
                    if 3 in b and len(b) >= 4
                ]
                even, odd = [], []
                for bar in bars:
                    even.extend(v for k, v in bar.items() if k in (2, 4))
                    odd.extend(v for k, v in bar.items() if k % 2)
                compound = len(secondary) >= 3 and float(np.median(secondary)) >= 2
                simple = len(even) >= len(bars) and (
                    not odd or len(odd) < len(even) / 2 or np.median(even) - np.median(odd) >= 1.5
                )
                if compound == simple:
                    # Six eighths do not determine 3/4 versus 6/8 on their own.
                    continue
                meter = "6/8" if compound else "3/4"
            candidates.append(
                {"meter": meter, "pickup_eighths": phase, "accent_db": strength, "supporting_bars": len(bars)}
            )
    return sorted(candidates, key=lambda c: (-c["accent_db"], -c["supporting_bars"], c["pickup_eighths"]))


def recording_meter(onsets, bpm, accents=(), *, meter="auto", pickup_eighths=None):
    if meter != "auto" and meter not in METERS:
        raise ValueError("Поддерживаются размеры 4/4, 3/4 и 6/8")
    candidates = meter_evidence(onsets, bpm, accents)
    selected, pickup, source = "4/4", 0, "default"
    if candidates and (
        len(candidates) == 1 or candidates[0]["accent_db"] - candidates[1]["accent_db"] >= 1.5
    ):
        selected = candidates[0]["meter"]
        pickup = candidates[0]["pickup_eighths"]
        source = "estimated"
    if meter != "auto":
        if selected != meter:
            pickup = 0
        selected, source = meter, "manual"
    if pickup_eighths is not None:
        pickup, source = pickup_eighths, "manual"
    validate_pickup(selected, pickup)
    return {
        "meter": selected,
        "pickup_eighths": pickup,
        "meter_source": source,
        "meter_candidates": candidates[:4],
    }
