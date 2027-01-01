"""Deterministic CPU audio baseline: YIN, harmonic evidence, flux and an unknown state."""

import hashlib
import json
import math
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
from pydantic import Field, model_validator
from scipy import fft, signal

from .domain import StrictModel
from .media import Cancelled, binaries, run_process
from .media_input import input_options, media_type

ALGORITHM = "audio-baseline-7.1"
RATE = 22050
HOP = 220  # actual 9.977 ms, never rounded to a nominal 10 ms in timestamps
WINDOW = 4096


class AudioConfig(StrictModel):
    profile: Literal["mono-clean", "mix"] = "mono-clean"
    alignment: Literal["order", "rhythm"] = "order"
    channel: Literal["auto", "left", "right", "sum"] = "auto"
    fmin: float = Field(default=65.0, ge=25, le=1000)
    fmax: float = Field(default=1400.0, ge=100, le=3000)
    a4: float = Field(default=440.0, ge=400, le=480)
    speed_pitch: Literal["preserved", "changed", "unknown"] = "preserved"
    onset_tolerance_ms: int = Field(default=100, ge=30, le=500)

    @model_validator(mode="after")
    def frequency_range(self):
        if self.fmin >= self.fmax:
            raise ValueError("Нижняя частота должна быть ниже верхней")
        return self


def frequency_midi(frequency, a4=440.0):
    return 69 + 12 * np.log2(np.asarray(frequency) / a4)


def midi_frequency(midi, a4=440.0):
    return a4 * 2 ** ((np.asarray(midi) - 69) / 12)


def instrument_fmin(tuning):
    return max(25.0, min(65.0, float(midi_frequency(min(tuning))) * 0.8))


def check_cancel(cancel):
    if cancel.is_set():
        raise Cancelled("Анализ отменён")


def yin_candidates(frame: np.ndarray, fmin: float, fmax: float, *, include_lower_octave=False):
    """Fixed integration window and cumulative mean normalised difference (YIN)."""
    frame = frame - np.mean(frame)
    if np.mean(frame**2) < 1e-10:
        return []
    half = len(frame) // 2
    maximum = min(half - 2, math.ceil(RATE / fmin))
    minimum = max(2, int(RATE / fmax))
    square = np.concatenate(([0.0], np.cumsum(frame.astype(np.float64) ** 2)))
    correlation = signal.fftconvolve(frame[:half][::-1], frame, mode="full")[half - 1 : half + maximum]
    difference = np.maximum(
        0, square[half] + square[half : half + maximum + 1] - square[: maximum + 1] - 2 * correlation
    )
    cmnd = np.ones(maximum + 1)
    cmnd[1:] = difference[1:] * np.arange(1, maximum + 1) / np.maximum(np.cumsum(difference[1:]), 1e-15)
    troughs, _ = signal.find_peaks(-cmnd[minimum:maximum])
    troughs = troughs + minimum
    if not len(troughs):
        return []
    good = [int(t) for t in troughs if cmnd[t] < 0.18]
    first = good[0] if good else int(troughs[np.argmin(cmnd[troughs])])
    ordered = [first] + [int(t) for t in sorted(troughs, key=lambda t: cmnd[t]) if t != first]
    selected = ordered[:4]
    if include_lower_octave:
        # Other integer multiples can occupy the best troughs. Keep the measured
        # octave below the leading candidate available for a spectral check.
        for multiple in (2, 4):
            octave = next(
                (int(t) for t in ordered if abs(t / first / multiple - 1) < 0.0225 and cmnd[t] <= 0.12), None
            )
            if octave is not None and octave not in selected:
                selected.append(octave)
    result = []
    for rank, t in enumerate(selected):
        a, b, c = cmnd[t - 1 : t + 2]
        shift = 0.5 * (a - c) / (a - 2 * b + c) if abs(a - 2 * b + c) > 1e-12 else 0
        frequency = RATE / (t + np.clip(shift, -0.5, 0.5))
        result.append((float(frequency), float(max(0, 1 - cmnd[t])), rank))
    return result


def harmonic_scores(spectrum, frequencies):
    bins = np.arange(len(spectrum)) * RATE / WINDOW
    partials = np.arange(1, 7)
    support = np.interp(np.asarray(frequencies)[:, None] * partials, bins, spectrum, right=0)
    # A single strong upper partial must not alone prove a missing fundamental.
    weights = partials**-0.8
    total = np.sum(support * weights, axis=1)
    return total * (0.5 + 0.5 * support[:, 0] / np.maximum(np.max(support, axis=1), 1e-12))


def lower_octave(leading, frequency):
    return any(abs(leading / frequency / multiple - 1) < 0.0225 for multiple in (2, 4))


def octave_evidence(spectrum, fundamental, strongest):
    """Check odd partials that an octave (or two octaves) above cannot explain."""
    bins = np.arange(len(spectrum)) * RATE / WINDOW
    targets = fundamental * np.arange(1, 7)
    levels = np.interp(targets, bins, spectrum, right=0)
    if np.max(levels[1::2]) < strongest * 0.25:
        return False
    # Compare to neighboring bins to distinguish a peak from a broad noise floor.
    distance = min(fundamental * 0.35, 20)
    sides = np.maximum(
        np.interp(targets - distance, bins, spectrum),
        np.interp(targets + distance, bins, spectrum, right=0),
    )
    return bool(np.any((levels[::2] >= strongest * 0.12) & (levels[::2] >= sides[::2] * 1.35)))


def choose_channel(samples, config):
    energies = np.sqrt(np.mean(samples.astype(np.float64) ** 2, axis=0))
    average = np.mean(samples, axis=1)
    cancellation = float(np.sqrt(np.mean(average**2)) / max(np.max(energies), 1e-12))
    qualities = []
    for channel in samples.T:
        short = signal.resample_poly(channel, 1, 2)
        values = []
        for start in np.linspace(
            0, max(0, len(short) - WINDOW), min(48, max(1, len(short) // WINDOW)), dtype=int
        ):
            frame = short[start : start + WINDOW]
            if len(frame) == WINDOW and np.sqrt(np.mean(frame**2)) > 1e-5:
                candidates = yin_candidates(frame, config.fmin, config.fmax)
                values.append(candidates[0][1] if candidates else 0)
        qualities.append(float(np.median(values)) if values else 0.0)
    selected = int(np.argmax(np.asarray(qualities) * np.minimum(energies / max(np.max(energies), 1e-12), 1)))
    if config.channel == "left":
        selected = 0
    elif config.channel == "right":
        if samples.shape[1] < 2:
            raise ValueError("В записи нет правого канала")
        selected = 1
    warnings = []
    if cancellation < 0.25 and samples.shape[1] > 1:
        warnings.append("Каналы подавляют друг друга при сложении; предпочтителен отдельный канал")
    mono = average if config.channel == "sum" else samples[:, selected]
    return (
        mono,
        {
            "selected": "sum" if config.channel == "sum" else selected,
            "rms": energies.tolist(),
            "periodicity": qualities,
            "sum_ratio": cancellation,
        },
        warnings,
    )


def smooth_path(frames):
    costs, backs = [], []
    previous = []
    for frame in frames:
        states = frame["candidates"]
        current, back = [], []
        for candidate in states:
            emission = -math.log(max(0.001, candidate["score"]))
            if not previous:
                current.append(emission)
                back.append(0)
                continue
            transitions = []
            for j, old in enumerate(previous):
                distance = (
                    0.13
                    if candidate["midi"] is None or old["midi"] is None
                    else min(abs(candidate["midi"] - old["midi"]), 12) * 0.035
                )
                transitions.append(costs[-1][j] + distance)
            index = int(np.argmin(transitions))
            current.append(emission + transitions[index])
            back.append(index)
        base = min(current)
        costs.append([c - base for c in current])
        backs.append(back)
        previous = states
    index = int(np.argmin(costs[-1])) if costs else 0
    for i in range(len(frames) - 1, -1, -1):
        frames[i]["midi"] = frames[i]["candidates"][index]["midi"]
        frames[i]["periodicity"] = frames[i]["candidates"][index]["periodicity"]
        index = backs[i][index]
    # Limited 3-frame median, retaining the unsmoothed raw candidates.
    raw = [f["midi"] for f in frames]
    for i in range(1, len(frames) - 1):
        nearby = raw[i - 1 : i + 2]
        if all(m is not None for m in nearby) and max(nearby) - min(nearby) < 0.6:
            frames[i]["midi"] = float(np.median(nearby))


def attack_flux(mono):
    """Positive spectral changes on a shorter window than the pitch estimator."""
    size, hop = 512, HOP // 2
    padded = np.pad(mono, size // 2)
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    result = np.empty(math.ceil(len(mono) / hop))
    window = signal.windows.hann(size, sym=False)
    previous = np.zeros((2, 143))
    # Bound the working arrays on long recordings.
    for start in range(0, len(result), 512):
        stop = min(start + 512, len(result))
        spectra = np.abs(fft.rfft(windows[start * hop : stop * hop : hop] * window, axis=1))
        spectra = np.log1p(spectra[:, 2:145] * 20)
        lagged = np.concatenate((previous, spectra))
        older = lagged[:-2]
        neighbours = np.pad(older, ((0, 0), (1, 1)), mode="edge")
        upper = np.maximum(np.maximum(neighbours[:, :-2], older), neighbours[:, 2:])
        result[start:stop] = np.mean(np.maximum(0, spectra - upper), axis=1)
        previous = lagged[-2:]
    # There is no known preceding audio at the left edge of a crop.
    result[:2] = 0
    return result


def low_attack(attack_peaks, novelty, first, last, previous_onset, step_us):
    """Associate a transient with a low note whose periodicity can settle late."""
    begin = max(previous_onset + 1, first * 2 - round(360_000 / step_us))
    end = min(last * 2, first * 2 + round(50_000 / step_us))
    peaks = attack_peaks[np.searchsorted(attack_peaks, begin) : np.searchsorted(attack_peaks, end, "right")]
    if not len(peaks):
        return None
    distance = (first * 2 - peaks) * step_us / 2
    weights = novelty[peaks] / (1 + np.abs(distance) / 120_000)
    return int(peaks[np.argmax(weights)])


def segment_frames(frames, flux, start_us, step_us, *, bounded_onset=True, novelty=None):
    """Pitch changes and independently measured flux split observations, not GP notes."""
    if not frames:
        return []
    peaks, _ = signal.find_peaks(
        flux, distance=max(1, round(0.09e6 / step_us)), prominence=max(0.05, float(np.median(flux) * 1.5))
    )
    attack_peaks = (
        signal.find_peaks(
            novelty,
            distance=max(1, round(140_000 / step_us)),
            height=max(0.22, float(np.quantile(novelty, 0.97)) * 0.6),
            prominence=0.12,
        )[0]
        if novelty is not None and len(novelty)
        else np.empty(0, dtype=int)
    )
    segments, active, gap = [], [], 0
    previous_onset = -1

    def finish():
        nonlocal previous_onset
        if len(active) < 5:
            return
        values = [frames[i]["midi"] for i in active]
        midi = float(np.median(values))
        periodicity = float(np.median([frames[i]["periodicity"] for i in active]))
        octave_support = [
            candidate
            for i in active
            for candidate in frames[i]["candidates"]
            if candidate.get("lower_octave_evidence") and abs(candidate["midi"] - (midi - 12)) <= 0.6
        ]
        if len(octave_support) >= max(5, len(active) * 0.7):
            # Decide across the observation so a changing overtone balance
            # during one sustained note cannot by itself split an attack.
            values = [candidate["midi"] for candidate in octave_support]
            midi = float(np.median(values))
            periodicity = float(np.median([candidate["periodicity"] for candidate in octave_support]))
        first, last = active[0], active[-1]
        near = [
            int(p) for p in peaks if (not bounded_onset or p <= last) and abs(p - first) * step_us < 100000
        ]
        onset = 2 * (min(near, key=lambda p: abs(p - first)) if near else first)
        if novelty is not None and midi <= 52:
            refined = low_attack(attack_peaks, novelty, first, last, previous_onset, step_us)
            if refined is not None:
                onset = refined
        if onset <= previous_onset:
            onset = first * 2
        onset_us = round(start_us + onset * step_us / 2)
        if segments and segments[-1]["offset_us"] > onset_us:
            segments[-1]["offset_us"] = onset_us
        previous_onset = onset
        candidates = {}
        for i in active:
            per_pitch = {}
            for c in frames[i]["candidates"]:
                if c["midi"] is not None:
                    key = round(c["midi"])
                    # Subharmonic troughs with little spectral energy rank below
                    # candidates supported both by the waveform and spectrum.
                    weight = c["score"] * (0.25 + 0.75 * min(1, c.get("harmonic", 1)))
                    per_pitch[key] = max(per_pitch.get(key, 0), weight)
            for key, weight in per_pitch.items():
                candidates[key] = candidates.get(key, 0) + weight
        alternatives = [round(midi)]
        alternatives.extend(
            k for k in sorted(candidates, key=candidates.get, reverse=True) if k != round(midi)
        )
        alternatives = alternatives[:3]
        segments.append(
            {
                "id": f"obs-{len(segments)}",
                "onset_us": onset_us,
                "offset_us": round(start_us + (last + 1) * step_us),
                "midi": midi,
                "spread_cents": float(np.quantile(np.abs(np.asarray(values) - midi), 0.8) * 100),
                "periodicity": periodicity,
                "frames": len(active),
                "alternatives": alternatives,
                "onset_strength": float(flux[onset // 2]),
            }
        )

    for i, frame in enumerate(frames):
        midi = frame["midi"]
        if midi is None:
            gap += 1
            if gap > 3:
                finish()
                active = []
            continue
        gap = 0
        changed = active and abs(midi - float(np.median([frames[j]["midi"] for j in active[-5:]]))) > 0.7
        repeated = (
            active
            and i in peaks
            and i - active[0] > 9
            and flux[i] > 0.8
            and frame["rms"] > frames[max(0, i - 3)]["rms"] * 1.2
        )
        if changed or repeated:
            finish()
            active = []
        active.append(i)
    finish()
    return segments


def extract_features(
    samples,
    config: AudioConfig,
    start_us=0,
    time_scale=1.0,
    pitch_scale=1.0,
    cancel=None,
    progress=None,
    expected_midis=None,
):
    if samples.ndim == 1:
        samples = samples[:, None]
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Пустое или повреждённое PCM-аудио")
    mono, channel_info, warnings = choose_channel(samples, config)
    dc = float(np.mean(mono))
    mono = mono - dc
    gain = min(10.0, 0.95 / max(float(np.max(np.abs(mono))), 1e-12))
    mono = signal.resample_poly(mono * gain, 1, 2).astype(np.float32)
    padded = np.pad(mono, (WINDOW // 2, WINDOW // 2))
    window = signal.windows.hann(WINDOW, sym=False)
    short_window = signal.windows.hann(1024, sym=False)
    frames, flux, spectral_image = [], [], []
    previous = np.zeros(513)
    noise = max(0.0003, float(np.quantile(np.abs(mono), 0.1)) * 0.3)
    harmonic_midis = np.arange(float(frequency_midi(config.fmin)), float(frequency_midi(config.fmax)), 0.5)
    if config.profile == "mix" and expected_midis:
        # A wrong octave in GP must not exclude a measured open string/fundamental.
        shifted = harmonic_midis + 12 * np.log2(pitch_scale)
        filtered = harmonic_midis[
            [
                any(
                    abs(m - e) <= 6 or abs(abs(m - e) - 12) <= 0.75 or abs(abs(m - e) - 24) <= 0.75
                    for e in expected_midis
                )
                for m in shifted
            ]
        ]
        if len(filtered):
            harmonic_midis = filtered
        else:
            warnings.append("Регистр GP вне частотного диапазона; поиск звука не ограничен черновиком")
    harmonic_freqs = midi_frequency(harmonic_midis, config.a4)
    for i, center in enumerate(range(0, len(mono), HOP)):
        if cancel is not None and i % 25 == 0:
            check_cancel(cancel)
        if progress is not None and i % 100 == 0:
            progress("features", f"Анализ звука: {center / RATE:.1f} с", i, math.ceil(len(mono) / HOP))
        frame = padded[center : center + WINDOW]
        short = frame[1536:2560]
        rms = float(np.std(short))
        spectrum = np.abs(fft.rfft(frame * window))
        small = np.log1p(np.abs(fft.rfft(short * short_window)) * 4)
        flux.append(float(np.mean(np.maximum(0, small - previous))))
        previous = small
        candidates = []
        raw = (
            yin_candidates(
                frame, config.fmin, config.fmax, include_lower_octave=config.profile == "mono-clean"
            )
            if rms > noise
            else []
        )
        if raw:
            support = harmonic_scores(spectrum, [r[0] for r in raw])
            strongest = max(float(np.max(spectrum)), 1e-12)
            leading_frequency, leading_periodicity, _ = raw[0]
            for (frequency, periodicity, rank), harmonic in zip(raw, support):
                lower_evidence = (
                    config.profile == "mono-clean"
                    and rank > 0
                    and lower_octave(leading_frequency, frequency)
                    and periodicity >= max(0.90, leading_periodicity + 0.012)
                    and octave_evidence(spectrum, frequency, strongest)
                )
                # YIN evidence is retained independently of the draft register.
                candidates.append(
                    {
                        "midi": float(frequency_midi(frequency * pitch_scale, config.a4)),
                        "periodicity": periodicity,
                        "harmonic": float(harmonic / strongest),
                        "score": max(0.01, periodicity - rank * 0.12),
                        **({"lower_octave_evidence": True} if lower_evidence else {}),
                    }
                )
        if config.profile == "mix" and rms > noise:
            support = harmonic_scores(spectrum, harmonic_freqs)
            peaks, _ = signal.find_peaks(support, distance=2)
            for p in sorted(peaks, key=lambda j: support[j], reverse=True)[:3]:
                candidates.append(
                    {
                        "midi": float(harmonic_midis[p] + 12 * np.log2(pitch_scale)),
                        "periodicity": 0.0,
                        "harmonic": float(support[p] / max(np.max(spectrum), 1e-12)),
                        "score": float(min(0.72, support[p] / max(np.max(support), 1e-12) * 0.72)),
                    }
                )
        best = max((c["score"] for c in candidates), default=0)
        candidates.append(
            {
                "midi": None,
                "periodicity": 0.0,
                "harmonic": 0.0,
                "score": 0.85
                if best < (0.78 if config.profile == "mono-clean" else 0.65) or rms <= noise
                else 0.18,
            }
        )
        harmonic_support = (
            harmonic_scores(spectrum, harmonic_freqs) if rms > noise else np.zeros(len(harmonic_freqs))
        )
        harmonic_midi = (
            float(harmonic_midis[int(np.argmax(harmonic_support))] + 12 * np.log2(pitch_scale))
            if np.max(harmonic_support) > 1e-9
            else None
        )
        frames.append(
            {
                "time_us": round(start_us + center / RATE * time_scale * 1e6),
                "rms": rms,
                "raw_midi": candidates[0]["midi"],
                "harmonic_midi": harmonic_midi,
                "candidates": candidates,
            }
        )
        if i % 3 == 0:
            spectral_image.append(
                np.round(
                    np.log1p(
                        np.interp(
                            np.geomspace(config.fmin, config.fmax * 4, 80),
                            np.arange(len(spectrum)) * RATE / WINDOW,
                            spectrum,
                        )
                    )
                    * 25
                )
                .clip(0, 255)
                .astype(int)
                .tolist()
            )
    flux = np.asarray(flux)
    flux = flux / max(float(np.quantile(flux, 0.98)), 1e-9)
    smooth_path(frames)
    step_us = HOP / RATE * time_scale * 1e6
    attack_candidates = []
    if config.profile == "mono-clean":
        from .attack_notes import attack_observations

        observations, attack_candidates = attack_observations(
            mono, frames, flux, config, start_us, time_scale, pitch_scale, noise, cancel
        )
    else:
        observations = segment_frames(frames, flux, start_us, step_us)
    stable = [f["midi"] for f in frames if f["midi"] is not None and f["periodicity"] > 0.9]
    residuals = [m - round(m) for m in stable if abs(m - round(m)) < 0.35]
    return {
        "algorithm": ALGORITHM,
        "frames": frames,
        "observations": observations,
        "attack_candidates": attack_candidates,
        "flux": np.round(flux, 4).tolist(),
        "spectrogram": spectral_image,
        "spectrogram_step_us": round(step_us * 3),
        "start_us": start_us,
        "step_us": step_us,
        "channel": channel_info,
        "warnings": warnings,
        "preprocess": {
            "dc": dc,
            "gain": gain,
            "pcm_rate": 44100,
            "fmin": config.fmin,
            "a4": config.a4,
            "analysis_rate": RATE,
            "hop": HOP,
            "window": WINDOW,
            "short_window": 1024,
            "high_pass": False,
            "pitch_scale": pitch_scale,
        },
        "tuning_cents": round(float(np.median(residuals)) * 100, 1) if len(residuals) >= 20 else None,
    }


def decode_pcm(
    source, channels, cancel, *, duration_seconds, start_seconds=0.0, input_format=None, timeout=300
):
    """Original 44.1 kHz PCM, including a delayed audio stream's initial silence."""
    if not 1 <= channels <= 8:
        raise ValueError("Аудиобазовый режим поддерживает от 1 до 8 каналов")
    if not 0 < duration_seconds <= 120 or not 0 <= start_seconds <= 600:
        raise ValueError("Аудиоанализ поддерживает участки до 120 секунд в записи до 600 секунд")
    ffmpeg, _ = binaries()
    options = input_options(source)
    if input_format is not None and media_type(source)[0] != input_format:
        raise ValueError("Тип входного файла не соответствует формату записи")
    args = [ffmpeg, "-nostdin", "-v", "error", "-max_alloc", "268435456", *options]
    args += [
        "-i",
        "fd:",
        "-map",
        "0:a:0",
        "-af",
        "aresample=async=1:first_pts=0",
        "-ss",
        str(start_seconds),
        "-t",
        str(duration_seconds),
        "-ar",
        "44100",
        "-acodec",
        "pcm_f32le",
        "-f",
        "f32le",
        "pipe:1",
    ]
    raw = run_process(
        args,
        cancel,
        timeout=timeout,
        source=source,
        output_limit=round((duration_seconds + 1) * 44100 * channels * 4),
    )
    if not raw or len(raw) % (4 * channels):
        raise ValueError("Нет пригодного PCM-звука на выбранном участке")
    return np.frombuffer(raw, dtype="<f4").reshape(-1, channels)


def analyze_asset(
    source: Path,
    asset: dict,
    config: AudioConfig,
    start_us: int,
    end_us: int,
    cancel,
    progress,
    expected_midis=None,
):
    scale, offset = asset["scale"], asset["offset_us"]
    source_start = max(0.0, (start_us - offset) / scale / 1e6)
    source_end = min(asset["duration_us"] / 1e6, (end_us - offset) / scale / 1e6)
    if source_end - source_start < 0.1 or source_end - source_start > 120:
        raise ValueError("Выберите пересекающийся со звуком участок от 0.1 до 120 секунд")
    if config.speed_pitch == "unknown" and scale != 1:
        raise ValueError("Укажите, сохранялась ли высота при изменении скорости записи")
    if not 1 <= asset["channels"] <= 8:
        raise ValueError("Аудиобазовый режим поддерживает от 1 до 8 каналов")
    check_cancel(cancel)
    progress("validate", "Проверка неизменности исходного звука", 0, None)
    digest = hashlib.sha256()
    with source.open("rb") as original:
        while chunk := original.read(1024 * 1024):
            check_cancel(cancel)
            digest.update(chunk)
    if digest.hexdigest() != asset["source_sha256"]:
        raise ValueError("Исходник ресурса изменился. Импортируйте его повторно перед анализом")
    key_data = {
        "source": asset["source_sha256"],
        "range": [source_start, source_end],
        "offset": offset,
        "scale": scale,
        "config": config.model_dump(exclude={"alignment", "onset_tolerance_ms"}),
        "draft_pitch_pool": sorted(set(expected_midis or [])) if config.profile == "mix" else None,
        "algorithm": ALGORITHM,
    }
    key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
    folder = source.parent / "analysis-cache"
    folder.mkdir(exist_ok=True)
    cache = folder / f"{key}.json"
    check_cancel(cancel)
    from .cache import read_cache

    result = read_cache(cache, {"frames", "algorithm", "cache_key"})
    if result is not None and result["cache_key"] == key and result["algorithm"] == ALGORITHM:
        result["cache_hit"] = True
        return result
    progress("decode", "Подготовка float32 PCM 44.1 кГц", 0, None)
    samples = decode_pcm(
        source,
        asset["channels"],
        cancel,
        duration_seconds=source_end - source_start,
        start_seconds=source_start,
    )
    result = extract_features(
        samples,
        config,
        round(offset + source_start * scale * 1e6),
        scale,
        1 / scale if config.speed_pitch == "changed" else 1,
        cancel,
        progress,
        expected_midis,
    )
    result.update(cache_key=key, cache_hit=False)
    check_cancel(cancel)
    temporary = cache.with_suffix(f".{uuid4()}.tmp")
    temporary.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    temporary.replace(cache)
    return result
