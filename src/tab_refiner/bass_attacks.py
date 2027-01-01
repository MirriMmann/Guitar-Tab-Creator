"""Bass-specific attack checks on measured transients, before GP alignment."""

from bisect import bisect_left, bisect_right

import numpy as np
from scipy.signal import find_peaks

from .audio import RATE, check_cancel, midi_frequency


def harmonic_change(pcm, start, stop, frequency, *, periods=7):
    """Compare equal windows, separated from the pick click and bounded by the next transient."""
    margin = round(0.005 * RATE)
    length = min(
        start - margin, stop - start - margin, round(RATE * min(0.13, max(0.060, periods / frequency)))
    )
    # The floor matches the minimum used by extract_features. Never promote
    # a high relative gain in numerical noise.
    if length * frequency < 3 * RATE or np.std(pcm[start + margin : start + margin + length]) <= 0.0003:
        return None
    taper = np.hanning(length)

    def levels(samples):
        amplitudes = np.abs(np.fft.rfft(samples * taper, n=8192))
        peaks = find_peaks(amplitudes)[0]
        hz = peaks * RATE / 8192
        harmonics = np.rint(hz / frequency)
        mask = (
            (harmonics >= 1)
            & (harmonics <= 16)
            & (
                np.abs(hz - frequency * harmonics)
                < np.maximum(0.022 * frequency * harmonics, 0.58 * RATE / length)
            )
        )
        partials = np.zeros(16)
        np.maximum.at(partials, harmonics[mask].astype(int) - 1, amplitudes[peaks[mask]])
        return partials, max(1e-9, float(amplitudes.max()))

    before, _ = levels(pcm[start - margin - length : start - margin])
    after, maximum = levels(pcm[start + margin : start + margin + length])
    normalized = after / maximum
    renewed = (normalized > 0.08) & (after > 1.7 * before)
    return {
        "gain": float(np.linalg.norm(after) / max(1e-8, np.linalg.norm(before))),
        "renewed": int(renewed.sum()),
        "odd": int(renewed[::2].sum()),
        "fundamental": float(normalized[0]),
        "fresh": bool(renewed[0]),
        "window": length,
    }


def low_peak(pcm, start, stop, a4):
    """Estimate the initial low peak before it moves into a slide."""
    samples = pcm[start : min(stop, start + round(0.068 * RATE))]
    if len(samples) < round(0.060 * RATE):
        return None
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples)), n=16384))
    peaks = find_peaks(spectrum, height=0.35 * max(1e-9, float(spectrum.max())))[0]
    for peak in peaks:
        freq = peak * RATE / 16384
        if 35 <= freq <= 125:
            return round(69 + 12 * np.log2(freq / a4))
    return None


def measurements(pcm, times, activations, features, *, pitch_scale=1.0, cancel=None, periods=7):
    transients = features.get("attack_candidates", [])
    observations = {o["onset_us"]: o for o in features["observations"]}
    a4 = features["preprocess"].get("a4", 440.0)
    shift = 12 * np.log2(pitch_scale)
    for i, attack in enumerate(transients):
        if cancel is not None:
            check_cancel(cancel)
        start = attack["sample"]
        stop = transients[i + 1]["sample"] if i + 1 < len(transients) else len(pcm)
        if stop - start < 0.04 * RATE or not start or attack.get("quiet"):
            continue
        t = start / RATE
        begin, mid, end = np.searchsorted(
            times, [t - 0.04, min(t + 0.05, stop / RATE), min(t + 0.12, stop / RATE)]
        )
        if begin >= mid:
            continue
        rise = activations["onset"][begin:mid].max(axis=0)
        note = activations["note"][np.searchsorted(times, t) : end].max(axis=0, initial=0)
        obs = observations.get(attack["onset_us"])
        source = round(attack["midi"] - shift) if "midi" in attack else None
        keys = {int(k) + 21 for k in np.flatnonzero((rise >= 0.45) & (note >= 0.18)) if k + 21 <= 56}
        if source is not None:
            keys.add(source)
        if (
            attack.get("reason") == "no_pitch_support"
            and attack["energy_rise"] >= 3
            and attack["treble_rise"] >= 6
        ):
            peak = low_peak(pcm, start, stop, a4)
            if peak:
                keys.add(peak)
        for key in sorted(keys):
            if not 21 <= key <= 56:
                continue
            change = harmonic_change(pcm, start, stop, midi_frequency(key, a4), periods=periods)
            if not change:
                continue
            yield (
                attack,
                obs,
                dict(
                    change,
                    midi=round(attack["midi"]) if key == source else round(key + shift),
                    onset=float(rise[key - 21]),
                    note=float(note[key - 21]),
                    primary=key == source,
                    stop=stop,
                    base_note=float(note[source - 21]) if source is not None and 21 <= source <= 108 else 0,
                ),
            )


def decision(attack, observation, candidate):
    """A neural onset cannot replace independent renewal of the harmonic series."""
    rise = candidate["onset"]
    if observation:
        if (
            candidate["primary"]
            and attack["status"] == "ambiguous"
            and rise < 0.4
            and candidate["gain"] < 1
            and candidate["renewed"] <= 2
        ):
            return "tail"
        if (
            candidate["midi"] - round(observation["midi"]) == 12
            and rise >= 0.5
            and candidate["note"] >= 0.4
            and candidate["base_note"] < 0.18
            and candidate["fresh"]
            and candidate["gain"] >= 2
            and candidate["odd"] >= 3
        ):
            return "octave"
        return None
    reason = attack.get("reason")
    if candidate["renewed"] < 5 or candidate["odd"] < 3 or candidate["gain"] < 1.1:
        return None
    if reason == "sustained_pitch" and rise >= 0.5:
        if (
            candidate["primary"]
            and candidate["fresh"]
            and candidate["gain"] >= 2
            and candidate["note"] >= 0.18
        ):
            return "repeat"
        distance = abs(candidate["midi"] - round(attack["midi"]))
        if (
            not candidate["primary"]
            and candidate["note"] >= 0.5
            and distance >= 3
            and distance not in (12, 19, 24, 28, 31)
        ):
            return "masked_change"
    if (
        reason == "weak_change"
        and candidate["primary"]
        and rise >= 0.5
        and candidate["note"] >= 0.35
        and candidate["gain"] >= 1.6
    ):
        return "weak_change"
    if (
        reason == "no_pitch_support"
        and candidate["fresh"]
        and candidate["gain"] >= 2
        and candidate["renewed"] >= 7
    ):
        if rise >= 0.5 and candidate["note"] >= 0.4 and attack["energy_rise"] >= 1.8:
            return "masked_onset"
        if candidate["fundamental"] >= 0.45 and attack["energy_rise"] >= 3 and attack["treble_rise"] >= 6:
            return "low_peak"
    return None


def bass_checks(
    pcm, times, activations, features, *, pitch_scale=1.0, time_scale=1.0, cancel=None, periods=7
):
    """Keep a single explanation per transient. Competing pitches stay unresolved."""
    by_time = {}
    for attack, observation, candidate in measurements(
        pcm, times, activations, features, pitch_scale=pitch_scale, cancel=cancel, periods=periods
    ):
        kind = decision(attack, observation, candidate)
        if kind is None:
            continue
        stop = candidate.pop("stop")
        by_time.setdefault(attack["onset_us"], []).append(
            {
                **candidate,
                "rule": kind,
                "onset_us": attack["onset_us"],
                "offset_us": features["start_us"] + round(stop / RATE * time_scale * 1e6),
            }
        )
    return [values[0] for values in by_time.values() if len(values) == 1]


def refine_bass(features, report, track, fret_count, mode):
    """Build a new observation list, keeping raw DSP and cached evidence reusable."""
    from .model_audio import is_playable, model_polyphonic, next_observation_id

    if (
        "bass_changes" in features
        or not report
        or report.get("status") != "ready"
        or not report.get("bass_checks")
        or mode == "chords"
        or min(track["tuning"]) + track["capo"] > 33
        or (mode == "auto" and model_polyphonic(report, track, fret_count))
    ):
        return features
    source = features["observations"]
    by_time = {o["onset_us"]: o for o in source}
    timeline = sorted(by_time)
    index = next_observation_id(source)
    attacks = {a["onset_us"]: a for a in features["attack_candidates"]}
    changes = []
    for check in report["bass_checks"]:
        t, m, rule = check["onset_us"], check["midi"], check["rule"]
        old = by_time.get(t)
        if not is_playable(m, track, fret_count):
            continue
        left = bisect_left(timeline, t)
        right = bisect_right(timeline, t)
        prior = by_time[timeline[left - 1]] if left else None
        following = by_time[timeline[right]] if right < len(timeline) else None
        if rule == "tail":
            if old and prior and round(prior["midi"]) == m and t - prior["onset_us"] <= 500000:
                del by_time[t]
                timeline.pop(left)
                changes.append(check)
            continue
        # A noisy low fundamental without a strong model onset needs
        # support on both sides. Do not create notes at a release.
        if rule == "low_peak" and (
            not prior or not following or max(t - prior["onset_us"], following["onset_us"] - t) > 350000
        ):
            continue
        if old is None:
            if prior and (t - prior["onset_us"] < 60000 or (round(prior["midi"]) == m and rule != "repeat")):
                continue
            if following:
                delta = following["onset_us"] - t
                if delta < 60000:
                    continue
                if delta < 155000 and abs(following["midi"] - m) < 0.6:
                    # A brief late pitch fragment may belong to the earlier model onset.
                    if following["offset_us"] - following["onset_us"] >= 60000 or not check["fresh"]:
                        continue
                    del by_time[following["onset_us"]]
                    timeline.pop(right)
            timeline.insert(left, t)
        evidence = {**attacks[t], "status": "ambiguous", "bass_rule": rule, "renewed": check["renewed"]}
        evidence.pop("reason", None)
        end = old["offset_us"] if old else check["offset_us"]
        by_time[t] = {
            **(old or {}),
            "id": old["id"] if old else f"obs-{index}",
            "onset_us": t,
            "offset_us": end,
            "midi": m,
            "periodicity": evidence.get("periodicity", 0.0) if check["primary"] else 0.0,
            "spread_cents": old["spread_cents"] if old else 0.0,
            "frames": max(1, round((end - t) / features["step_us"])),
            "alternatives": [m] + ([round(old["midi"])] if old else []),
            "onset_strength": evidence["novelty"],
            "attack_evidence": evidence,
            "model_evidence": {
                "confidence": "weak",
                "note_activation": check["note"],
                "onset_activation": check["onset"],
                "model_ids": [],
            },
        }
        if old is None:
            index += 1
        changes.append(check)

    ordered = [by_time[t] for t in timeline]
    for i in range(len(ordered) - 1):
        if ordered[i]["offset_us"] > ordered[i + 1]["onset_us"]:
            ordered[i] = {**ordered[i], "offset_us": ordered[i + 1]["onset_us"]}
    return {**features, "observations": ordered, "bass_changes": changes}
