"""Associate model pitch evidence with measured attacks, including simultaneous notes."""

from bisect import bisect_left, bisect_right
from itertools import pairwise

import numpy as np
from scipy.signal import find_peaks

from .joint_voices import measure
from .note_gaps import independent_attack
from .spectral_attacks import mark_spectral_attacks

MATCH_US = 50_000
STRUM_US = 75_000
MIN_NOTE_US = 60_000
CHORD_POOL = 12
STRONG_NOTE = 0.25
WEAK_NOTE = 0.13


def is_playable(midi, track, fret_count):
    return any(0 <= midi - pitch - track["capo"] <= fret_count - track["capo"] for pitch in track["tuning"])


def attack_times(features):
    """Prefer independently measured spectral resets, preserving separate DSP attacks."""
    observations = features.get("observations", [])
    candidates = [
        {"onset_us": o["onset_us"], "observation": o, "transient": o.get("attack_evidence", {})}
        for o in observations
    ]
    for attack in features.get("attack_candidates", []):
        if (
            attack.get("kind") != "clip_boundary"
            and not attack.get("quiet", False)
            and (attack.get("energy_rise", 0) >= 1.8 or attack.get("treble_rise", 0) >= 2.8)
        ):
            candidates.append({"onset_us": attack["onset_us"], "observation": None, "transient": attack})
    groups = []
    for candidate in sorted(candidates, key=lambda x: x["onset_us"]):
        previous = groups[-1] if groups else None
        observed = candidate["observation"]
        supported = observed is not None and independent_attack(observed)
        previous_observation = previous["observation"] if previous else None
        previous_supported = previous_observation is not None and independent_attack(previous_observation)
        if (
            previous is None
            or candidate["onset_us"] - previous["onset_us"] > STRUM_US
            or (supported and previous_supported)
        ):
            groups.append(dict(candidate))
            continue
        if previous_observation is None or (supported and not previous_supported):
            previous["observation"] = observed
        if candidate["transient"].get("energy_rise", 0) > previous["transient"].get("energy_rise", 0):
            previous["transient"] = candidate["transient"]
    return groups


def fundamental_peaks(pcm, start, end):
    first, last = max(0, round((start + 0.025) * 22050)), min(len(pcm), round(end * 22050))
    samples = pcm[first:last]
    if len(samples) < 512:
        return np.zeros(88)
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples)), n=32768))
    frequencies = np.arange(len(spectrum)) * 22050 / 32768
    peaks, _ = find_peaks(spectrum)
    maximum = max(float(spectrum.max()), 1e-12)
    strengths = []
    for midi in range(21, 109):
        frequency = 440 * 2 ** ((midi - 69) / 12)
        nearby = peaks[
            (frequencies[peaks] >= frequency * 2 ** (-0.45 / 12))
            & (frequencies[peaks] <= frequency * 2 ** (0.45 / 12))
        ]
        strengths.append(float(max(spectrum[nearby], default=0) / maximum))
    return np.asarray(strengths)


def summarize_model(pcm, activations, profiles, features, *, time_scale=1.0, pitch_scale=1.0, cancel=None):
    """Keep model activations distinct from YIN periodicity and measured attacks."""
    from .audio import check_cancel
    from .basic_pitch_onnx import frame_times

    note, onset = activations["note"], activations["onset"]
    if note.ndim != 2 or note.shape != onset.shape or note.shape[1] != 88:
        raise ValueError("Неверная форма активаций Basic Pitch")
    if not np.isfinite(note).all() or not np.isfinite(onset).all():
        raise ValueError("Некорректные значения активаций Basic Pitch")
    times = frame_times(len(note))
    origin = features["start_us"]
    shift = 12 * np.log2(pitch_scale)

    def master(t):
        return round(origin + t * time_scale)

    events = []
    for profile in ("default", "short"):
        for candidate in profiles[profile]:
            midi = round(candidate["midi"] + shift)
            start = master(candidate["onset_us"])
            if any(e["midi"] == midi and abs(e["onset_us"] - start) <= 30_000 for e in events):
                continue
            events.append(
                {
                    **candidate,
                    "model_id": f"model-{len(events)}",
                    "profile": profile,
                    "source_midi": candidate["midi"],
                    "midi": midi,
                    "onset_us": start,
                    "offset_us": master(candidate["offset_us"]),
                }
            )
    events.sort(key=lambda e: (e["onset_us"], e["midi"]))

    mark_spectral_attacks(pcm, features, events, time_scale, pitch_scale, cancel)
    groups = attack_times(features)
    attacks = []
    for i, group in enumerate(groups):
        if cancel is not None:
            check_cancel(cancel)
        start = group["onset_us"]
        source_time = (start - origin) / time_scale / 1e6
        next_time = (
            (groups[i + 1]["onset_us"] - origin) / time_scale / 1e6
            if i + 1 < len(groups)
            else len(pcm) / 22050
        )
        sustain_end = min(source_time + 0.35, next_time)
        onset_mask = (times >= source_time - 0.055) & (times <= min(source_time + 0.14, next_time))
        note_mask = (times >= source_time + 0.025) & (times < sustain_end)
        if not np.any(onset_mask) or not np.any(note_mask):
            continue
        onset_strength = onset[onset_mask].max(axis=0)
        note_strength = note[note_mask].mean(axis=0)
        peaks = fundamental_peaks(pcm, source_time, min(source_time + 0.26, next_time))
        candidates = []
        for index, (onset_value, note_value, peak) in enumerate(
            zip(onset_strength, note_strength, peaks, strict=True)
        ):
            source_midi = index + 21
            midi = round(source_midi + shift)
            matching = [e for e in events if e["midi"] == midi and abs(e["onset_us"] - start) <= 110_000]
            strong = note_value >= STRONG_NOTE and onset_value >= 0.24 and (peak >= 0.003 or matching)
            weak = note_value >= WEAK_NOTE and onset_value >= 0.24 and peak >= 0.006
            spectral = note_value >= 0.10 and onset_value >= 0.15 and peak >= 0.012
            if not (strong or weak or spectral):
                continue
            confidence = "strong" if strong else "weak" if weak else "spectral"
            end_time = min(next_time, max(source_time + 0.10, sustain_end))
            if matching:
                offset = min(master(round(next_time * 1e6)), max(e["offset_us"] for e in matching))
            else:
                # Record the measured activation end until the next independent attack.
                last = np.flatnonzero((times >= source_time) & (times < next_time) & (note[:, index] >= 0.15))
                if len(last):
                    end_time = min(next_time, max(end_time, float(times[last[-1]]) + 256 / 22050))
                offset = master(round(end_time * 1e6))
            if offset - start < MIN_NOTE_US:
                continue
            candidates.append(
                {
                    "midi": midi,
                    "source_midi": source_midi,
                    "onset_us": start,
                    "offset_us": offset,
                    "note_activation": float(note_value),
                    "onset_activation": float(onset_value),
                    "fundamental_peak": float(peak),
                    "confidence": confidence,
                    "model_ids": [e["model_id"] for e in matching],
                }
            )
        strong_midis = [p["midi"] for p in candidates if p["confidence"] == "strong"]
        for candidate in candidates:
            midi = candidate["midi"]
            harmonic = any(
                abs(midi - lower - 12 * np.log2(h)) <= 0.65
                for lower in strong_midis
                if lower < midi
                for h in (2, 3, 4, 5, 6)
            )
            candidate["harmonic_overlap"] = harmonic
            if harmonic and candidate["confidence"] == "spectral":
                candidate["confidence"] = "weak_harmonic"
        attacks.append(
            {
                "id": f"attack-{i}",
                "voices": measure(
                    pcm, times, note, onset, source_time, next_time, candidates, events, shift, master
                ),
                "onset_us": start,
                "transient": group["transient"],
                "classical_id": group["observation"]["id"] if group["observation"] is not None else None,
                "pitches": sorted(candidates, key=lambda c: (-c["note_activation"], -c["onset_activation"])),
            }
        )
    for left, right in pairwise(attacks):
        strong_left = {p["midi"] for p in left["pitches"] if p["confidence"] == "strong"}
        strong_right = {p["midi"] for p in right["pitches"] if p["confidence"] == "strong"}
        overlap = strong_left & strong_right
        if not overlap or len(overlap) / len(strong_left | strong_right) < 0.5:
            continue
        for group, neighbor in ((left, right), (right, left)):
            supporting = {
                p["midi"]
                for p in neighbor["pitches"]
                if p["confidence"] in ("strong", "weak", "weak_harmonic")
                or (
                    p["note_activation"] >= 0.105
                    and p["onset_activation"] >= 0.30
                    and p["fundamental_peak"] >= 0.012
                )
            }
            for pitch in group["pitches"]:
                if pitch["midi"] in supporting:
                    pitch["repeated_support"] = True
                elif pitch["confidence"] == "weak" and pitch["note_activation"] <= 0.20:
                    pitch["repeat_unconfirmed"] = True
    report = {"events": events, "attacks": attacks}
    if features.get("preprocess", {}).get("fmin", 65) <= 45:
        from .bass_attacks import bass_checks

        report["bass_checks"] = bass_checks(
            pcm, times, activations, features, pitch_scale=pitch_scale, time_scale=time_scale, cancel=cancel
        )
    return report


def model_polyphonic(report, track, fret_count):
    if not report or report.get("status") != "ready":
        return False
    credible, high = 0, False
    for group in report["attacks"]:
        strong = [
            p
            for p in group["pitches"]
            if p["confidence"] == "strong"
            and p["note_activation"] >= 0.28
            and p["onset_activation"] >= 0.35
            and p["model_ids"]
            and is_playable(p["midi"], track, fret_count)
        ]
        pairs = [
            (a, b)
            for i, a in enumerate(strong)
            for b in strong[i + 1 :]
            if abs(a["midi"] - b["midi"]) >= 3
            and all(abs(abs(a["midi"] - b["midi"]) - 12 * np.log2(h)) > 0.7 for h in (2, 3, 4, 5, 6))
        ]
        credible += bool(pairs)
        high |= any(min(a["note_activation"], b["note_activation"]) >= 0.6 for a, b in pairs)
    return high or credible >= max(2, 0.2 * len(report["attacks"]))


def next_observation_id(observations):
    return 1 + max((int(o["id"].split("-")[-1]) for o in observations), default=-1)


def prefer_measured_fundamentals(observations, events, associations, used):
    """Resolve an ambiguous harmonic when both sources support the lower pitch."""
    for obs in observations:
        attack = obs.get("attack_evidence") or {}
        higher = associations.get(obs["id"])
        if (
            higher is None
            or higher["association"] != "agrees"
            or attack.get("status") != "ambiguous"
            or attack.get("pitch_window_coverage", 1) >= 0.55
        ):
            continue
        lower = {
            round(midi)
            for midi in obs["alternatives"]
            if any(abs(higher["midi"] - midi - semitones) < 0.7 for semitones in (12, 19, 24, 28, 31))
        }
        choices = [
            event
            for event in events
            if event["midi"] in lower
            and event["model_id"] not in used
            and abs(event["onset_us"] - higher["onset_us"]) <= 20_000
            and abs(event["onset_us"] - obs["onset_us"]) <= MATCH_US
            and event["onset_activation"] >= 0.5
            and event["activation"] >= max(0.3, 0.9 * higher["activation"])
        ]
        if len({event["midi"] for event in choices}) == 1:
            selected = max(choices, key=lambda event: event["activation"])
            used.add(selected["model_id"])
            associations[obs["id"]] = {**selected, "association": "measured_alternative"}


def mono_associations(features, report, track, fret_count):
    """One-to-one agreement, measured alternatives, corroborated missing attacks."""
    if not report or report.get("status") != "ready":
        return {}, [], []
    observations = features["observations"]
    events = [e for e in report["events"] if is_playable(e["midi"], track, fret_count)]
    used = set()
    associations = {}
    for same_pitch in (True, False):
        possible = []
        for obs in observations:
            if obs["id"] in associations:
                continue
            for model in events:
                if model["model_id"] in used:
                    continue
                delta = abs(obs["onset_us"] - model["onset_us"])
                match = abs(obs["midi"] - model["midi"]) <= 0.5
                alternative = (
                    not match
                    and obs.get("attack_evidence", {}).get("status") == "ambiguous"
                    and any(abs(p - model["midi"]) <= 0.5 for p in obs["alternatives"])
                    and model["onset_activation"] >= 0.5
                )
                if delta <= MATCH_US and (match if same_pitch else alternative):
                    possible.append((delta, obs, model))
        for _, obs, model in sorted(possible, key=lambda x: x[0]):
            if obs["id"] in associations or model["model_id"] in used:
                continue
            associations[obs["id"]] = {
                **model,
                "association": "agrees" if same_pitch else "measured_alternative",
            }
            used.add(model["model_id"])
    prefer_measured_fundamentals(observations, events, associations, used)
    recovered, pending = [], []
    index = next_observation_id(observations)
    for group in report["attacks"]:
        attack = group["transient"]
        if group["classical_id"]:
            continue
        start = group["onset_us"]
        unresolved = []
        for candidate in group["pitches"]:
            if candidate["confidence"] not in ("strong", "weak") or not is_playable(
                candidate["midi"], track, fret_count
            ):
                continue
            model = next(
                (e for e in events if e["model_id"] in candidate["model_ids"] and e["model_id"] not in used),
                None,
            )
            if model is None:
                continue
            identity = f"obs-{index}"
            index += 1
            supported = (
                attack.get("status") == "rejected"
                and attack.get("reason") in ("weak_change", "ambiguous_pitch_without_clear_attack")
                and attack.get("midi") is not None
                and abs(attack["midi"] - model["midi"]) <= 0.5
                and attack.get("periodicity", 0) >= 0.8
                and attack.get("pitch_consensus", 0) >= 0.5
                and attack.get("pitch_window_coverage", 0) >= 0.45
                and model["onset_activation"] >= 0.5
                and all(abs(o["onset_us"] - start) > MATCH_US for o in observations + recovered)
            )
            observation = {
                "id": identity,
                "onset_us": start,
                "offset_us": candidate["offset_us"],
                "midi": candidate["midi"],
                "periodicity": attack.get("periodicity", 0.0),
                "alternatives": [],
                "frames": 0,
                "attack_evidence": {**attack, "status": "ambiguous"},
                "model_evidence": candidate,
            }
            used.add(model["model_id"])
            if supported:
                recovered.append(observation)
                associations[identity] = {**model, "association": "corroborated_transient"}
            else:
                reviewable = (
                    candidate["confidence"] == "strong"
                    and model["onset_activation"] >= 0.5
                    and attack.get("reason")
                    in ("weak_change", "ambiguous_pitch_without_clear_attack", "no_pitch_support")
                    and all(abs(o["onset_us"] - start) > MATCH_US for o in observations + recovered)
                )
                unresolved.append({**observation, "reviewable": reviewable})
        # A spectral transient can have several competing model heights. Keep
        # every candidate in the report and one plausible recovery in the queue.
        eligible = [o for o in unresolved if o["reviewable"]]
        selected = max(eligible, key=lambda o: o["model_evidence"]["note_activation"], default=None)
        pending.extend({**o, "reviewable": o is selected} for o in unresolved)
    return associations, recovered, pending


def single_attacks(features, report, track, fret_count):
    """Keep measured solo attacks on their original path in an otherwise chordal passage."""
    confirmed = {o["id"] for o in features["observations"] if independent_attack(o)}
    singles = set()
    for group in report["attacks"]:
        if group["classical_id"] not in confirmed:
            continue
        strong = [
            p
            for p in group["pitches"]
            if p["confidence"] in ("strong", "weak") and is_playable(p["midi"], track, fret_count)
        ]
        if not any(
            abs(p["midi"] - q["midi"]) >= 3 and abs(p["midi"] - q["midi"]) not in (12, 19, 24, 28, 31, 34, 36)
            for i, p in enumerate(strong)
            for q in strong[i + 1 :]
        ):
            singles.add(group["id"])
    return singles


def chord_observations(features, report, track, fret_count):
    """Measured attack groups with model-supported simultaneous pitch hypotheses."""
    index = next_observation_id(features["observations"])
    observations = []
    for group in report["attacks"]:
        pitches = [p for p in group["pitches"] if is_playable(p["midi"], track, fret_count)]
        strong = [p for p in pitches if p["confidence"] == "strong"]
        if not strong:
            continue
        # Retain weaker measured/model-supported pitches for review and bounded
        # chord selection. They never become YIN observations or confirmations.
        for p in pitches[:CHORD_POOL]:
            identity = f"obs-{index}"
            index += 1
            observations.append(
                {
                    "id": identity,
                    "onset_us": group["onset_us"],
                    "offset_us": p["offset_us"],
                    "midi": p["midi"],
                    "periodicity": 0.0,
                    "alternatives": [],
                    "frames": 0,
                    "attack_group": group["id"],
                    "model_evidence": p,
                    "attack_evidence": {**group["transient"], "status": "ambiguous"},
                }
            )
    return observations


def independent_pitches(cluster):
    """Keep independent voices, suppressing another decode of the same string or its partials."""
    chosen = []
    for event in sorted(cluster, key=lambda e: (e["midi"], -e["activation"])):
        if any(event["midi"] - lower["midi"] in (0, 1, 12, 19, 24, 28, 31) for lower in chosen):
            continue
        chosen.append(event)
    return chosen


def pitch_support(frames, times, event):
    """Recheck the independent pitch track before clearing any review flag."""
    t = event["onset_us"]
    stop = min(event["offset_us"], t + 200_000)
    window = frames[bisect_left(times, t + 20_000) : bisect_left(times, stop)]
    valid = [f for f in window if f["midi"] is not None]
    matching = [f for f in valid if abs(f["midi"] - event["midi"]) <= 0.5]
    if len(matching) < 5:
        return {}
    return {
        "pitch_window_coverage": len(matching) / len(window),
        "pitch_consensus": len(matching) / len(valid),
        "periodicity": float(np.median([f["periodicity"] for f in matching])),
    }


def downweight_weak_voices(observations, clusters):
    # In a dense chord, weak activations with no decoded onset often
    # belong to an overtone of a string that did attack.
    confirmed = {e["model_id"] for cluster in clusters for e in cluster}
    strong_groups = {
        o["attack_group"]
        for o in observations
        if "attack_group" in o
        and o["model_evidence"]["confidence"] == "strong"
        and confirmed.intersection(o["model_evidence"]["model_ids"])
    }
    for obs in observations:
        if obs.get("attack_group") not in strong_groups:
            continue
        candidate = obs["model_evidence"]
        if (
            candidate["confidence"] in ("weak", "weak_harmonic")
            and not candidate["model_ids"]
            and not candidate.get("repeated_support")
        ):
            obs["model_evidence"] = {**candidate, "confidence": "spectral"}


def recover_spectral_attacks(observations, report, supports, pending, track, fret_count, mode, features):
    """Fill isolated gaps in the first draft and update its local supports and queue."""

    for identity, match in list(supports.items()):
        if match["association"] == "measured_alternative" and identity in match.get("lower_series", ()):
            supports[identity] = {**match, "association": "harmonic_conflict"}

    times = sorted(o["onset_us"] for o in observations)
    clusters = []
    for event in report["events"]:
        if "spectral_attack" not in event or not is_playable(event["midi"], track, fret_count):
            continue
        t = event["onset_us"]
        if not clusters or t - clusters[-1][0]["onset_us"] > STRUM_US:
            clusters.append([])
        clusters[-1].append(event)

    if not clusters:
        return []

    downweight_weak_voices(observations, clusters)
    index = next_observation_id(observations + pending + features["observations"])
    frames = features["frames"]
    frame_times = [f["time_us"] for f in frames]
    additions = []
    for cluster in clusters:
        t = cluster[0]["onset_us"]
        last = cluster[-1]["onset_us"]
        if bisect_left(times, t - 100_000) != bisect_right(times, last + 100_000):
            continue
        chosen = independent_pitches(cluster)
        if len(chosen) > len(track["tuning"]) or (mode == "mono" and len(chosen) > 1):
            continue
        group_id = f"spectral-{index}"
        for event in chosen:
            identity = f"obs-{index}"
            index += 1
            attack = {
                "status": "ambiguous",
                "kind": "spectral_attack",
                "onset_us": t,
                **event["spectral_attack"],
            }
            obs = {
                "id": identity,
                "onset_us": t,
                "offset_us": event["offset_us"],
                "midi": event["midi"],
                "periodicity": 0.0,
                "frames": 0,
                "alternatives": [],
                "attack_evidence": attack,
            }
            if len(chosen) == 1:
                attack.update(pitch_support(frames, frame_times, event))
                supports[identity] = {**event, "association": "spectral_attack"}
            else:
                obs["attack_group"] = group_id
                obs["model_evidence"] = {
                    "confidence": "weak",
                    "harmonic_overlap": False,
                    "model_ids": [event["model_id"]],
                    "note_activation": event["activation"],
                    "onset_activation": event["onset_activation"],
                    "midi": event["midi"],
                    "fundamental_peak": attack["fundamental_peak"],
                }
            additions.append(obs)
        pending[:] = [o for o in pending if abs(o["onset_us"] - t) > STRUM_US]
    return additions
