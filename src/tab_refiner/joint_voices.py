"""Compare simultaneous voices inside a measured attack with existing positions fixed."""

import numpy as np
from scipy.optimize import nnls
from scipy.signal import find_peaks

RATE = 22050
PARTIALS = np.arange(1, 9)
# Keep the upper partials of even the highest Basic Pitch fundamental.
BANDS = np.arange(21, 145)
TEMPLATES = np.zeros((len(BANDS), 88))
for _key in range(88):
    TEMPLATES[_key + np.rint(12 * np.log2(PARTIALS)).astype(int), _key] = PARTIALS**-0.75


def spectrum(pcm, start, end):
    samples = pcm[max(0, round(start * RATE)) : max(0, round(end * RATE))]
    if len(samples) < 1024:
        return np.zeros(len(BANDS))
    amplitudes = np.abs(np.fft.rfft(samples * np.hanning(len(samples)), n=16384)) / len(samples)
    peaks = find_peaks(amplitudes)[0]
    frequencies = peaks * RATE / 16384
    bins = np.rint(12 * np.log2(frequencies / 440) + 69).astype(int)
    keep = (bins >= 21) & (bins <= BANDS[-1])
    result = np.zeros(len(BANDS))
    np.maximum.at(result, bins[keep] - 21, amplitudes[peaks[keep]])
    return result


def residual(signal, keys):
    if not keys:
        return float(signal @ signal)
    basis = TEMPLATES[:, keys]
    try:
        return float(nnls(basis, signal)[1] ** 2)
    except RuntimeError:
        # No convergence is not evidence of an additional voice.
        return None


def measure(pcm, times, note, onset, start, end, candidates, events, shift, master):
    """Measure the extra energy explained beyond the strongest voices in both windows."""
    if end - start < 0.24 or not any(p["confidence"] == "strong" for p in candidates):
        return []
    late_end = min(start + 0.52, end)
    sustain = (times >= start + 0.11) & (times < min(late_end, start + 0.40))
    gate = (times >= start - 0.055) & (times < start + 0.20)
    if not sustain.any() or not gate.any():
        return []
    active = note[sustain].mean(axis=0)
    rise = onset[gate].max(axis=0)
    before = spectrum(pcm, start - 0.24, start)
    windows = (spectrum(pcm, start + 0.035, start + 0.21), spectrum(pcm, start + 0.16, late_end))
    peaks = [w / max(1e-10, float(w.max())) for w in windows]
    strong = [p["source_midi"] - 21 for p in candidates if p["confidence"] == "strong"]
    base = sorted(strong, key=lambda k: -active[k])[:6]
    losses = [residual(w, base) for w in peaks]
    left = master(round((start - 0.055) * 1e6))
    right = master(round((start + 0.20) * 1e6))
    nearby = [e for e in events if left <= e["onset_us"] < right]
    rows = []
    for key in np.flatnonzero((active >= 0.09) & (rise >= 0.14)):
        k = int(key)
        level = max(w[k] for w in windows)
        if level <= 1e-8 or max(p[k] for p in peaks) < 0.006:
            continue
        others = [j for j in base if j != k]
        gains = []
        for w, baseline in zip(peaks, losses, strict=True):
            loss = residual(w, others) if k in base else baseline
            joint = baseline if k in base else residual(w, [*others, k])
            if loss is None or joint is None:
                gains.append(0.0)
            else:
                gains.append(max(0.0, (loss - joint) / max(1e-10, float(w @ w))))
        midi = round(k + 21 + shift)
        matches = [e for e in nearby if e["source_midi"] == k + 21]
        odd = sum(peaks[1][k + j] >= 0.02 for j in (19, 28, 34))
        rows.append(
            {
                "odd": int(odd),
                "midi": midi,
                "source_midi": k + 21,
                "note_activation": float(active[k]),
                "onset_activation": float(rise[k]),
                "early": float(peaks[0][k]),
                "late": float(peaks[1][k]),
                "growth": float(level / max(1e-9, before[k])),
                "gain": gains,
                "model_ids": [e["model_id"] for e in matches],
                "offset_us": min(
                    master(round(end * 1e6)),
                    max((e["offset_us"] for e in matches), default=master(round(late_end * 1e6))),
                ),
            }
        )
    return rows


def reinforced(row):
    return (
        row["note_activation"] >= 0.15
        and row["onset_activation"] >= 0.22
        and row["late"] >= 0.01
        and row["growth"] >= 1.5
        and row["gain"][1] >= 0.005
    )


def repeated_voices(attacks, index):
    group = attacks[index]

    def support(g):
        return {p["midi"] for p in g["pitches"] if p["confidence"] in ("strong", "weak")}

    shared = set()
    for neighbor in attacks[max(0, index - 1) : index + 2]:
        if neighbor is group or abs(group["onset_us"] - neighbor["onset_us"]) > 3_000_000:
            continue
        if len(support(group) & support(neighbor)) >= 2:
            shared.update(v["midi"] for v in neighbor.get("voices", []) if reinforced(v))
    return shared


def reason(v, anchors, repeated, opened, events):
    """Require evidence independent of the chosen position and previous sustain."""
    if v["growth"] < 1.5:
        return None
    m = v["midi"]
    if len(anchors) >= 3:
        if m in repeated and reinforced(v):
            return "repeated_strum"
        if (
            m in opened
            and v["onset_activation"] >= 0.34
            and min(v["early"], v["late"]) >= 0.10
            and min(v["gain"]) >= 0.02
        ):
            return "sustained_open"
    if v["note_activation"] < 0.30 or not v["model_ids"] or v["late"] < 0.015:
        return None
    for anchor in anchors:
        if not anchor["model_ids"] or anchor["note_activation"] < 0.30 or anchor["late"] < 0.03:
            continue
        delta = m - anchor["midi"]
        if abs(delta) < 3:
            continue
        for i in anchor["model_ids"]:
            for j in v["model_ids"]:
                a, b = events[i], events[j]
                delay = b["onset_us"] - a["onset_us"]
                overlap = min(a["offset_us"], b["offset_us"]) - max(a["onset_us"], b["onset_us"])
                if overlap < 160_000:
                    continue
                # A loud upper octave alone can be a partial. A separate delayed
                # lower onset also needs energy outside the upper harmonic series.
                if (
                    delta == -12
                    and 55_000 <= delay <= 145_000
                    and v["odd"] >= 2
                    and v["onset_activation"] >= 0.24
                ):
                    return "delayed_bass"
                if (
                    abs(delta) not in (12, 19, 24, 28, 31, 34, 36)
                    and abs(delay) <= 75_000
                    and v["onset_activation"] >= 0.35
                    and min(v["gain"]) >= 0.01
                    and min(v["early"], anchor["early"]) >= 0.02
                ):
                    return "independent_voice"
    return None


def proposals(attacks, index, notes, track, events):
    group = attacks[index]
    existing = {n["midi"] for n in notes}
    opened = {m + track["capo"] for m in track["tuning"]}
    anchors = [v for v in group["voices"] if v["midi"] in existing]
    repeated = repeated_voices(attacks, index)
    for voice in group["voices"]:
        m = voice["midi"]
        if m in existing or m < min(opened):
            continue
        rule = reason(voice, anchors, repeated, opened, events)
        if rule is not None:
            yield {**voice, "joint_support": rule, "confidence": "weak", "onset_us": notes[0]["onset_us"]}


def refine_groups(notes, excluded, report, state, track, locked, cancel, *, locked_attacks=frozenset()):
    """Complete measured groups only. Existing pitches and strings remain fixed."""
    from .audio import check_cancel
    from .fusion import candidate_states, search_paths
    from .model_audio import next_observation_id

    if not notes or not any(g.get("voices") for g in report["attacks"]):
        return False
    groups = {}
    measured = {}
    for n in notes:
        groups.setdefault(n["onset_us"], []).append(n)
        measured[n.get("attack_group") or n["observation_id"]] = n["onset_us"]
    events = {e["model_id"]: e for e in report["events"]}
    next_id = next_observation_id([{"id": n["observation_id"]} for n in [*notes, *excluded]])
    added = False
    used_onsets = set()
    for i, group in enumerate(report["attacks"]):
        if not group.get("voices") or group["id"] in locked_attacks:
            continue
        check_cancel(cancel)
        t = measured.get(group["id"], measured.get(group["classical_id"]))
        if t is None or t in used_onsets:
            continue
        peers = groups[t]
        if len(peers) >= len(track["tuning"]) or any(n.get("source_event_id") in locked for n in peers):
            continue
        visual = peers[0]["visual"]
        frets = [n["fret"] for n in peers if n["fret"]]
        segments = []
        for voice in proposals(report["attacks"], i, peers, track, events):
            midi = voice["midi"]
            end = voice["offset_us"]
            if end - t < 60_000:
                continue
            occupied = {n["string"] for n in notes if n["onset_us"] < end and t < n["offset_us"]}
            neutral = {"base_midi": midi, "string": None, "fret": 0, "members": []}
            choices = candidate_states(
                state, neutral, {"midi": midi, "periodicity": 0}, visual, pitch_costs={midi: 0.0}
            )
            positions = []
            for c in choices:
                if c["kind"] != "note" or c["string"] in occupied:
                    continue
                fret = c["fret"]
                if fret and frets and max(*frets, fret) - min(*frets, fret) > 5:
                    continue
                if voice["joint_support"] == "repeated_strum" and not frets and fret > 5:
                    continue
                if voice["joint_support"] == "sustained_open" and fret:
                    continue
                c["components"]["position"] = 0.025 * fret
                c["cost"] = sum(c["components"].values())
                positions.append(c)
            if positions:
                segments.append(
                    {
                        "onset_us": t,
                        "offset_us": end,
                        "attack_group": group["id"],
                        "model_evidence": voice,
                        "candidates": [*positions, {"kind": "unknown", "cost": 0.84, "components": {}}],
                    }
                )
        if not segments:
            continue
        path = search_paths(segments, cancel)[0]
        chosen = [
            s["candidates"][step["candidate_index"]] for s, step in zip(segments, path["steps"], strict=True)
        ]
        strings = {c["string"] for c in chosen if c["kind"] == "note"}
        for s, c in zip(segments, chosen, strict=True):
            if c["kind"] != "note":
                continue
            alternatives = [
                {k: o[k] for k in ("midi", "string", "fret")}
                for o in s["candidates"]
                if o["kind"] == "note" and o["string"] not in strings
            ]
            for n in peers:
                n["attack_group"] = group["id"]
                review = n.get("review")
                if review:
                    review["alternatives"] = [x for x in review["alternatives"] if x["string"] not in strings]
            notes.append(
                {
                    **{k: v for k, v in s.items() if k != "candidates"},
                    **{k: c[k] for k in ("midi", "string", "fret")},
                    "observation_id": f"obs-{next_id}",
                    "source_event_id": None,
                    "primary_midi": c["midi"],
                    "pitch_disagreement": False,
                    "cost_components": c["components"],
                    "attack_evidence": peers[0]["attack_evidence"],
                    "visual": visual,
                    "alternatives": alternatives,
                    "review": {"reasons": ["model_weak"], "alternatives": alternatives},
                }
            )
            next_id += 1
            added = True
            used_onsets.add(t)
            excluded[:] = [
                e
                for e in excluded
                if not (e.get("primary_midi") == c["midi"] and e["onset_us"] in (group["onset_us"], t))
            ]
    if added:
        notes.sort(key=lambda n: n["onset_us"])
    return added
