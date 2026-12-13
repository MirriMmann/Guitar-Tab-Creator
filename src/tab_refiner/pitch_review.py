"""Measured pitch alternatives and explicit fingering constraints, never video contact."""

from collections import Counter
from statistics import median


def fingering_candidates(midi, group, state):
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    choices = []
    for string, open_midi in enumerate(track["tuning"], 1):
        fret = midi - open_midi - track["capo"]
        if not 0 <= fret <= state["fret_count"]:
            continue
        reasons = []
        for member in group["members"]:
            locks = member["locked_fields"]
            if "pitch" in locks:
                reasons.append("Высота закреплена вручную")
            if "string" in locks and string != member["string"]:
                reasons.append(f"Закреплена струна {member['string']}")
            if "fret" in locks and fret != member["fret"]:
                reasons.append(f"Закреплён лад {member['fret']}")
        choices.append(
            {
                "string": string,
                "fret": fret,
                "midi": midi,
                "physical_fret": fret + track["capo"],
                "open_string": fret == 0,
                "blocked_reasons": list(dict.fromkeys(reasons)),
                "status": "requires_manual_choice",
            }
        )
    return sorted(choices, key=lambda c: (c["string"] != group["string"], abs(c["fret"] - group["fret"])))


def pitch_hypotheses(observation, frames, group, state):
    primary = round(observation["midi"])
    harmonic = Counter(round(f["harmonic_midi"]) for f in frames if f.get("harmonic_midi") is not None)
    measured = [m for m, count in harmonic.most_common(2) if count >= max(5, len(frames) * 0.1)]
    midis = list(dict.fromkeys([primary, *observation.get("alternatives", [])[:3], *measured]))[:5]
    result = []
    for midi in midis:
        candidates = []
        for frame in frames:
            near = [
                c
                for c in frame.get("candidates", [])
                if c["midi"] is not None and abs(c["midi"] - midi) < 0.6
            ]
            if near:
                candidates.append(max(near, key=lambda c: c["score"]))
        supported = [
            c
            for c in candidates
            if c["periodicity"] >= 0.9 and (c["score"] >= 0.65 or c.get("lower_octave_evidence"))
        ]
        coverage = len(supported) / max(1, len(frames))
        harmonic_support = median(c["harmonic"] for c in supported) if supported else 0
        # This is one PCM source, not independent agreement or a probability.
        manual_supported = len(supported) >= 8 and coverage >= 0.5 and harmonic_support >= 0.08
        result.append(
            {
                "midi": midi,
                "primary": midi == primary,
                "source": "trajectory" if midi == primary else "measured_candidates",
                "yin_coverage": round(coverage, 4),
                "harmonic_peak_coverage": round(harmonic[midi] / max(1, len(frames)), 4),
                "harmonic_support": round(harmonic_support, 4),
                "manual_supported": manual_supported,
                "fingerings": fingering_candidates(midi, group, state),
            }
        )
    result.append({"midi": None, "source": "unknown", "fingerings": [], "manual_supported": False})
    return result


def review_choices(hypotheses, uncertain, hard_blocked):
    choices = []
    for hypothesis in hypotheses:
        if hypothesis["midi"] is None or hard_blocked:
            continue
        primary = hypothesis["primary"]
        confirmation = not primary or uncertain
        if confirmation and not hypothesis["manual_supported"]:
            continue
        choices.extend(
            {**c, "requires_pitch_confirmation": confirmation}
            for c in hypothesis["fingerings"]
            if not c["blocked_reasons"]
        )
    return choices
