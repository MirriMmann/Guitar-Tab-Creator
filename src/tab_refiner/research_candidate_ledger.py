"""Research spike: source-aware, non-destructive ranking at a proposed attack.

This module is deliberately not wired into production transcription/export.
Only existing fusion costs are used; there is no acceptance or strong status.
"""

from __future__ import annotations

import math

from .fusion import candidate_states

WINDOW_US = 100_000
AGREEMENT_US = 50_000


def _video_evidence(video, fret_count):
    if not video:
        return {"weight": 0.0}
    lo, hi, weight = (video.get(k) for k in ("min_fret", "max_fret", "weight"))
    if (
        type(lo) is not int
        or type(hi) is not int
        or not 0 <= lo <= hi <= fret_count
        or hi - lo > 8
        or not isinstance(weight, (float, int))
        or not math.isfinite(weight)
        or not 0 < weight <= 0.5
    ):
        return {"weight": 0.0}
    return {"min_fret": lo, "max_fret": hi, "weight": float(weight), "source": "automatic_visible_range"}


def rank_candidates(basic_pitch, classical, time_us, *, tuning, fret_count, capo=0, video=None):
    """Return all playable hypotheses with explicit provenance and review state.

    A BP-supported pitch ranks before a classical-only pitch, but the latter is
    retained. Within a source tier the original soft range and time costs rank
    alternatives. Corroboration only breaks equal-cost ties. Video never creates
    a pitch, asserts physical contact, removes a pair, or authorizes application.
    """
    if type(time_us) is not int or time_us < 0:
        raise ValueError("invalid source time")
    if not 1 <= len(tuning) <= 6 or any(type(p) is not int or not 0 <= p <= 127 for p in tuning):
        raise ValueError("invalid tuning")
    if type(fret_count) is not int or type(capo) is not int or not 0 <= capo <= fret_count <= 36:
        raise ValueError("invalid instrument range")
    matches = {}
    excluded = []
    for source, events in (("basic_pitch", basic_pitch), ("classical", classical)):
        for i, event in enumerate(events):
            onset, midi = event.get("onset_us"), event.get("midi")
            if type(onset) is not int or onset < 0 or abs(onset - time_us) > WINDOW_US:
                continue
            if not isinstance(midi, (int, float)) or not math.isfinite(midi):
                excluded.append({"source": source, "onset_us": onset, "reason": "unknown_pitch"})
                continue
            pitch = round(midi)
            w = {
                "source": source,
                "onset_us": onset,
                "midi": pitch,
                "event_id": str(event.get("id", f"{source}:{i}")),
            }
            if not any(0 <= pitch - open_pitch - capo <= fret_count - capo for open_pitch in tuning):
                excluded.append({**w, "reason": "unplayable_pitch"})
                continue
            matches.setdefault(pitch, []).append(w)
    if not matches:
        return {
            "candidates": [],
            "excluded": excluded,
            "review_required": True,
            "status": "unresolved",
            "review_reasons": ["no_playable_acoustic_candidate"],
        }
    evidence = {}
    for p, w in matches.items():
        model = [x for x in w if x["source"] == "basic_pitch"]
        dsp = [x for x in w if x["source"] == "classical"]
        primary = model or dsp
        cost = min(abs(x["onset_us"] - time_us) for x in primary) / WINDOW_US
        corroborated = any(abs(a["onset_us"] - b["onset_us"]) <= AGREEMENT_US for a in model for b in dsp)
        evidence[p] = {
            "tier": 0 if model else 1,
            "audio_cost": cost,
            "corroborated": corroborated,
            "sources": [s for s, l in (("basic_pitch", model), ("classical", dsp)) if l],
            "witnesses": sorted(w, key=lambda x: (x["onset_us"], x["source"], x["event_id"])),
        }
    order = sorted(evidence, key=lambda p: (evidence[p]["tier"], evidence[p]["audio_cost"], p))
    costs = {p: evidence[p]["audio_cost"] for p in order}
    heard = order[0]
    state = {
        "selected_track": 0,
        "fret_count": fret_count,
        "score": {"tracks": [{"index": 0, "tuning": list(tuning), "capo": capo}]},
    }
    group = {"base_midi": heard, "string": None, "fret": 0, "members": []}
    states = candidate_states(
        state,
        group,
        {"midi": heard, "periodicity": 1.0},
        _video_evidence(video, fret_count),
        pitch_costs=costs,
    )
    notes = []
    for i, n in enumerate(states):
        if n["kind"] == "note":
            e = evidence[n["midi"]]
            notes.append((i, {**n, **e}))
    notes.sort(key=lambda pair: (pair[1]["tier"], pair[1]["cost"], not pair[1]["corroborated"], pair[0]))
    candidates = [n for _, n in notes]
    reasons = []
    if len(evidence) > 1:
        reasons.append("multiple_pitch_hypotheses")
    if len(candidates) > len(evidence):
        reasons.append("multiple_fingerings")
    if any(not x["corroborated"] for x in evidence.values()):
        reasons.append("unconfirmed_acoustic_hypotheses")
    if excluded:
        reasons.append("excluded_observations_retained")
    if not reasons:
        reasons.append("review_before_application")
    return {
        "candidates": candidates,
        "excluded": excluded,
        "review_required": True,
        "status": "candidate_review" if candidates else "unresolved",
        "review_reasons": reasons,
    }
