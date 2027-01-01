"""Reviewable fingering paths. A hand range is a soft observation, never contact."""

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from typing import Literal
from uuid import UUID, uuid4

import cv2
import numpy as np
from pydantic import Field, model_validator

from .alignment import draft_groups
from .audio import AudioConfig, check_cancel, extract_features, instrument_fmin
from .automatic_hand import ALGORITHM as AUTO_HAND_ALGORITHM
from .automatic_hand import automatic_range_evidence
from .domain import StrictModel
from .note_gaps import independent_attack
from .pitch_review import pitch_hypotheses
from .vision import (
    Calibration,
    TrackingConfig,
    fit_geometry,
    iter_video,
    load_tracking,
    project_points,
    video_asset,
)

ALGORITHM = "fingering-beam-9.3"
ATTACK_WINDOW_US = 120_000
CONTACT_BONUS = 0.06


class AnalysisConfig(AudioConfig):
    fusion: Literal["off", "manual", "auto"] = "off"
    tracking_id: str | None = None
    video_asset_id: str | None = None
    local_models: bool = False
    recognition: Literal["auto", "mono", "chords"] = "auto"
    techniques: bool = False

    @model_validator(mode="after")
    def require_tracking(self):
        if self.fusion == "manual" and self.tracking_id is None:
            raise ValueError("Для ручной области выберите сохранённый трекинг грифа")
        for identity in (self.tracking_id, self.video_asset_id):
            if identity is not None:
                UUID(identity)
        return self


class HandRange(StrictModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    asset_id: str
    track: int = Field(ge=0)
    start_pts_us: int = Field(ge=0)
    end_pts_us: int = Field(gt=0)
    min_fret: int = Field(ge=0, le=36)
    max_fret: int = Field(ge=0, le=36)

    @model_validator(mode="after")
    def ordered(self):
        UUID(self.id)
        if self.start_pts_us >= self.end_pts_us or self.min_fret > self.max_fret:
            raise ValueError("Начало должно быть раньше конца; лады указаны от меньшего к большему")
        return self


def save_hand_range(state, payload):
    values = state.setdefault("vision", {}).setdefault("hand_ranges", [])
    if "remove_id" in payload:
        if not any(v["id"] == payload["remove_id"] for v in values):
            raise ValueError("Отметка руки не найдена")
        state["vision"]["hand_ranges"] = [v for v in values if v["id"] != payload["remove_id"]]
        return state
    mark = HandRange.model_validate(payload)
    asset = video_asset(state, mark.asset_id)
    if mark.track != state["selected_track"] or mark.max_fret > state["fret_count"]:
        raise ValueError("Проверьте выбранную дорожку и число ладов")
    if mark.end_pts_us > asset["duration_us"]:
        raise ValueError("Отметка выходит за длительность исходного видео")
    existing = next((v for v in values if v["id"] == mark.id), None)
    if existing and (existing["asset_id"], existing["track"]) != (mark.asset_id, mark.track):
        raise ValueError("Отметка принадлежит другому ресурсу или дорожке")
    if any(
        v["id"] != mark.id
        and v["asset_id"] == mark.asset_id
        and v["track"] == mark.track
        and v["start_pts_us"] < mark.end_pts_us
        and mark.start_pts_us < v["end_pts_us"]
        for v in values
    ):
        raise ValueError("Отметки руки одной дорожки не должны перекрываться")
    if len(values) >= 500 and existing is None:
        raise ValueError("Не более 500 отметок руки")
    state["vision"]["hand_ranges"] = sorted(
        [v for v in values if v["id"] != mark.id] + [mark.model_dump()],
        key=lambda v: v["start_pts_us"],
    )
    return state


def context_fingerprint(state, tracking_id, mode="manual"):
    # Audio-only artifacts deliberately do not depend on these annotations.
    return hashlib.sha256(
        json.dumps(
            {
                "algorithm": ALGORITHM,
                "tracking_id": tracking_id,
                "ranges": state.get("vision", {}).get("hand_ranges", []) if mode == "manual" else [],
                "mode": mode,
                "automatic_algorithm": AUTO_HAND_ALGORITHM if mode == "auto" else None,
                "calibrations": state.get("vision", {}).get("calibrations", []),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def fusion_stale(directory, state, fusion):
    if not fusion:
        return False
    try:
        return (
            context_fingerprint(state, fusion["tracking_id"], fusion.get("mode", "manual"))
            != fusion["context_fingerprint"]
            or load_tracking(directory, fusion["tracking_id"], state)["stale"]
        )
    except (ValueError, FileNotFoundError, KeyError):
        return True


def range_evidence(state, tracking, start_us, end_us):
    """Require continuous, valid geometry and one unchanged manual mark over the event.

    Source PTS -> master time is handled by the asset transformation. A moving
    hand during a long note is unknown, rather than a union of incompatible marks.
    """
    asset = video_asset(state, tracking["asset_id"])
    frames = tracking["frames"]
    index = bisect_right([f["time_us"] for f in frames], start_us) - 1
    if index < 0:
        return {"weight": 0.0, "reason": "До начала трекинга"}
    until, selected = start_us, []
    for frame in frames[index:]:
        if frame["time_us"] >= end_us:
            break
        if frame["time_us"] > until or not frame["valid"] or frame["matrix"] is None:
            return {"weight": 0.0, "reason": "Потеря или разрыв трекинга"}
        until = max(until, frame["valid_until_us"])
        selected.append(frame)
    if until < end_us or not selected:
        return {"weight": 0.0, "reason": "За пределами трекинга"}
    source_start = (start_us - asset["offset_us"]) / asset["scale"]
    source_end = (end_us - asset["offset_us"]) / asset["scale"]
    mark = next(
        (
            v
            for v in state.get("vision", {}).get("hand_ranges", [])
            if v["asset_id"] == asset["id"]
            and v["track"] == state["selected_track"]
            and v["start_pts_us"] <= source_start
            and source_end <= v["end_pts_us"]
        ),
        None,
    )
    if mark is None:
        return {"weight": 0.0, "reason": "Нет единой ручной отметки на всём звуке"}
    # Do not extrapolate a calibrated open section of the neck into the hand.
    keys = {c["id"]: c for c in tracking["calibrations"]}
    for frame in selected:
        fit = [f["fret"] for f in keys[frame["calibration_id"]]["frets"] if f["role"] == "fit"]
        if mark["min_fret"] < min(fit) or mark["max_fret"] > max(fit):
            return {"weight": 0.0, "reason": "Область руки вне размеченного участка грифа"}
    return {
        "weight": 1.0,
        "source": "manual_range",
        "mark_id": mark["id"],
        "min_fret": mark["min_fret"],
        "max_fret": mark["max_fret"],
        "reason": f"Рука отмечена на физических ладах {mark['min_fret']}–{mark['max_fret']}; контакт не установлен",
    }


def projected_attack_sample(frames, times, start_us, end_us):
    """Use adjacent projections at the attack without extending them over the note."""
    index = bisect_right(times, start_us) - 1
    if index < 0 or end_us <= start_us or frames[index]["valid_until_us"] <= start_us:
        return None
    pairs = []
    if index + 1 < len(frames) and times[index + 1] < min(end_us, start_us + 80_000):
        pairs.append((frames[index], frames[index + 1]))
    if index and start_us - times[index] <= 55_000:
        pairs.append((frames[index - 1], frames[index]))

    def projected_frets(frame):
        return {(p["finger"], p["physical_fret"]) for p in frame.get("fret_candidates", [])}

    for left, right in pairs:
        key = left["calibration_id"]
        if (
            key is None
            or key != right["calibration_id"]
            or left["valid_until_us"] < right["time_us"]
            or not 0 < right["time_us"] - left["time_us"] <= 150_000
        ):
            continue
        before, after = left.get("raw", {}), right.get("raw", {})
        if right["weight"] and before.get("status") == "candidate":
            return {
                "weight": 0.4,
                "source": "automatic_visible_range",
                "min_fret": right["min_fret"],
                "max_fret": right["max_fret"],
                "contact": right["contact"],
                "reason": "Область руки подтверждена на соседних кадрах у атаки",
                "fret_proximity": {
                    "time_us": right["time_us"],
                    "physical_frets": sorted({p["physical_fret"] for p in right.get("stable_frets", [])}),
                },
                "end_us": min(end_us, right["valid_until_us"]),
            }
        # The rest of the hand may be out of range. A recurrent, in-range tip
        # can support a fret without excluding positions outside its vicinity.
        if before.get("handedness") and before["handedness"] == after.get("handedness"):
            frets = projected_frets(before) & projected_frets(after)
            if frets:
                return {
                    "weight": 0.0,
                    "source": "automatic_fret_proximity",
                    "reason": "Положение отдельных пальцев подтверждено на соседних кадрах у атаки",
                    "fret_proximity": {
                        "time_us": right["time_us"],
                        "physical_frets": sorted({fret for _, fret in frets}),
                    },
                    "end_us": min(end_us, right["valid_until_us"]),
                }
    return None


def automatic_event_evidence(automatic, times, start_us, end_us):
    attack_end = min(end_us, start_us + ATTACK_WINDOW_US)
    near_attack = automatic_range_evidence(automatic, start_us, attack_end, min_samples=2, times=times)
    if near_attack["weight"]:
        result = {
            **near_attack,
            "window": "attack",
            "start_us": start_us,
            "end_us": attack_end,
            "reason": near_attack["reason"] + " у начала звука",
        }
        if automatic.get("detector") == "mediapipe":
            result["detector"] = "mediapipe"
            index = bisect_left(times, start_us)
            for frame in automatic["frames"][index:]:
                if frame["time_us"] >= attack_end:
                    break
                if frame.get("stable_frets"):
                    result["fret_proximity"] = {
                        "time_us": frame["time_us"],
                        "physical_frets": sorted({p["physical_fret"] for p in frame["stable_frets"]}),
                    }
                    break
        return result
    sustained = automatic_range_evidence(automatic, start_us, end_us, times=times)
    if not sustained["weight"] and automatic.get("detector") == "mediapipe":
        sample = projected_attack_sample(automatic["frames"], times, start_us, attack_end)
        if sample:
            return {**sample, "detector": "mediapipe", "window": "attack", "start_us": start_us}
    return {**sustained, "window": "sustain", "start_us": start_us, "end_us": end_us}


def combined_event_evidence(automatic, times, start_us, end_us, fallback=None):
    visual = automatic_event_evidence(automatic, times, start_us, end_us)
    if not visual["weight"] and fallback is not None:
        fallback_times = [f["time_us"] for f in fallback["frames"]]
        classic = automatic_event_evidence(fallback, fallback_times, start_us, end_us)
        if classic["weight"]:
            return {**classic, "detector": "classical", "model_range_unknown": True}
    return visual


def measured_pitch_costs(state, group, observation, match, frames):
    """Only audio evidence makes an alternate pitch competitive with the primary."""
    costs = {round(observation["midi"]): 0.0}
    for hypothesis in pitch_hypotheses(observation, frames, group, state):
        midi = hypothesis["midi"]
        if midi is None or hypothesis["primary"]:
            continue
        distance = abs(midi - observation["midi"])
        ordinary = 2.0 * min(1.0, distance / 3) * observation["periodicity"]
        if match["pitch_status"] == "strong_audio":
            # A stable primary is cheaper even at the maximum position penalty
            # and at both neighboring transitions. Locks may still exclude it.
            ordinary = max(1.4, ordinary)
        elif hypothesis["manual_supported"]:
            # A persistent measured alternative can compete when the primary is
            # ambiguous. Keep an audible penalty above a supported primary.
            corroborated = (
                0.28
                + 0.28 * (1 - hypothesis["yin_coverage"])
                + 0.12 * (1 - hypothesis["harmonic_peak_coverage"])
            )
            ordinary = min(ordinary, corroborated)
        costs[midi] = ordinary
    return costs


def visual_distance(fret, physical, visual):
    if not fret or not visual["weight"]:
        return 0
    distance = max(visual["min_fret"] - physical, physical - visual["max_fret"], 0)
    # Automatic bounds come from a silhouette on a tracked, sampled fretboard.
    # One fret of uncertainty should not break a tie against an otherwise
    # supported fingering. Manual annotations keep their specified bounds.
    tolerance = 1 if visual.get("source") == "automatic_visible_range" else 0
    return max(0, distance - tolerance)


def candidate_states(state, group, observation, visual, *, pitch_costs=None, model_pitch=None):
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    heard = round(observation["midi"])
    pitches = list(
        dict.fromkeys(
            [heard, group["base_midi"]]
            + [
                round(a["midi"] if isinstance(a, dict) else a)
                for a in observation.get("alternatives", [])[:3]
            ]
        )
    )
    if pitch_costs is not None:
        pitches = list(dict.fromkeys([*pitch_costs, group["base_midi"]]))
    contacts = visual.get("contact", {})
    tips = contacts.get("candidates", [])
    # A singleton tip seen near the attack can break a same-height tie. It
    # cannot provide a pitch hypothesis or override a conflicting hand range.
    tip = (
        tips[0]
        if visual["weight"]
        and visual.get("window") == "attack"
        and contacts.get("status") == "possible"
        and len(tips) == 1
        else None
    )
    candidates = []
    for midi in pitches:
        for string, open_midi in enumerate(track["tuning"], 1):
            fret = midi - open_midi - track["capo"]
            if not 0 <= fret <= state["fret_count"] - track["capo"]:
                continue
            if any(
                any(
                    field in member["locked_fields"] and value != member[field]
                    for field, value in (("string", string), ("fret", fret))
                )
                or ("pitch" in member["locked_fields"] and midi != member["base_midi"])
                for member in group["members"]
            ):
                continue
            audio = 2.0 * min(1.0, abs(midi - observation["midi"]) / 3) * observation["periodicity"]
            if pitch_costs is not None:
                # A note written only in GP remains visible as an alternative
                # but cannot outrank a credible acoustic hypothesis on comfort.
                audio = pitch_costs.get(midi, 1.6)
            draft = 0.0 if (string, fret) == (group["string"], group["fret"]) else 0.12
            physical = fret + track["capo"]
            distance = visual_distance(fret, physical, visual)
            video = 1.2 * min(1.0, distance / 3) * visual["weight"]
            contact = (
                -CONTACT_BONUS
                if (
                    tip
                    and fret
                    and visual["min_fret"] <= physical <= visual["max_fret"]
                    and midi == heard
                    and (string, physical) == (tip["string"], tip["physical_fret"])
                )
                else 0.0
            )
            components = {"audio": audio, "visual": video, "draft": draft, "contact": contact}
            candidates.append(
                {
                    "kind": "note",
                    "midi": midi,
                    "string": string,
                    "fret": fret,
                    "physical_fret": physical,
                    "components": components,
                    "cost": sum(components.values()),
                    "pitch_source": "draft_only"
                    if pitch_costs is not None and midi not in pitch_costs
                    else "audio",
                }
            )
    if model_pitch and model_pitch.get("association") == "measured_alternative":
        for candidate in candidates:
            # The audio cost remains the measured acoustic evidence. An
            # independently corroborated ambiguous pitch has a separate cost.
            preferred = candidate["midi"] == model_pitch["midi"] and candidate["pitch_source"] == "audio"
            candidate["components"]["model_audio"] = (
                -candidate["components"]["audio"] - 0.18 if preferred else 0.0
            )
            candidate["cost"] = sum(candidate["components"].values())

    frets = visual.get("fret_proximity", {}).get("physical_frets", [])
    range_weight = visual["weight"]
    if visual.get("detector") == "mediapipe" and visual.get("window") == "attack" and (range_weight or frets):
        compatible = [
            c
            for c in candidates
            if c["midi"] == heard
            and c["fret"]
            and (not range_weight or visual["min_fret"] <= c["physical_fret"] <= visual["max_fret"])
        ]
        precise = {(p["string"], p["physical_fret"]) for p in tips} if range_weight else set()
        tip_matches = [c for c in compatible if (c["string"], c["physical_fret"]) in precise]
        fret_matches = [c for c in compatible if c["physical_fret"] in frets]
        open_possible = any(c["midi"] == heard and c["fret"] == 0 for c in candidates)
        fret_bonus = CONTACT_BONUS if range_weight else 0.12
        for candidate in candidates:
            candidate["components"]["contact"] = (
                -CONTACT_BONUS if len(tip_matches) == 1 and candidate is tip_matches[0] else 0.0
            )
            candidate["components"]["fret_proximity"] = (
                -fret_bonus
                if not open_possible
                and len(tip_matches) != 1
                and len(fret_matches) == 1
                and candidate is fret_matches[0]
                else 0.0
            )
            candidate["cost"] = sum(candidate["components"].values())

    if pitch_costs is not None:
        return sorted(candidates, key=lambda c: c["cost"]) + fallback_states(observation)
    # The instrument permits at most 6 pairs per MIDI; retain each source's
    # strongest alternative, bounded to 22 notes plus explicit unknown/noise.
    candidates.sort(key=lambda c: c["cost"])
    retained = []
    for midi in pitches:
        strongest = next((c for c in candidates if c["midi"] == midi), None)
        if strongest is not None:
            retained.append(strongest)
    retained += [c for c in candidates if c not in retained][: 22 - len(retained)]
    retained.sort(key=lambda c: c["cost"])
    return retained + fallback_states(observation)


def fallback_states(observation):
    return [
        {"kind": "unknown", "cost": 1.25, "components": {}},
        {"kind": "noise", "cost": 1.4 + observation["periodicity"], "components": {}},
    ]


def transition(previous, current, elapsed_us):
    if elapsed_us <= 0 or previous is None or previous["kind"] != "note" or current["kind"] != "note":
        return 0.0
    # Deliberately small and capped: comfort must not erase witnessed jumps.
    distance = abs(previous["fret"] - current["fret"]) if previous["fret"] and current["fret"] else 0
    return min(0.18, distance / 24 * 0.12 + abs(previous["string"] - current["string"]) * 0.015) * min(
        1, 500000 / max(1, elapsed_us)
    )


def search_paths(segments, cancel, width=24, keep=3, *, fragment_cost=None):
    """Bounded beam, persistent back-pointers (no quadratic prefix copying)."""
    beam = [(0.0, None)]
    for index, segment in enumerate(segments):
        check_cancel(cancel)
        elapsed = 0
        if index:
            prior = segments[index - 1]
            elapsed = segment["onset_us"] - prior["onset_us"]
            if segment["onset_us"] - prior.get("offset_us", prior["onset_us"]) >= 500000:
                elapsed = 0
        expanded = []
        simultaneous = bool(
            index
            and segment.get("attack_group") is not None
            and prior.get("attack_group") == segment["attack_group"]
        )
        for total, node in beam:
            strings = node["group_strings"] if simultaneous else frozenset()
            frets = node["group_frets"] if simultaneous else ()
            for ci, candidate in enumerate(segment["candidates"]):
                if candidate["kind"] == "note" and candidate["string"] in strings:
                    continue
                next_strings, next_frets = strings, frets
                if candidate["kind"] == "note":
                    next_strings = strings | {candidate["string"]}
                    if candidate["fret"]:
                        next_frets = (*frets, candidate["physical_fret"])
                if simultaneous:
                    before = max(0, max(frets) - min(frets) - 4) if frets else 0
                    after = max(0, max(next_frets) - min(next_frets) - 4) if next_frets else 0
                    travel = 0.16 * (after - before)
                else:
                    travel = transition(node["candidate"] if node else None, candidate, elapsed)
                if fragment_cost is not None and index:
                    previous = node["candidate"]
                    if (
                        prior["inside"]
                        and segment["inside"]
                        and previous["direction"] != candidate["direction"]
                    ):
                        continue
                    travel += fragment_cost(prior, segment, previous, candidate)
                expanded.append(
                    (
                        total + candidate["cost"] + travel,
                        {
                            "candidate": candidate,
                            "candidate_index": ci,
                            "transition_cost": travel,
                            "previous": node,
                            "group_strings": next_strings,
                            "group_frets": next_frets,
                        },
                    )
                )
        beam = sorted(expanded, key=lambda item: item[0])[:width]
    paths = []
    for cost, node in beam[:keep]:
        steps = []
        while node is not None:
            steps.append(
                {"candidate_index": node["candidate_index"], "transition_cost": node["transition_cost"]}
            )
            node = node["previous"]
        paths.append({"cost": cost, "steps": list(reversed(steps))})
    return paths


def rank_existing_choices(proposal, selected, visual, capo):
    choices = proposal["alternatives"]
    if not visual["weight"]:
        return
    target = proposal["target_midi"]
    order = {midi: i for i, midi in enumerate(dict.fromkeys(c["midi"] for c in choices))}
    chosen = (selected.get("midi"), selected.get("string"), selected.get("fret"))

    def rank(choice):
        key = (choice["midi"], choice["string"], choice["fret"])
        return (
            choice["midi"] != target,
            order[choice["midi"]],
            key != chosen,
            visual_distance(choice["fret"], choice["fret"] + capo, visual),
        )

    choices.sort(key=rank)
    proposal["visual_conflict"] = visual["conflict"]


def combine(
    state, features, comparison, config, tracking, cancel, start_us, end_us, automatic=None, fallback=None
):
    mode = comparison["alignment"].get("mode", config.alignment)
    groups = {g["id"]: g for g in draft_groups(state, start_us, end_us, mode, allow_polyphonic=True)}
    observations = {o["id"]: o for o in features["observations"]}
    segments = []
    video_times = [f["time_us"] for f in automatic["frames"]] if automatic is not None else []
    audio_frames = features["frames"] if automatic is not None else []
    audio_times = [f["time_us"] for f in audio_frames]
    for match in comparison["matches"]:
        check_cancel(cancel)
        group = groups[match["event_id"]]
        obs = observations[match["observation_ids"][0]]
        pitch_costs = None
        if automatic is not None:
            visual = combined_event_evidence(
                automatic, video_times, match["onset_us"], match["offset_us"], fallback
            )
            first = bisect_left(audio_times, obs["onset_us"])
            last = bisect_left(audio_times, obs["offset_us"])
            span = [f for f in audio_frames[first:last] if f["midi"] is not None]
            pitch_costs = measured_pitch_costs(state, group, obs, match, span)
        else:
            visual = range_evidence(state, tracking, match["onset_us"], match["offset_us"])
        segments.append(
            {
                "event_id": group["id"],
                "onset_us": match["onset_us"],
                "offset_us": match["offset_us"],
                "heard_midi": obs["midi"],
                "visual": visual,
                "reliability": {
                    "pitch": match["pitch_status"],
                    "fingering": "alternatives",
                    "time": "alignment_only",
                    "technique": "unknown",
                },
                "candidates": candidate_states(state, group, obs, visual, pitch_costs=pitch_costs),
            }
        )
    segments.sort(key=lambda s: s["onset_us"])
    for segment in segments:
        visual = segment["visual"]
        if visual["weight"]:
            heard = round(segment["heard_midi"])
            choices = [c for c in segment["candidates"] if c["kind"] == "note" and c["midi"] == heard]
            visual["conflict"] = not any(
                visual_distance(c["fret"], c["physical_fret"], visual) == 0 for c in choices
            )
            if visual["conflict"]:
                visual["reason"] += "; конфликт с аудио: среди кандидатов нет пары внутри области"
    paths = search_paths(segments, cancel)
    by_event = {s["event_id"]: s for s in segments}
    best = (
        {
            s["event_id"]: s["candidates"][step["candidate_index"]]
            for s, step in zip(segments, paths[0]["steps"])
        }
        if paths
        else {}
    )
    for segment in segments:
        choice = best[segment["event_id"]]
        heard = round(segment["heard_midi"])
        segment["path_conflict"] = choice["kind"] != "note" or choice["midi"] != heard
        if segment["path_conflict"]:
            segment["reliability"]["fingering"] = "insufficient"
    # Baseline actionability and pitch confidence are immutable gates. The path
    # can rank existing choices, never turn a blocked pitch into an accepted one.
    for proposal in comparison["proposals"]:
        segment = by_event.get(proposal["event_id"])
        gap = proposal.get("gap")
        if gap is not None and gap["status"] == "possible_missing_draft":
            start, end = gap["start_us"], gap["end_us"]
            visual = (
                combined_event_evidence(automatic, video_times, start, end, fallback)
                if automatic is not None
                else range_evidence(state, tracking, start, end)
            )
            proposal["visual_evidence"] = visual
            proposal["alternatives"].sort(
                key=lambda c: visual_distance(c["fret"], c["physical_fret"], visual)
            )
        if proposal["kind"] != "pitch" or segment is None:
            continue
        capo = next(t["capo"] for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
        rank_existing_choices(proposal, best[proposal["event_id"]], segment["visual"], capo)
        proposal["visual_evidence"] = segment["visual"]
        proposal["reason"] += ". " + segment["visual"]["reason"] + "; варианты пути требуют ручного выбора"
    pitch_events = {p["event_id"] for p in comparison["proposals"] if p["kind"] == "pitch"}
    for segment in segments:
        group = groups[segment["event_id"]]
        choice = best[segment["event_id"]]
        if (
            group["id"] in pitch_events
            or not segment["visual"]["weight"]
            or choice["kind"] != "note"
            or choice["midi"] != round(segment["heard_midi"])
            or choice["midi"] != group["base_midi"]
            or (choice["string"], choice["fret"]) == (group["string"], group["fret"])
        ):
            continue
        alternatives = [
            c for c in segment["candidates"] if c["kind"] == "note" and c["midi"] == group["base_midi"]
        ]
        alternatives.sort(key=lambda c: (c["string"], c["fret"]) != (choice["string"], choice["fret"]))
        comparison["proposals"].append(
            {
                "id": str(uuid4()),
                "kind": "fingering",
                "event_id": group["id"],
                "member_ids": [m["id"] for m in group["members"]],
                "before": {k: group[k] for k in ("base_midi", "string", "fret", "onset_us", "offset_us")},
                "time_us": segment["onset_us"],
                "status": "pending",
                "target_midi": group["base_midi"],
                "pitch_status": segment["reliability"]["pitch"],
                "fingering_status": "alternatives",
                "actionable": automatic is None
                and segment["reliability"]["pitch"] == "strong_audio"
                and not (group["bend_points"] or group["slide_out"] or group["vibrato"])
                and not any("pitch" in m["locked_fields"] for m in group["members"]),
                "manual_reviewable": automatic is not None
                and segment["reliability"]["pitch"] == "strong_audio"
                and not (group["bend_points"] or group["slide_out"] or group["vibrato"])
                and not any("pitch" in m["locked_fields"] for m in group["members"]),
                "alternatives": [
                    {
                        **{k: c[k] for k in ("string", "fret", "midi")},
                        **({"requires_pitch_confirmation": True} if automatic is not None else {}),
                    }
                    for c in alternatives
                ],
                "visual_evidence": segment["visual"],
                "reason": "Высота сохранена. "
                + segment["visual"]["reason"]
                + "; путь предлагает другую аппликатуру, требуется ручной выбор",
            }
        )
    comparison["proposals"].sort(key=lambda p: p["time_us"])
    return {
        "algorithm": ALGORITHM,
        "tracking_id": tracking["id"],
        "video_asset_id": tracking["asset_id"],
        "mode": "auto" if automatic is not None else "manual",
        "context_fingerprint": context_fingerprint(
            state, tracking["id"], "auto" if automatic is not None else "manual"
        ),
        **({"automatic_hand": automatic} if automatic is not None else {}),
        **({"classical_hand": fallback} if fallback is not None else {}),
        "segments": segments,
        "paths": paths,
        "beam_width": 24,
        "visual_segments": sum(
            bool(s["visual"]["weight"] or s["visual"].get("fret_proximity")) for s in segments
        ),
        "confidence_policy": "Separate audio, draft, position, tentative tip and travel costs; explicit review required",
        "attack_window_us": ATTACK_WINDOW_US if automatic is not None else None,
        "experimental_auto_promoted": False,
    }


TRANSCRIPTION_VERSION = "recording-phrase-9.9"
UNKNOWN_VISUAL = {"weight": 0.0, "source": "unknown", "reason": "Область руки недоступна"}


def unreviewed_recording_fingerings(state):
    """Identify provisional positions from the published MP4 draft."""
    publication = state.get("recording_publication")
    if not publication or state.get("phrase_applications"):
        return set()
    review = publication.get("review", {})
    if any(review.get(key) for key in ("reviewed", "choices", "omitted")):
        return set()

    confirmed = {
        entry["event_id"]
        for entry in state.get("reviews", {}).values()
        if entry.get("status") == "accepted"
        and {"string", "fret"}.intersection(entry.get("accepted_patch", {}))
    }
    original = {event["address"]: (event["string"], event["fret"]) for event in state["original_events"]}
    origins = state.get("event_origins", {})
    provisional = set()
    for event in state["score"]["events"]:
        address = event["address"]
        identity = state["event_ids"][address]
        if identity in confirmed or {"pitch", "string", "fret"}.intersection(
            state["locks"].get(identity, [])
        ):
            continue
        if original.get(origins.get(identity, address)) == (event["string"], event["fret"]):
            provisional.add(identity)
    return provisional


def uncorroborated_fragment(observation):
    attack = observation.get("attack_evidence") or {}
    duration = observation["offset_us"] - observation["onset_us"]
    return attack.get("status") == "ambiguous" and (
        attack.get("pitch_window_coverage", 1) < 0.15
        or (duration < 75_000 and observation["periodicity"] < 0.8)
    )


def recording_phrase(
    state, features, comparison, config, cancel, start_us, end_us, fusion=None, model_audio=None
):
    """Choose notes and playable positions from independent acoustic and visual hypotheses."""
    from .model_audio import chord_observations, model_polyphonic, mono_associations

    groups = {
        g["id"]: g
        for g in draft_groups(
            state,
            start_us,
            end_us,
            comparison["alignment"].get("mode", config.alignment),
            allow_polyphonic=True,
        )
    }
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    observations = features["observations"]
    used = Counter(oid for match in comparison["matches"] for oid in match["observation_ids"])
    roots = {m["observation_ids"][0]: m for m in comparison["matches"] if used[m["observation_ids"][0]] == 1}
    if config.profile != "mono-clean":
        return {"algorithm": TRANSCRIPTION_VERSION, "status": "unsupported_mix", "notes": [], "excluded": []}

    mode = getattr(config, "recognition", "auto")
    use_model = model_audio is not None and model_audio.get("status") == "ready"
    polyphonic = use_model and (
        mode == "chords"
        or (
            mode == "auto"
            and (
                comparison.get("all_chords", False)
                or model_polyphonic(model_audio, track, state["fret_count"])
            )
        )
    )
    supports, pending = {}, []
    if polyphonic:
        observations = chord_observations(features, model_audio, track, state["fret_count"])
        if mode == "auto":
            from .model_audio import single_attacks

            singles = single_attacks(features, model_audio, track, state["fret_count"])
            # Keep the original observation identity when GP alignment has already
            # assigned a prior (including any locked fields).
            priors = comparison.get("polyphonic_priors", {})
            singles.difference_update(o["attack_group"] for o in observations if o["id"] in priors)
            observations = [o for o in observations if o["attack_group"] not in singles]
        # Preserve independently supported single attacks in mixed passages,
        # including attacks too short for the polyphonic model.
        represented_groups = {o["attack_group"] for o in observations}
        covered = {g["classical_id"] for g in model_audio["attacks"] if g["id"] in represented_groups}
        observations += [
            o for o in features["observations"] if independent_attack(o) and o["id"] not in covered
        ]
        observations = sorted(observations, key=lambda o: o["onset_us"])
    elif use_model:
        supports, recovered, pending = mono_associations(features, model_audio, track, state["fret_count"])
        observations = sorted([*observations, *recovered], key=lambda o: o["onset_us"])

    mixed = False
    if use_model and not state["score"]["events"]:
        from .model_audio import recover_spectral_attacks

        additions = recover_spectral_attacks(
            observations,
            model_audio,
            supports,
            pending,
            track,
            state["fret_count"],
            mode,
            features,
        )
        mixed = any("attack_group" in o for o in additions)
        if additions:
            observations = sorted([*observations, *additions], key=lambda o: o["onset_us"])

    visual_by_event = {s["event_id"]: s["visual"] for s in fusion["segments"]} if fusion else {}
    automatic = fusion.get("automatic_hand") if fusion else None
    fallback = fusion.get("classical_hand") if fusion else None
    video_times = [f["time_us"] for f in automatic["frames"]] if automatic is not None else []
    screen_fragments = use_model and not polyphonic and bool(model_audio["events"])
    provisional = unreviewed_recording_fingerings(state) if video_times or screen_fragments else set()
    frames = features["frames"]
    times = [f["time_us"] for f in frames]
    priors = comparison.get("polyphonic_priors", {})
    segments, excluded = [], []
    provisional_positions = set()
    for obs in observations:
        check_cancel(cancel)
        identity, onset, offset = obs["id"], obs["onset_us"], obs["offset_us"]
        matched = roots.get(identity)
        simultaneous = obs.get("attack_group") is not None
        model_pitch = supports.get(identity)
        reason = None
        if offset <= onset or not start_us <= onset < end_us:
            reason = "outside_or_empty"
        elif (
            not simultaneous
            and not matched
            and not independent_attack(obs)
            and obs.get("attack_evidence", {}).get("status") != "ambiguous"
        ):
            reason = "unconfirmed_attack"
        if reason:
            excluded.append({"observation_id": identity, "onset_us": onset, "reason": reason})
            continue

        source = (
            groups.get(priors.get(identity))
            if simultaneous
            else groups[matched["event_id"]]
            if matched
            else groups.get(comparison.get("measured_priors", {}).get(identity))
        )
        provisional_source = source is None or all(
            member["id"] in provisional for member in source["members"]
        )
        if screen_fragments and provisional_source and model_pitch is None and uncorroborated_fragment(obs):
            excluded.append({"observation_id": identity, "onset_us": onset, "reason": "unconfirmed_attack"})
            continue
        neutral = {"base_midi": round(obs["midi"]), "string": None, "fret": 0, "members": []}
        group = source or neutral
        first, last = bisect_left(times, onset), bisect_left(times, offset)
        window = [f for f in frames[first:last] if f["midi"] is not None]
        visual = visual_by_event.get(source["id"], UNKNOWN_VISUAL) if source else UNKNOWN_VISUAL
        if automatic is not None:
            visual = combined_event_evidence(automatic, video_times, onset, offset, fallback)
        costs = (
            {round(obs["midi"]): 0.0}
            if simultaneous or (obs.get("attack_evidence") or {}).get("kind") == "spectral_attack"
            else measured_pitch_costs(state, group, obs, matched or {"pitch_status": "alternatives"}, window)
        )
        if model_pitch and model_pitch["association"] == "measured_alternative":
            costs.setdefault(model_pitch["midi"], 0.8)
        # The first tab was already inferred from this recording. Give its
        # unreviewed positions the same prior cost as the other playable options.
        position_group = group
        if video_times and source and provisional_source:
            provisional_positions.add(identity)
            position_group = {**group, "string": None}
        options = [
            c
            for c in candidate_states(
                state, position_group, obs, visual, pitch_costs=costs, model_pitch=model_pitch
            )
            if c.get("pitch_source") != "draft_only"
        ]
        if simultaneous:
            evidence = obs["model_evidence"]
            confidence = evidence["confidence"]
            presence = {"strong": 0.0, "weak": 0.37, "spectral": 0.95, "weak_harmonic": 0.60}[confidence]
            if confidence == "weak" and evidence["harmonic_overlap"]:
                presence += 0.22
            if confidence != "strong" and evidence.get("repeated_support"):
                presence = min(presence, 0.42)
            elif evidence.get("repeat_unconfirmed"):
                presence += 0.40
            for option in options:
                if option["kind"] == "note":
                    option["components"]["model_audio"] = presence
                    option["components"]["position"] = 0.025 * option["fret"]
                    option["cost"] = sum(option["components"].values())
                else:
                    option["cost"] = 1.32 if confidence == "strong" else 0.84
                    if option["kind"] == "noise":
                        option["cost"] += 0.15
        segments.append(
            {
                "observation_id": identity,
                "source_event_id": source["id"] if source else None,
                "onset_us": onset,
                "offset_us": offset,
                "primary_midi": round(obs["midi"]),
                "attack_evidence": obs.get("attack_evidence"),
                "visual": visual,
                **({"model_evidence": obs["model_evidence"]} if "model_evidence" in obs else {}),
                **({"model_pitch": model_pitch} if model_pitch else {}),
                **({"attack_group": obs["attack_group"]} if simultaneous else {}),
                "candidates": options,
            }
        )
    paths = search_paths(segments, cancel, width=96 if polyphonic or mixed else 24)
    notes = []
    selected_path = [
        segment["candidates"][step["candidate_index"]]
        for segment, step in zip(segments, paths[0]["steps"] if paths else [], strict=True)
    ]
    if not polyphonic and automatic and automatic.get("motion"):
        from .attack_motion import refine_path

        selected_path = refine_path(
            segments,
            selected_path,
            automatic["motion"],
            search_paths,
            cancel,
            provisional=provisional_positions,
        )
    for index, (segment, selected) in enumerate(zip(segments, selected_path, strict=True)):
        options = segment["candidates"]
        evidence = {k: v for k, v in segment.items() if k != "candidates"}
        alternatives = [
            {
                **{k: c[k] for k in ("midi", "string", "fret", "cost")},
                "weak": sum(c["components"].get(k, 0) for k in ("visual", "fret_proximity")),
            }
            for c in sorted(options, key=lambda c: c["cost"])
            if c["kind"] == "note" and c["pitch_source"] == "audio" and c is not selected
        ]
        if selected["kind"] != "note":
            reason = selected["kind"]
            if segment.get("attack_group") is not None:
                peers = [
                    c
                    for other, c in zip(segments, selected_path, strict=True)
                    if other.get("attack_group") == segment["attack_group"] and c["kind"] == "note"
                ]
                strings = {c["string"] for c in peers}
                frets = [c["fret"] for c in peers if c["fret"]]
                limit = max(5, max(frets) - min(frets) + 1) if frets else 5
                alternatives = [
                    c
                    for c in alternatives
                    if c["string"] not in strings
                    and (
                        not c["fret"] or not frets or max(*frets, c["fret"]) - min(*frets, c["fret"]) <= limit
                    )
                ]
                model = segment["model_evidence"]
                plausible = model["confidence"] in ("strong", "weak", "weak_harmonic") or model.get(
                    "repeated_support"
                )
                if not plausible or not alternatives:
                    reason = "model_rejected"
                    alternatives = []
            excluded.append({**evidence, "reason": reason, "alternatives": alternatives[:6]})
            continue
        review = phrase_note_review(segments, selected_path, index)
        notes.append(
            {
                **evidence,
                **{k: selected[k] for k in ("midi", "string", "fret")},
                "cost_components": selected["components"],
                "alternatives": alternatives[:6],
                "pitch_disagreement": selected["midi"] != segment["primary_midi"],
                "review": review,
            }
        )
    for obs in pending:
        neutral = {"base_midi": obs["midi"], "string": None, "fret": 0, "members": []}
        visual = (
            combined_event_evidence(automatic, video_times, obs["onset_us"], obs["offset_us"], fallback)
            if automatic is not None
            else UNKNOWN_VISUAL
        )
        alternatives = [
            {k: c[k] for k in ("midi", "string", "fret", "cost")}
            for c in candidate_states(state, neutral, obs, visual, pitch_costs={obs["midi"]: 0.0})
            if c["kind"] == "note"
        ]
        excluded.append(
            {
                "observation_id": obs["id"],
                "onset_us": obs["onset_us"],
                "offset_us": obs["offset_us"],
                "primary_midi": obs["midi"],
                "model_evidence": obs["model_evidence"],
                "visual": visual,
                "reason": "model_unconfirmed" if obs["reviewable"] else "model_candidate",
                "alternatives": alternatives if obs["reviewable"] else [],
            }
        )
    if automatic and not (polyphonic or mixed):
        from .repeated_position import resolve_repetitions

        notes = resolve_repetitions(notes, capo=track["capo"], provisional=provisional_positions)

    from .phrase_paths import fragment_plans
    from .recording_tempo import measured_accents

    locked = {g["id"] for g in groups.values() if any(m.get("locked_fields") for m in g["members"])}
    if use_model and mode != "mono":
        from .joint_voices import refine_groups

        if refine_groups(
            notes,
            excluded,
            model_audio,
            state,
            track,
            locked,
            cancel,
            locked_attacks=set(comparison.get("locked_attacks", ())),
        ):
            mixed = True

    return {
        "algorithm": TRANSCRIPTION_VERSION,
        "status": "provisional",
        "notes": notes,
        "rhythm_accents": measured_accents(notes, frames),
        "fragments": fragment_plans(notes, cancel, locked=locked),
        "analysis_start_us": start_us,
        "analysis_end_us": end_us,
        "excluded": sorted(excluded, key=lambda e: e["onset_us"]),
        "recognition": "polyphonic" if polyphonic or mixed else "monophonic",
    }


def recognize_recording(
    samples, track, fret_count, duration_us, cancel, *, local_models=False, recognition="auto", capture=None
):
    """Transcribe an original PCM recording without a draft prior."""
    config = AnalysisConfig(
        fmin=instrument_fmin(track["tuning"]), local_models=local_models, recognition=recognition
    )
    features = extract_features(samples, config, cancel=cancel)
    evidence = None
    if local_models:
        from .model_runtime import audio_model

        evidence = audio_model(samples, features, cancel, lambda *_: None)
    audio = {"features": features, "evidence": evidence, "recognition": recognition}
    if capture is not None:
        capture.update(audio)
    return assemble_recording(track, fret_count, duration_us, cancel, **audio), features


def assemble_recording(
    track, fret_count, duration_us, cancel, *, features, evidence, recognition, fusion=None
):
    config = AnalysisConfig(
        fmin=instrument_fmin(track["tuning"]), local_models=evidence is not None, recognition=recognition
    )
    state = {
        "score": {"tracks": [track], "events": []},
        "selected_track": track["index"],
        "fret_count": fret_count,
        "anchors": [],
    }
    from .bass_attacks import refine_bass

    features = refine_bass(features, evidence, track, fret_count, recognition)
    phrase = recording_phrase(
        state,
        features,
        {"matches": [], "alignment": {"mode": "order"}},
        config,
        cancel,
        0,
        duration_us,
        model_audio=evidence,
        fusion=fusion,
    )
    if evidence is not None:
        phrase["models"] = {
            "audio": {k: v for k, v in evidence.items() if k not in ("events", "attacks", "bass_checks")}
        }
    if recognition == "chords" and (evidence is None or evidence["status"] != "ready"):
        phrase["status"] = "needs_polyphonic_model"
    return phrase


def phrase_note_review(segments, path, index):
    """A local comparison with the adjacent choices fixed, not a probability."""
    segment, chosen = segments[index], path[index]
    left = segments[index - 1] if index else None
    right = segments[index + 1] if index + 1 < len(segments) else None

    def edge(before, after):
        if before.get("attack_group") is not None and before.get("attack_group") == after.get("attack_group"):
            return 0
        if after["onset_us"] - before["offset_us"] >= 500_000:
            return 0
        return after["onset_us"] - before["onset_us"]

    def cost(candidate):
        before = transition(path[index - 1], candidate, edge(left, segment)) if left is not None else 0
        after = transition(candidate, path[index + 1], edge(segment, right)) if right is not None else 0
        return candidate["cost"] + before + after

    occupied = {
        other["string"]
        for i, other in enumerate(path)
        if i != index
        and other["kind"] == "note"
        and segment.get("attack_group") is not None
        and segments[i].get("attack_group") == segment["attack_group"]
    }
    options = [
        c
        for c in segment["candidates"]
        if c is not chosen
        and c["kind"] == "note"
        and c["pitch_source"] == "audio"
        and c["string"] not in occupied
    ]
    alternatives = sorted(options, key=cost)
    best = cost(chosen)
    # A different playable position alone is common. Surface it when the
    # chosen position carries a visual penalty and a nearby choice fits better.
    alternatives_by_pitch = {}
    for c in alternatives:
        if c["midi"] != chosen["midi"]:
            alternatives_by_pitch.setdefault(c["midi"], c)
    pitch = [
        c
        for c in alternatives_by_pitch.values()
        if cost(c) - best <= 0.45
        or (c["midi"] == segment["primary_midi"] and chosen["midi"] != segment["primary_midi"])
    ][:2]
    fingering = [
        c
        for c in alternatives
        if c["midi"] == chosen["midi"]
        and c["components"]["visual"] < chosen["components"]["visual"]
        and cost(c) - best <= 0.25
    ][:2]
    reasons = []
    model = segment.get("model_evidence")
    supporting = segment.get("model_pitch") or {}
    attack = segment.get("attack_evidence") or {}
    corroborated = (
        (
            supporting.get("association") == "agrees"
            or (
                supporting.get("association") == "spectral_attack"
                and attack.get("renewed", 0) >= 3
                and attack.get("pitch_consensus", 0) >= 0.8
            )
        )
        and supporting.get("onset_activation", 0) >= 0.5
        and supporting.get("activation", 0) >= 0.3
        and attack.get("periodicity", 0) >= 0.8
        and attack.get("pitch_consensus", 0) >= 0.5
        and attack.get("pitch_window_coverage", 0) >= 0.45
        and chosen["components"]["visual"] < 0.15
    )
    if (
        pitch
        or chosen["midi"] != segment["primary_midi"]
        or (model is None and attack.get("status") == "ambiguous" and not corroborated)
    ):
        reasons.append("pitch")
    if (
        model is not None
        and model["confidence"] != "strong"
        and not (model.get("repeated_support") and chosen["components"]["visual"] < 0.15)
    ):
        reasons.append("model_weak")
        fingering = [c for c in alternatives if c["midi"] == chosen["midi"]][:4]
    if chosen["components"]["visual"] >= 0.15:
        reasons.append("hand_position")
    if not reasons:
        return None
    other_positions = (
        c
        for c in alternatives
        if c["midi"] == chosen["midi"] and c not in fingering and cost(c) - best <= 0.35
    )
    fingering = [*fingering, *other_positions][:4]
    return {
        "reasons": reasons,
        "alternatives": [{k: c[k] for k in ("midi", "string", "fret")} for c in [*pitch, *fingering]],
    }


def foreground_range(background, current, min_fret, max_fret):
    """Experimental motion on already rectified gray neck images, not skin/contact.

    Kept outside the accepted proposal path until paired manual comparison.
    Static hands and a hand present in the background are known failure cases.
    """
    difference = cv2.absdiff(background, current)
    # Remove a uniform exposure change without treating it as a moving hand.
    difference = np.maximum(difference.astype(np.float32) - np.median(difference), 0)
    mask = (difference > 25).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    coverage = float(mask.mean())
    columns = np.flatnonzero(mask.mean(axis=0) > 0.18)
    if not 0.02 <= coverage <= 0.6 or len(columns) < current.shape[1] * 0.03:
        return {"status": "unknown", "coverage": coverage, "weight": 0.0}
    x0, x1 = 1 - 2 ** (-min_fret / 12), 1 - 2 ** (-max_fret / 12)

    def fret(column):
        return -12 * np.log2(1 - (x0 + column / (current.shape[1] - 1) * (x1 - x0)))

    return {
        "status": "experimental_motion",
        "min_fret": max(min_fret, int(np.floor(fret(columns[0])))),
        "max_fret": min(max_fret, int(np.ceil(fret(columns[-1])))),
        "coverage": coverage,
        "weight": 0.0,
    }


def rectify_neck(image, matrix, min_fret, max_fret, taper=0.0, exclusions=(), vertical_margin=0.0):
    """Sample the tracked physical plane; never compare unregistered camera frames."""
    x = np.linspace(1 - 2 ** (-min_fret / 12), 1 - 2 ** (-max_fret / 12), 512)
    rows = 192 if vertical_margin else 96
    xx, yy = np.meshgrid(x, np.linspace(-vertical_margin, 1 + vertical_margin, rows))
    plane = np.column_stack((xx.ravel(), (yy * (1 + taper * xx)).ravel()))
    points = project_points(matrix, plane).reshape(rows, 512, 2)
    remapped = cv2.remap(
        image,
        (points[:, :, 0] * image.shape[1]).astype(np.float32),
        (points[:, :, 1] * image.shape[0]).astype(np.float32),
        cv2.INTER_LINEAR,
    )
    for r in exclusions:
        mask = (
            (points[:, :, 0] >= r["left"])
            & (points[:, :, 0] <= r["right"])
            & (points[:, :, 1] >= r["top"])
            & (points[:, :, 1] <= r["bottom"])
        )
        remapped[mask] = 0
    return remapped


def motion_experiment(directory, state, tracking_id, cancel):
    """CLI research report only. It cannot generate or enable score corrections."""
    tracking = load_tracking(directory, tracking_id, state)
    if tracking["stale"]:
        raise ValueError("Трекинг устарел")
    asset = video_asset(state, tracking["asset_id"])
    source = directory / "assets" / asset["id"] / asset["source_file"]
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            check_cancel(cancel)
            digest.update(chunk)
    if digest.hexdigest() != asset["source_sha256"]:
        raise ValueError("Исходное видео изменилось")
    keys = {c["source_pts_us"]: c for c in tracking["calibrations"]}
    by_pts = {f["source_pts_us"]: f for f in tracking["frames"]}
    selected = set(keys) | set(by_pts)
    if max(selected) - min(selected) > 120000000:
        raise ValueError("Эксперимент ограничен 120 секундами")
    backgrounds, records = {}, []
    for pts, image in iter_video(
        source,
        asset,
        min(selected),
        max(selected),
        TrackingConfig.model_validate(tracking["config"]),
        selected,
        cancel,
    ):
        if pts in keys:
            key = keys[pts]
            geometry = fit_geometry(
                Calibration.model_validate(key), asset["width"], asset["height"], state["fret_count"]
            )
            fs = [f["fret"] for f in key["frets"] if f["role"] == "fit"]
            # Keyframe foreground may already contain the hand: explicitly unknown at rest.
            backgrounds[key["id"]] = (
                rectify_neck(image, geometry["matrix"], min(fs), max(fs), geometry["plane_taper"]),
                min(fs),
                max(fs),
            )
        frame = by_pts.get(pts)
        if frame is None:
            continue
        estimate = {"status": "unknown", "weight": 0.0}
        if frame["valid"] and frame["matrix"] is not None and frame["calibration_id"] in backgrounds:
            background, lo, hi = backgrounds[frame["calibration_id"]]
            rectified = rectify_neck(image, frame["matrix"], lo, hi, frame.get("plane_taper", 0))
            estimate = foreground_range(background, rectified, lo, hi)
        records.append(
            {
                "time_us": frame["time_us"],
                "source_pts_us": pts,
                **estimate,
                "manual": range_evidence(state, tracking, frame["time_us"], frame["valid_until_us"]),
            }
        )
    return {
        "algorithm": "rectified-motion-experiment-4.1",
        "tracking_id": tracking_id,
        "source_sha256": asset["source_sha256"],
        "frames": records,
        "promoted": False,
        "warnings": [
            "Motion is not hand/contact. Static hands, foreground in the reference, lighting and occlusion can fail. All weights stay zero; not used for proposals."
        ],
    }
