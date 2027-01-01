"""Transactional review and publication of a recognized version of one track."""

import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from uuid import NAMESPACE_URL, uuid4, uuid5

from .analysis import fingerprint, load_analysis
from .audio_draft import grid_timing_metrics, recording_grid_cost, resolve_grid_overlaps
from .domain import automatic_sync_clock, beat_to_time_us, events_with_time
from .fusion import TRANSCRIPTION_VERSION
from .gp import call_worker
from .notation_grid import (
    MAX_RECORDING_BARS,
    SUBDIVISIONS,
    bars_for_ticks,
    fit_attack_ticks,
    uniform_score_meter,
)
from .phrase_preview import phrase_preview, render_phrase
from .phrase_review import (
    PhraseChoice,
    apply_decision,
    chosen_notes,
    review_points,
    review_state,
)
from .phrase_rhythm import score_guide
from .project import Conflict
from .recording_tempo import RhythmSelection

PLAN_VERSION = "saved-phrase-v4"
TECHNIQUE_FIELDS = (
    "bend_points",
    "slide_out",
    "slide_target",
    "hammer",
    "vibrato",
    "palm_mute",
    "tie",
    "tie_origin",
    "tie_destination",
)
LOCK_FIELDS = {
    "pitch": ("base_midi",),
    "string": ("string",),
    "fret": ("fret",),
    "time": ("onset_us", "offset_us", "duration_beats"),
    "technique": TECHNIQUE_FIELDS,
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def phrase_analysis(state, directory, analysis_id):
    result = load_analysis(directory, analysis_id, state)
    phrase = result.get("transcription")
    if not phrase or phrase.get("status") != "provisional":
        raise ValueError("Запустите аудиосверку, чтобы собрать партию")
    if (
        result["stale"]
        or fingerprint(state) != result["input_fingerprint"]
        or phrase.get("algorithm") != TRANSCRIPTION_VERSION
    ):
        raise Conflict("Распознавание устарело после изменения партии. Повторите аудиосверку")
    return result


def time_beat(state, time_us):
    # The original project clock is monotone between its tempo/anchor points.
    low, high = 0.0, 1.0
    anchors, tempo = state["anchors"], state["score"]["tempo"]
    origin = beat_to_time_us(0, anchors, tempo)
    if time_us < origin:
        # A small detector/decoder shift may quantize to beat zero. A truly
        # earlier attack cannot be inserted without changing the shared clock.
        return (time_us - origin) / (origin - beat_to_time_us(-1, anchors, tempo))
    while beat_to_time_us(high, anchors, tempo) < time_us:
        high *= 2
        if high > 10000:
            raise ValueError("Атака вне поддерживаемой нотной сетки")
    for _ in range(40):
        middle = (low + high) / 2
        if beat_to_time_us(middle, anchors, tempo) < time_us:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def project_clock_preview(state, phrase, track, saved):
    notes = sorted(chosen_notes(phrase, saved), key=lambda n: n["onset_us"])
    bpm = max(40, min(240, round(state["score"]["tempo"][0]["bpm"])))
    meter, pickup = uniform_score_meter(json.loads(state["score"]["score_json"]))
    onsets = sorted({n["onset_us"] for n in notes})

    def clock(beat):
        return beat_to_time_us(beat, state["anchors"], state["score"]["tempo"])

    candidates = []
    for subdivision in SUBDIVISIONS:
        try:
            ticks, cost = fit_attack_ticks(
                onsets,
                lambda time: time_beat(state, time),
                clock,
                resolution=subdivision,
                subdivision=subdivision,
                strict=True,
            )
        except ValueError:
            continue
        positions = dict(zip(onsets, ticks, strict=True))
        items = []
        for note in notes:
            start = positions[note["onset_us"]]
            end = max(start + 1, round(time_beat(state, note["offset_us"]) * subdivision / 4))
            items.append(
                {
                    "source_id": note["observation_id"],
                    "midi": note["midi"],
                    "onset_us": note["onset_us"],
                    "offset_us": note["offset_us"],
                    "start_tick": start,
                    "end_tick": end,
                    "fingering": {"string": note["string"], "fret": note["fret"]},
                    **({"attack_group": note["attack_group"]} if "attack_group" in note else {}),
                }
            )
        if not items or resolve_grid_overlaps(items):
            continue
        bars = bars_for_ticks(max(n["end_tick"] for n in items), subdivision, meter, pickup)
        if bars > MAX_RECORDING_BARS:
            continue
        for item in items:
            item["onset_error_us"] = clock(item["start_tick"] * 4 / subdivision) - item["onset_us"]
            item["offset_error_us"] = clock(item["end_tick"] * 4 / subdivision) - item["offset_us"]
        grid = {
            "schema": "draft-export-d1.v1",
            "exportable": True,
            "tuning": track["tuning"],
            "capo": track["capo"],
            "fret_count": state["fret_count"],
            "bpm": bpm,
            "bars": bars,
            "subdivision": subdivision,
            "notes": items,
            "meter": meter,
            "pickup_eighths": pickup,
        }
        grid.update(
            timing_metrics=grid_timing_metrics(grid), grid_cost=recording_grid_cost(grid, cost, len(onsets))
        )
        candidates.append(grid)
    if not candidates:
        raise ValueError("Атаки не помещаются в существующую нотную сетку. Уточните синхронизацию")
    best = min(g["grid_cost"] for g in candidates)
    grid = min((g for g in candidates if g["grid_cost"] <= best + 2), key=lambda g: g["subdivision"])
    grid["grid_candidates"] = [
        {"subdivision": g["subdivision"], "cost": g["grid_cost"], **g["timing_metrics"]} for g in candidates
    ]
    return render_phrase(phrase, notes, grid, 0, "project", review_points(phrase))


def selected_address(address, track):
    return f"{track}/{address.split('/', 1)[1]}"


def chain_members(events, event_id):
    members = []
    while event_id in events and event_id not in members:
        members.append(event_id)
        event_id = events[event_id]["tie_destination"]
    return members


def replacement_state(state, score, preview, version):
    track = state["selected_track"]
    old_events = {e["id"]: e for e in events_with_time(state)}
    old_selected = {key: e for key, e in old_events.items() if e["track"] == track}
    event_ids = {e["address"]: e["id"] for e in old_events.values() if e["track"] != track}
    timing = {key: value for key, value in state["timing"].items() if key not in old_selected}
    locks = {key: value for key, value in state["locks"].items() if key not in old_selected}
    origins = {key: value for key, value in state.get("event_origins", {}).items() if key not in old_selected}
    groups = defaultdict(list)
    for address, values in preview["event_timing"].items():
        groups[values["observation_id"]].append((address, values))
    used = set()
    for members in groups.values():
        old_chain = chain_members(old_selected, members[0][1]["source_event_id"])
        if used.intersection(old_chain):
            raise ValueError("Несколько атак претендуют на одну исходную ноту")
        used.update(old_chain)
        position_locks = set().union(*(set(state["locks"].get(key, [])) for key in old_chain))
        position_locks.intersection_update({"pitch", "string", "fret"})
        for i, (address, values) in enumerate(members):
            event_id = (
                old_chain[i] if i < len(old_chain) else str(uuid5(NAMESPACE_URL, f"{version}/{address}"))
            )
            event_ids[address] = event_id
            timing[event_id] = {key: values[key] for key in ("onset_us", "offset_us")}
            current_locks = sorted(position_locks | set(state["locks"].get(event_id, [])))
            if current_locks:
                locks[event_id] = current_locks
            if event_id in old_selected:
                origins[event_id] = old_selected[event_id]["source_address"]
    if set(event_ids) != {e["address"] for e in score["events"]}:
        raise ValueError("Ноты предпросмотра и объединённой партитуры расходятся")
    candidate = {
        **state,
        "score": score,
        "event_ids": event_ids,
        "timing": timing,
        "locks": locks,
        "event_origins": origins,
        "anchors": preview["anchors"],
    }
    current_events = {e["id"]: e for e in events_with_time(candidate)}
    for identity, old in old_events.items():
        if old["track"] != track:
            if current_events.get(identity) != old:
                raise ValueError("Время или содержимое другой дорожки изменилось")
            continue
        fixed = old["locked_fields"]
        if not fixed:
            continue
        current = current_events.get(identity)
        if current is None or any(
            old[field] != current[field] for lock in fixed for field in LOCK_FIELDS[lock]
        ):
            raise ValueError(f"Закреплённая нота в такте {old['bar'] + 1} конфликтует с распознанной партией")
        if "technique" in fixed and (
            current["sounding_midi"] - current["base_midi"] != old["sounding_midi"] - old["base_midi"]
        ):
            raise ValueError(f"Закреплённая техника в такте {old['bar'] + 1} изменилась")
        if "time" in fixed and current["tie_destination"] != old["tie_destination"]:
            raise ValueError(f"Закреплённая длительность лиги в такте {old['bar'] + 1} изменилась")
    return {
        key: candidate[key] for key in ("score", "event_ids", "timing", "locks", "event_origins", "anchors")
    }


def keeps_clock(state):
    return (
        len(state["score"]["tracks"]) > 1
        or (bool(state["anchors"]) and not automatic_sync_clock(state))
        or state.get("manual_sync_override", False)
    )


def make_plan(state, result, saved, version, selection):
    phrase = result["transcription"]
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    choices = [PhraseChoice.model_validate(value) for value in saved["choices"]]
    keep_clock = keeps_clock(state)
    updates = None
    error = None
    preview = None
    try:
        preview = (
            project_clock_preview(state, phrase, track, saved)
            if keep_clock
            else phrase_preview(
                phrase,
                track,
                state["fret_count"],
                choices=choices,
                omitted=saved.get("omitted", ()),
                score_guide=score_guide(state),
                **selection,
            )
        )
        merged = call_worker(
            "merge_phrase",
            score_json=state["score"]["score_json"],
            phrase_score_json=preview["score_json"],
            track=track["index"],
            keep_clock=keep_clock,
        )
        score = merged["score"]
        preview.update(
            score_json=score["score_json"],
            gp_base64=merged["data"],
            track_index=track["index"],
            tempo=score["tempo"],
            bar_count=score["bar_count"],
        )
        preview["addresses"] = {
            selected_address(a, track["index"]): t for a, t in preview["addresses"].items()
        }
        preview["event_timing"] = {
            selected_address(a, track["index"]): t for a, t in preview["event_timing"].items()
        }
        if keep_clock:
            preview.update(anchors=state["anchors"], tempo_source="project", bpm=score["tempo"][0]["bpm"])
        updates = replacement_state(state, score, preview, version)
        if not keep_clock:
            updates["automatic_anchors"] = deepcopy(preview["anchors"])
    except ValueError as exc:
        error = str(exc)
        if preview is None:
            preview = phrase_preview(
                phrase,
                track,
                state["fret_count"],
                choices=choices,
                omitted=saved.get("omitted", ()),
                score_guide=score_guide(state),
                **selection,
            )
    preview.update(
        **saved,
        requested_rhythm=selection,
        rhythm_editable=not keep_clock,
        version=version,
        apply_error=error,
        can_apply=updates is not None,
        replaced_count=sum(e["track"] == track["index"] and not e["tie"] for e in state["score"]["events"]),
        target_track=track["name"],
        analysis_range=result.get("range"),
    )
    return {"version": version, "preview": preview, "updates": updates}


def project_phrase_plan(state, directory, analysis_id):
    result = phrase_analysis(state, directory, analysis_id)
    saved = review_state(state.get("phrase_reviews", {}).get(analysis_id))
    selection = RhythmSelection.model_validate(
        state.get("phrase_rhythms", {}).get(analysis_id, {})
    ).model_dump()
    version = digest(
        [
            PLAN_VERSION,
            result["id"],
            result["input_fingerprint"],
            state["event_ids"],
            state.get("event_origins", {}),
            state.get("manual_sync_override", False),
            automatic_sync_clock(state),
            saved["choices"],
            saved.get("fragment_decisions", {}),
            selection,
            *([saved["omitted"]] if saved.get("omitted") else []),
        ]
    )
    folder = directory / "phrase-plans"
    path = folder / f"{version}.json"
    if path.is_file():
        try:
            envelope = json.loads(path.read_text(encoding="utf8"))
            plan = envelope["plan"]
            if plan["version"] == version and envelope["sha256"] == digest(plan):
                # A kept/reviewed flag changes project history, not the music.
                plan["preview"].update(saved)
                return plan
        except (ValueError, KeyError, TypeError):
            pass
    plan = make_plan(state, result, saved, version, selection)
    folder.mkdir(exist_ok=True)
    temporary = path.with_suffix(f".{uuid4()}.tmp")
    try:
        temporary.write_text(
            json.dumps({"sha256": digest(plan), "plan": plan}, ensure_ascii=False), encoding="utf8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return plan


def save_phrase_decision(state, directory, analysis_id, decision):
    result = phrase_analysis(state, directory, analysis_id)
    reviews = state.setdefault("phrase_reviews", {})
    reviews[analysis_id] = apply_decision(result["transcription"], reviews.get(analysis_id), decision)
    # Validate and retain the rendered version before committing the review.
    project_phrase_plan(state, directory, analysis_id)
    return state


def save_phrase_rhythm(state, directory, analysis_id, selection):
    if keeps_clock(state):
        raise ValueError(
            "Сетка проекта закреплена якорями или другими дорожками. Используйте вкладку «Ритм» для общей сетки"
        )
    state.setdefault("phrase_rhythms", {})[analysis_id] = selection.model_dump()
    project_phrase_plan(state, directory, analysis_id)
    return state


def apply_saved_phrase(state, directory, payload):
    analysis_id = payload.get("analysis_id")
    plan = project_phrase_plan(state, directory, analysis_id)
    if plan["version"] != payload.get("version"):
        raise Conflict("Версия предпросмотра изменилась. Откройте сохранённый вариант")
    if plan["updates"] is None:
        raise ValueError(plan["preview"]["apply_error"])
    state.update(deepcopy(plan["updates"]))
    state.get("rhythm_grids", {}).pop(str(state["selected_track"]), None)
    state.setdefault("phrase_applications", []).append(
        {
            "analysis_id": analysis_id,
            "version": plan["version"],
            "track": state["selected_track"],
            "review": review_state(state.get("phrase_reviews", {}).get(analysis_id)),
            "rhythm": plan["preview"]["requested_rhythm"],
            "note_count": plan["preview"]["note_count"],
            "excluded_count": plan["preview"]["excluded_count"],
        }
    )
    return state
