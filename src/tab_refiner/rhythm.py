"""Explicit beat clocks, bounded quantization and loss-guarded whole-track notation."""

import hashlib
import itertools
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import numpy as np
from pydantic import Field, model_validator

from .alignment import draft_groups
from .domain import Anchor, StrictModel, rational_value, validate_anchors
from .gp import call_worker
from .project import Conflict, utc_now
from .recording_tempo import estimate_grid

ALGORITHM = "rhythm-grid-6.24.1"


class RhythmGrid(StrictModel):
    bpm: float = Field(default=120.0, ge=30, le=300, allow_inf_nan=False)
    origin_us: int = Field(default=0, ge=0, le=600000000)
    beat_times: list[Anchor] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def clock(self):
        validate_anchors([a.model_dump() for a in self.beat_times])
        if self.beat_times and (
            self.beat_times[0].beat.num != 0 or self.beat_times[0].time_us != self.origin_us
        ):
            raise ValueError("Первая точка сетки должна быть долей 0 и совпадать с её началом")
        for a, b in zip(self.beat_times, self.beat_times[1:]):
            bpm = (
                (rational_value(b.beat.model_dump()) - rational_value(a.beat.model_dump()))
                * 60000000
                / (b.time_us - a.time_us)
            )
            if not 30 <= bpm <= 300:
                raise ValueError("Между точками сетки допустим темп 30–300 BPM")
        return self


class RhythmRequest(StrictModel):
    analysis_id: str | None = None
    auto_grid: bool = False
    source: Literal["analysis", "manual"] = "analysis"


def save_grid(state, payload):
    grid = RhythmGrid.model_validate(payload)
    state.setdefault("rhythm_grids", {})[str(state["selected_track"])] = grid.model_dump()
    return state


def current_grid(state):
    return RhythmGrid.model_validate(state.get("rhythm_grids", {}).get(str(state["selected_track"]), {}))


def clock_points(grid):
    return [(rational_value(a.beat.model_dump()), a.time_us) for a in grid.beat_times]


def clock_time(beat, grid):
    points = clock_points(grid)
    if len(points) < 2:
        return round(grid.origin_us + beat * 60000000 / grid.bpm)
    left, right = points[-2:]
    for a, b in itertools.pairwise(points):
        if beat <= b[0]:
            left, right = a, b
            break
    return round(left[1] + (beat - left[0]) * (right[1] - left[1]) / (right[0] - left[0]))


def clock_beat(time_us, grid):
    points = clock_points(grid)
    if len(points) < 2:
        return (time_us - grid.origin_us) * grid.bpm / 60000000
    left, right = points[-2:]
    for a, b in itertools.pairwise(points):
        if time_us <= b[1]:
            left, right = a, b
            break
    return left[0] + (time_us - left[1]) * (right[0] - left[0]) / (right[1] - left[1])


def tempo_candidates(onsets):
    times = np.array(sorted(set(onsets)), dtype=float)
    if len(times) < 3:
        return []
    differences = np.diff(times) / 1e6
    differences = differences[(differences >= 0.08) & (differences <= 4)]
    if len(differences) < 2:
        return []
    scores = []
    for bpm in range(40, 241):
        beats = (times - times[0]) * bpm / 60000000
        error = float(np.mean(np.minimum(abs(beats - np.round(beats)), 0.25)))
        # Beat subdivision plausibility and a regular-interval cue; not a
        # claim that the strongest onset/flux peak determines the tempo.
        intervals = differences * bpm / 60
        regularity = float(np.mean(abs(intervals - np.round(intervals * 2) / 2)))
        scores.append((error + regularity * 0.3, bpm))
    roots = []
    for score, bpm in sorted(scores):
        if all(abs(bpm - r[1]) > 4 for r in roots):
            roots.append((score, bpm))
        if len(roots) == 2:
            break
    candidates = []
    for score, bpm in roots:
        for value in (bpm, bpm / 2, bpm * 2):
            if 30 <= value <= 300:
                for origin in (int(times[0]), int(times[0] - 30000000 / value)):
                    if origin >= 0 and not any(
                        abs(c["bpm"] - value) < 1 and c["origin_us"] == origin for c in candidates
                    ):
                        candidates.append(
                            {
                                "bpm": value,
                                "origin_us": origin,
                                "cost": score,
                                "label": "Темп/половинный/двойной и две фазы; проверьте вручную",
                            }
                        )
    return candidates[:8]


def plan_path(directory: Path, plan_id):
    try:
        canonical = str(UUID(plan_id))
    except (ValueError, TypeError, AttributeError) as error:
        raise FileNotFoundError("План ритма не найден") from error
    return directory / "rhythm-plans" / f"{canonical}.json"


def plan_fingerprint(state):
    from .analysis import fingerprint

    return hashlib.sha256(
        (fingerprint(state) + json.dumps(current_grid(state).model_dump(), sort_keys=True)).encode()
    ).hexdigest()


def load_plan(directory, plan_id, state=None):
    result = json.loads(plan_path(directory, plan_id).read_text(encoding="utf8"))
    if state is not None:
        result["stale"] = result.get("algorithm") != ALGORITHM or result[
            "input_fingerprint"
        ] != plan_fingerprint(state)
        if result.get("analysis_id"):
            from .analysis import load_analysis

            result["stale"] |= load_analysis(directory, result["analysis_id"], state)["stale"]
    return result


def export_rhythm_plans(directory, state):
    return [load_plan(directory, p.stem, state) for p in sorted((directory / "rhythm-plans").glob("*.json"))]


def quantize_events(events, grid, subdivision=16, sustain="next"):
    step = 16 // subdivision
    beam = [(0.0, [])]
    for event in events:
        ideal = clock_beat(event["onset_us"], grid) * 4
        center = round(ideal / step) * step
        choices = sorted({center + k * step for k in range(-2, 3) if center + k * step >= 0})
        if "fixed_tick" in event:
            if event["fixed_tick"] < 0 or event["fixed_tick"] % step:
                raise ValueError("Принятый якорь не представим в выбранной сетке")
            choices = [event["fixed_tick"]]
        expanded = []
        for cost, path in beam:
            for tick in choices:
                if path and tick <= path[-1]:
                    continue
                error = abs(clock_time(tick / 4, grid) - event["onset_us"]) / 1000
                complexity = 0 if tick % 4 == 0 else 2 if tick % 2 == 0 else 4
                expanded.append((cost + error + complexity, path + [tick]))
        if not expanded:
            raise ValueError("Ноты слишком близки для выбранной сетки; уточните времена или темп")
        beam = sorted(expanded, key=lambda v: v[0])[:12]
    cost, path = beam[0]
    quantized = []
    for i, (event, start) in enumerate(zip(events, path)):
        target_end = clock_beat(event["offset_us"], grid) * 4
        end = max(start + step, round(target_end / step) * step)
        if i + 1 < len(path):
            end = path[i + 1] if sustain == "next" else min(end, path[i + 1])
        quantized.append(
            {
                **event,
                "start_tick": start,
                "end_tick": end,
                "onset_error_ms": (clock_time(start / 4, grid) - event["onset_us"]) / 1000,
                "offset_error_ms": (clock_time(end / 4, grid) - event["offset_us"]) / 1000,
            }
        )
    return quantized, cost


def duration_parts(start, end):
    # 1 tick = a sixteenth. Dots and ties are explicit; no implicit tuplets.
    symbols = [
        (16, 1, 0),
        (14, 2, 2),
        (12, 2, 1),
        (8, 2, 0),
        (7, 4, 2),
        (6, 4, 1),
        (4, 4, 0),
        (3, 8, 1),
        (2, 8, 0),
        (1, 16, 0),
    ]
    parts = []
    while start < end:
        boundary = min(end, (start // 16 + 1) * 16)
        length = boundary - start
        best = {0: []}
        for n in range(1, length + 1):
            options = [best[n - v] + [(v, d, dots)] for v, d, dots in symbols if n >= v]
            best[n] = min(options, key=lambda p: (len(p), sum(v[2] for v in p)))
        for ticks, duration, dots in best[length]:
            parts.append(
                {"bar": start // 16, "start_tick": start, "ticks": ticks, "duration": duration, "dots": dots}
            )
            start += ticks
    return parts


def check_supported(state):
    raw = json.loads(state["score"]["score_json"])
    masters = raw["masterbars"]
    if any(
        m.get("timesignaturenumerator", 4) != 4
        or m.get("timesignaturedenominator", 4) != 4
        or m.get("repeatcount", 0)
        or m.get("isrepeatstart")
        or m.get("alternateendings", 0)
        or m.get("isfreetime")
        or m.get("isanacrusis")
        for m in masters
    ):
        raise ValueError("Восстановление сейчас поддерживает полную партию 4/4 без повторов и затакта")
    staves = raw["tracks"][state["selected_track"]]["staves"]
    if len(staves) != 1:
        raise ValueError("Выбранная партия должна содержать один нотный стан")
    staff = staves[0]
    for bar in staff["bars"]:
        if bar.get("sustainpedals") or bar.get("similemark", 0):
            raise ValueError("Педаль или повтор такта требует ручного переноса обозначений")
        for vi, voice in enumerate(bar["voices"]):
            for beat in voice["beats"]:
                notes = beat.get("notes", [])
                if (
                    (vi and notes)
                    or len(notes) > 1
                    or beat.get("gracetype", 0)
                    or beat.get("whammybarpoints")
                    or beat.get("tupletnumerator", -1) > 0
                ):
                    raise ValueError("Нужна моноголосная партия без аккордов, триолей, grace и рычага")
                if not notes and (beat.get("text") or beat.get("automations") or beat.get("chordid")):
                    raise ValueError("Пауза содержит обозначения: перенесите их вручную перед перестройкой")
    return raw


def make_plan(state, directory, request):
    raw = check_supported(state)
    grid = current_grid(state)
    anchors = state["anchors"]
    derived_clock = (
        request.auto_grid
        and not state.get("manual_sync_override")
        and any(
            review.get("status") == "accepted"
            and review.get("accepted_patch", {}).get("anchors") == anchors
            and review.get("event_id")
            in {
                state["event_ids"][event["address"]]
                for event in state["score"]["events"]
                if event["track"] == state["selected_track"]
            }
            for review in state.get("reviews", {}).values()
        )
    )
    if derived_clock:
        anchors = []
    groups = draft_groups(state, 0, 600000000, "order")
    if not 1 <= len(groups) <= 256:
        raise ValueError("Восстановление ограничено 1–256 звуками выбранной партии")
    matches = {}
    if request.source == "analysis":
        from .analysis import load_analysis

        if not request.analysis_id:
            raise ValueError("Выберите аудиоанализ или ручные времена")
        analysis = load_analysis(directory, request.analysis_id, state)
        if analysis["stale"]:
            raise Conflict("Аудиоанализ устарел; повторите его перед восстановлением ритма")
        if any("Многие сопоставленные" in w for w in analysis["warnings"]) or (
            not state["anchors"]
            and analysis["alignment"]["observations"] > max(3, analysis["alignment"]["draft_groups"] * 1.5)
        ):
            raise ValueError(
                "Сопоставление неоднозначно или есть глобальное расхождение высоты. Уточните якоря либо используйте ручные времена"
            )
        matches = {m["event_id"]: m for m in analysis["matches"]}
        used = [o for m in analysis["matches"] for o in m["observation_ids"]]
        if len(used) != len(set(used)):
            raise ValueError("Одному звуку сопоставлено несколько записанных нот: уточните их вручную")
    events = []
    for group in groups:
        if group["members"][0]["tie"]:
            raise ValueError("Найдена лига без начальной ноты; исправьте её перед перестройкой")
        if any("time" in e["locked_fields"] for e in group["members"]):
            raise ValueError("Время ноты закреплено; снимите закрепление перед перестройкой ритма")
        match = matches.get(group["id"])
        if (
            request.source == "analysis"
            and match is None
            and not all(e["id"] in state["timing"] for e in group["members"])
        ):
            raise ValueError(
                "Не все ноты сопоставлены. Задайте времена пропущенных нот вручную и повторите анализ"
            )
        measured = group if all(e["id"] in state["timing"] for e in group["members"]) else match or group
        events.append(
            {
                "event_id": group["id"],
                "address": group["address"],
                "member_ids": [m["id"] for m in group["members"]],
                "onset_us": measured["onset_us"],
                "offset_us": measured["offset_us"],
            }
        )
        anchor = next(
            (a for a in anchors if rational_value(a["beat"]) == rational_value(group["beat_position"])),
            None,
        )
        if anchor is not None:
            tick = rational_value(anchor["beat"]) * 4
            if tick < 0 or abs(tick - round(tick)) > 1e-6:
                raise ValueError("Принятый якорь вне сетки шестнадцатых; уточните его вручную")
            events[-1]["fixed_tick"] = round(tick)
    if any(b["onset_us"] <= a["onset_us"] for a, b in itertools.pairwise(events)) or any(
        e["offset_us"] <= e["onset_us"] for e in events
    ):
        raise ValueError("Времена звуков должны возрастать и иметь положительную длительность")
    if request.auto_grid:
        bpm, origin = estimate_grid(e["onset_us"] for e in events)
        grid = RhythmGrid(bpm=float(bpm), origin_us=origin)
    for anchor in anchors:
        if abs(clock_time(rational_value(anchor["beat"]), grid) - anchor["time_us"]) > 1000:
            raise ValueError(
                f"Сетка противоречит принятому якорю на доле {rational_value(anchor['beat'])}; согласуйте точки сетки"
            )
    if events[0]["onset_us"] < grid.origin_us - 60000000 / grid.bpm / 8:
        raise ValueError("Первый звук раньше нулевой доли сетки; сдвиньте начало сетки")
    variants = []
    modes = ((16, "next"), (16, "acoustic"), (8, "next"))
    if request.auto_grid:
        modes = ((16, "acoustic"), (16, "next"), (8, "next"))
    for subdivision, sustain in modes:
        variant = {
            "subdivision": subdivision,
            "sustain": sustain,
            "cost": None,
            "events": [],
            "bars": len(raw["masterbars"]),
            "max_onset_error_ms": None,
        }
        try:
            quantized, cost = quantize_events(events, grid, subdivision, sustain)
            max_tick = max(e["end_tick"] for e in quantized)
            if max_tick > 128 * 16:
                raise ValueError("План длиннее 128 тактов; проверьте темп и начало сетки")
            variant.update(
                cost=cost,
                events=quantized,
                bars=max(len(raw["masterbars"]), math.ceil(max_tick / 16)),
                max_onset_error_ms=max(abs(e["onset_error_ms"]) for e in quantized),
            )
            checked, _, _ = build_score(state, variant, grid, raw)
            call_worker("export", score_json=checked["score_json"])
            variant.update(actionable=True, blocked_reason=None)
        except ValueError as error:
            variant.update(actionable=False, blocked_reason=str(error))
        variants.append(variant)
    result = {
        "id": str(uuid4()),
        "algorithm": ALGORITHM,
        "created_at": utc_now(),
        "project_id": state["id"],
        "input_fingerprint": plan_fingerprint(state),
        "grid": grid.model_dump(),
        "auto_grid": request.auto_grid,
        "replaces_phrase_clock": derived_clock,
        "analysis_id": request.analysis_id if request.source == "analysis" else None,
        "source": request.source,
        "variants": variants,
        "tempo_candidates": tempo_candidates([e["onset_us"] for e in events]),
        "warnings": [
            "Перестраивается вся выбранная партия. Темп GP заменяется сеткой для всех дорожек; их ноты сохраняются. Акустический хвост и нотная длительность различаются. Исходные времена сохраняются в плане."
        ],
    }
    path = plan_path(directory, result["id"])
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(f".{uuid4()}.tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)
    return result


def build_score(state, variant, grid, raw=None, *, preserve_recording=False):
    raw = deepcopy(raw) if raw is not None else check_supported(state)
    track = state["selected_track"]
    staff = raw["tracks"][track]["staves"][0]
    templates = deepcopy(staff["bars"])

    def ids(value):
        if isinstance(value, dict):
            yield value.get("id", 0)
            for item in value.values():
                yield from ids(item)
        elif isinstance(value, list):
            for item in value:
                yield from ids(item)

    numeric = max(ids(raw)) + 1

    def fresh():
        nonlocal numeric
        numeric += 1
        return numeric

    bars = [
        {
            **deepcopy(templates[min(i, len(templates) - 1)]),
            "id": fresh(),
            "voices": [{"id": fresh(), "beats": []}],
        }
        for i in range(variant["bars"])
    ]
    mapping, timeline = {}, {}

    def append(part, beat, source_id=None, source_address=None, recording=None):
        beat.update(id=fresh(), duration=part["duration"], dots=part["dots"], isempty=False)
        for key in ("displaystart", "playbackstart", "displayduration", "playbackduration"):
            beat.pop(key, None)
        voice = bars[part["bar"]]["voices"][0]
        if source_id:
            beat["notes"][0]["id"] = fresh()
            address = f"{track}/0/{part['bar']}/0/{len(voice['beats'])}/0"
            mapping[address] = (source_id, source_address)
            start, end = part["start_tick"], part["start_tick"] + part["ticks"]
            if recording is None:
                onset, offset = clock_time(start / 4, grid), clock_time(end / 4, grid)
            else:
                a, b = recording["start_tick"], recording["end_tick"]
                duration = recording["offset_us"] - recording["onset_us"]
                onset = recording["onset_us"] + round((start - a) * duration / (b - a))
                offset = recording["onset_us"] + round((end - a) * duration / (b - a))
            timeline[address] = {"onset_us": onset, "offset_us": max(onset + 1, offset)}
        voice["beats"].append(beat)

    tie_links = ("tieoriginnoteid", "tiedestinationnoteid")
    cursor = 0
    for event in variant["events"]:
        for part in duration_parts(cursor, event["start_tick"]):
            append(part, {"notes": []})
        _, si, bi, vi, bei, ni = map(int, event["address"].split("/"))
        source_beat = raw["tracks"][track]["staves"][si]["bars"][bi]["voices"][vi]["beats"][bei]
        parts = duration_parts(event["start_tick"], event["end_tick"])
        if len(parts) > 1 and any("technique" in state["locks"].get(m, []) for m in event["member_ids"]):
            raise ValueError("Техника закреплена и нота требует разбиения; уточните её вручную")
        note = source_beat["notes"][ni]
        if len(parts) > 1 and (note.get("bendpoints") or source_beat.get("whammybarpoints")):
            raise ValueError(
                "Бенд пересекает разбиение длительности: точную кривую нужно распределить вручную"
            )
        if len(event["member_ids"]) > 1:
            # Folding tied notes with distinct expressive content would lose it.
            members = [
                e for e in state["score"]["events"] if state["event_ids"][e["address"]] in event["member_ids"]
            ]
            if any(e["bend_points"] or e["slide_out"] or e["hammer"] or e["vibrato"] for e in members[1:]):
                raise ValueError("Продолжение лиги содержит технику; восстановите эту цепочку вручную")
            for member in members[1:]:
                _, ms, mb, mv, me, _mn = map(int, member["address"].split("/"))
                continued = raw["tracks"][track]["staves"][ms]["bars"][mb]["voices"][mv]["beats"][me]

                def identity(n):
                    return {k: v for k, v in n.items() if k not in ("id", "istiedestination", *tie_links)}

                if identity(continued["notes"][_mn]) != identity(note):
                    raise ValueError("Продолжение лиги содержит отличающиеся поля ноты; сохраните их вручную")
                if (
                    continued.get("text")
                    or continued.get("lyrics")
                    or continued.get("automations")
                    or continued.get("chordid")
                ):
                    raise ValueError("Продолжение лиги содержит обозначения; сохраните их вручную")
        previous_note = None
        for i, part in enumerate(parts):
            beat = deepcopy(source_beat)
            beat["notes"] = [deepcopy(note)]
            rebuilt_note = beat["notes"][0]
            # Old links address removed notes. Rebuild the chain with fresh IDs.
            for field in tie_links:
                rebuilt_note.pop(field, None)
            rebuilt_note["istiedestination"] = i > 0
            if i < len(parts) - 1:
                beat["notes"][0].update(slideouttype=0, ishammerpullorigin=False)
            if i:
                beat.update(text="", lyrics=None, automations=[])
                beat["notes"][0]["slideintype"] = 0
            append(
                part,
                beat,
                event["event_id"] if i == 0 else str(uuid4()),
                event["address"],
                event if preserve_recording else None,
            )
            if previous_note is not None:
                previous_note["tiedestinationnoteid"] = rebuilt_note["id"]
                rebuilt_note["tieoriginnoteid"] = previous_note["id"]
            previous_note = rebuilt_note
        cursor = event["end_tick"]
    for part in duration_parts(cursor, variant["bars"] * 16):
        append(part, {"notes": []})
    staff["bars"] = bars
    while len(raw["masterbars"]) < variant["bars"]:
        raw["masterbars"].append(
            {"timesignaturenumerator": 4, "timesignaturedenominator": 4, "tempoautomations": []}
        )
    # Append silent bars only; existing bars/notes of other staves stay intact.
    for ti, t in enumerate(raw["tracks"]):
        for si, s in enumerate(t["staves"]):
            if ti == track and si == 0:
                continue
            while len(s["bars"]) < variant["bars"]:
                s["bars"].append(
                    {
                        "id": fresh(),
                        "voices": [
                            {
                                "id": fresh(),
                                "beats": [{"id": fresh(), "duration": 1, "notes": [], "isempty": False}],
                            }
                        ],
                    }
                )
    points = clock_points(grid)
    tempo = (
        [(0, grid.bpm)]
        if len(points) < 2
        else [(a[0], (b[0] - a[0]) * 60000000 / (b[1] - a[1])) for a, b in itertools.pairwise(points)]
    )
    for master in raw["masterbars"]:
        master["tempoautomations"] = []
    for beat, bpm in tempo:
        if beat >= len(raw["masterbars"]) * 4:
            continue
        bar = int(beat // 4)
        raw["masterbars"][bar]["tempoautomations"].append(
            {"islinear": False, "type": 0, "value": bpm, "ratioposition": (beat - bar * 4) / 4}
        )
    result = call_worker("describe", score_json=json.dumps(raw))
    if any(d["track"] == track for d in result["diagnostics"]):
        raise ValueError("После перестройки остался неверный такт; план не применяется")
    return result, mapping, timeline


def apply_plan(state, directory, payload):
    plan = load_plan(directory, payload.get("plan_id"), state)
    if plan["stale"]:
        raise Conflict("План ритма устарел; повторите предварительный просмотр")
    index = payload.get("variant")
    if type(index) is not int or not 0 <= index < len(plan["variants"]):
        raise ValueError("Выберите вариант ритма")
    variant = plan["variants"][index]
    if not variant["actionable"]:
        raise ValueError(variant["blocked_reason"])
    grid = RhythmGrid.model_validate(plan["grid"])
    score, mapping, timeline = build_score(
        state, variant, grid, preserve_recording=plan.get("auto_grid", False)
    )
    old_ids = state["event_ids"].copy()
    old_origins = state.get("event_origins", {}).copy()
    old_locks = state["locks"].copy()
    sources = {e["event_id"]: e for e in variant["events"]}
    state["score"] = score
    state["event_ids"] = {}
    for event in score["events"]:
        address = event["address"]
        if address in mapping:
            event_id, origin = mapping[address]
            root = old_ids[origin]
            state["event_ids"][address] = event_id
            state.setdefault("event_origins", {})[event_id] = old_origins.get(root, origin)
            state["timing"][event_id] = timeline[address]
            member_ids = sources[root]["member_ids"]
            state["locks"][event_id] = sorted(set().union(*(set(old_locks.get(m, [])) for m in member_ids)))
        else:
            state["event_ids"][address] = old_ids.get(address, str(uuid4()))
    points = clock_points(grid)
    if len(points) < 2:
        points = [(0, grid.origin_us), (4, clock_time(4, grid))]
    if plan.get("auto_grid") and (not state["anchors"] or plan.get("replaces_phrase_clock")):
        attacks = variant["events"]
        stride = max(1, (len(attacks) + 125) // 126)
        selected = attacks[:-1:stride] + attacks[-1:]
        points = [(e["start_tick"] / 4, e["onset_us"]) for e in selected]
    new_anchors = [{"beat": {"num": round(b * 1000000), "den": 1000000}, "time_us": t} for b, t in points]
    combined = {rational_value(a["beat"]): a for a in new_anchors}
    if plan.get("replaces_phrase_clock"):
        if state.get("manual_sync_override"):
            raise Conflict("Синхронизация была изменена вручную; повторите предпросмотр")
    else:
        combined.update({rational_value(a["beat"]): a for a in state["anchors"]})
    if plan.get("auto_grid"):
        save_grid(state, plan["grid"])
    state["anchors"] = validate_anchors(list(combined.values()))
    state.setdefault("rhythm_edits", []).append(
        {"plan_id": plan["id"], "variant": index, "source_events": variant["events"], "grid": plan["grid"]}
    )
    return state
