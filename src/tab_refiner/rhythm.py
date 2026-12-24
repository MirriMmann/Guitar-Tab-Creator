"""Explicit beat clocks, bounded quantization and loss-guarded whole-track notation."""

import hashlib
import itertools
import json
from bisect import bisect_right
from copy import deepcopy
from itertools import accumulate
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from pydantic import Field, model_validator

from .alignment import draft_groups
from .domain import (
    Anchor,
    StrictModel,
    automatic_sync_clock,
    events_with_time,
    rational_value,
    score_time_us,
    validate_anchors,
)
from .gp import call_worker
from .notation_grid import (
    MAX_RECORDING_BARS,
    METERS,
    Meter,
    MeterChoice,
    bar_lengths,
    bars_for_ticks,
    fit_attack_ticks,
    quantization_quality,
    split_duration,
    uniform_score_meter,
    validate_pickup,
)
from .project import Conflict, utc_now
from .recording_tempo import measured_accents, recording_meter, tempo_options

ALGORITHM = "rhythm-grid-10.1"


class RhythmGrid(StrictModel):
    bpm: float = Field(default=120.0, ge=30, le=300, allow_inf_nan=False)
    origin_us: int = Field(default=0, ge=0, le=600000000)
    meter: Meter = "4/4"
    pickup_eighths: int = 0
    beat_times: list[Anchor] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def clock(self):
        validate_pickup(self.meter, self.pickup_eighths)
        raw_points = [a.model_dump() for a in self.beat_times]
        if raw_points != validate_anchors(raw_points):
            raise ValueError("Точки сетки должны следовать по возрастанию долей")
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
    meter: MeterChoice = "auto"
    pickup_eighths: int | None = Field(default=None, ge=0, le=7)


def parse_grid(state, payload):
    if "meter" not in payload:
        try:
            meter, pickup = uniform_score_meter(json.loads(state["score"]["score_json"]))
        except ValueError:
            meter, pickup = "4/4", 0
        payload = {"meter": meter, "pickup_eighths": pickup, **payload}
    return RhythmGrid.model_validate(payload)


def save_grid(state, payload):
    grid = parse_grid(state, payload)
    state.setdefault("rhythm_grids", {})[str(state["selected_track"])] = grid.model_dump()
    return state


def current_grid(state):
    return parse_grid(state, state.get("rhythm_grids", {}).get(str(state["selected_track"]), {}))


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


def tempo_candidates(onsets, *, options=None):
    options = options or tempo_options(onsets)
    candidates = []
    for fit in options["tempo_candidates"]:
        for origin in (fit["origin_us"], round(fit["origin_us"] - 30_000_000 / fit["bpm"])):
            if origin >= 0:
                candidates.append({**fit, "origin_us": origin})
    return candidates


def plan_path(directory: Path, plan_id):
    try:
        canonical = str(UUID(plan_id))
    except (ValueError, TypeError, AttributeError) as error:
        raise FileNotFoundError("План ритма не найден") from error
    return directory / "rhythm-plans" / f"{canonical}.json"


def plan_fingerprint(state):
    from .analysis import fingerprint

    return hashlib.sha256(
        (
            fingerprint(state)
            + json.dumps(
                [
                    current_grid(state).model_dump(),
                    automatic_sync_clock(state),
                    state.get("manual_sync_override", False),
                ],
                sort_keys=True,
            )
        ).encode()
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


def quantize_events(events, grid, subdivision=16, sustain="next", *, strict=False):
    resolution = max(16, subdivision)
    units, step = resolution / 4, resolution // subdivision
    fixed = {}
    for i, event in enumerate(events):
        beat = event.get("fixed_beat")
        if beat is None and "fixed_tick" in event:
            beat = event["fixed_tick"] / 4
        if beat is not None:
            tick = beat * units
            if abs(tick - round(tick)) > 1e-6:
                raise ValueError("Принятый якорь не представим в выбранной сетке")
            fixed[i] = round(tick)
    path, cost = fit_attack_ticks(
        [event["onset_us"] for event in events],
        lambda time: clock_beat(time, grid),
        lambda beat: clock_time(beat, grid),
        resolution=resolution,
        subdivision=subdivision,
        fixed=fixed,
        strict=strict,
    )
    quantized = []
    for i, (event, start) in enumerate(zip(events, path, strict=True)):
        target_end = clock_beat(event["offset_us"], grid) * units
        end = max(start + step, round(target_end / step) * step)
        if i + 1 < len(path):
            end = path[i + 1] if sustain == "next" else min(end, path[i + 1])
        quantized.append(
            {
                **event,
                "start_tick": start,
                "end_tick": end,
                "onset_error_ms": (clock_time(start / units, grid) - event["onset_us"]) / 1000,
                "offset_error_ms": (clock_time(end / units, grid) - event["offset_us"]) / 1000,
            }
        )
    return quantized, cost


def duration_parts(start, end):
    return split_duration(start, end)


def timing_metrics(events):
    count = len(events)
    return {
        "onset_mae_ms": sum(abs(e["onset_error_ms"]) for e in events) / count,
        "offset_mae_ms": sum(abs(e["offset_error_ms"]) for e in events) / count,
        "duration_mae_ms": sum(abs(e["offset_error_ms"] - e["onset_error_ms"]) for e in events) / count,
        "max_onset_error_ms": max(abs(e["onset_error_ms"]) for e in events),
        "internal_rest_count": sum(a["end_tick"] < b["start_tick"] for a, b in itertools.pairwise(events)),
    }


def automatic_grid(anchors, tempo, signature):
    origin = tempo["origin_us"]
    bpm = tempo["bpm"]
    points = list(anchors)
    if anchors:
        first = anchors[0]
        beat = rational_value(first["beat"])
        if beat < 0:
            raise ValueError("Для сетки нужны якоря на неотрицательных долях")
        if beat == 0:
            origin = first["time_us"]
        else:
            origin = min(origin, round(first["time_us"] - beat * 60_000_000 / bpm))
            points.insert(0, {"beat": {"num": 0, "den": 1}, "time_us": origin})
    if origin < 0:
        raise ValueError("Первый якорь задаёт отрицательное начало сетки; уточните темп или якоря")
    return RhythmGrid(
        bpm=float(bpm),
        origin_us=origin,
        beat_times=points,
        meter=signature["meter"],
        pickup_eighths=signature["pickup_eighths"],
    )


def check_supported(state):
    raw = json.loads(state["score"]["score_json"])
    masters = raw["masterbars"]
    uniform_score_meter(raw)
    if any(
        m.get("repeatcount", 0)
        or m.get("isrepeatstart")
        or m.get("alternateendings", 0)
        or m.get("isfreetime")
        for m in masters
    ):
        raise ValueError("Восстановление поддерживает постоянный размер без повторов и свободных тактов")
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
    derived_clock = request.auto_grid and automatic_sync_clock(state)
    if derived_clock:
        anchors = []
    groups = draft_groups(state, 0, 600000000, "order")
    if not 1 <= len(groups) <= 256:
        raise ValueError("Восстановление ограничено 1–256 звуками выбранной партии")
    matches = {}
    analysis = None
    used = []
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
            events[-1]["fixed_beat"] = rational_value(anchor["beat"])
    if any(b["onset_us"] <= a["onset_us"] for a, b in itertools.pairwise(events)) or any(
        e["offset_us"] <= e["onset_us"] for e in events
    ):
        raise ValueError("Времена звуков должны возрастать и иметь положительную длительность")
    onsets = [e["onset_us"] for e in events]

    def pulse_quality(bpm):
        test_grid = RhythmGrid(
            bpm=float(bpm), origin_us=onsets[0], meter=grid.meter, pickup_eighths=grid.pickup_eighths
        )
        costs = []
        for subdivision in (16, 32, 64):
            try:
                quantized, cost = quantize_events(events, test_grid, subdivision, "acoustic", strict=True)
            except ValueError:
                continue
            costs.append(
                quantization_quality(
                    timing_metrics(quantized),
                    cost,
                    len(events),
                    [e["end_tick"] for e in quantized],
                    subdivision,
                    subdivision,
                )
            )
        return min(costs, default=None)

    tempo = tempo_options(onsets, grid_quality=pulse_quality if request.auto_grid and not anchors else None)
    original_meter, original_pickup = uniform_score_meter(raw)
    multi_track = len(raw["tracks"]) > 1
    if not request.auto_grid and (request.meter != "auto" or request.pickup_eighths is not None):
        manual = grid.model_dump()
        if request.meter != "auto" and request.meter != grid.meter:
            manual.update(meter=request.meter, pickup_eighths=0)
        if request.pickup_eighths is not None:
            manual["pickup_eighths"] = request.pickup_eighths
        grid = RhythmGrid.model_validate(manual)
    signature = {
        "meter": grid.meter,
        "pickup_eighths": grid.pickup_eighths,
        "meter_source": "manual",
        "meter_candidates": [],
    }
    if request.auto_grid:
        features = analysis.get("features", {}) if analysis else {}
        if multi_track and (
            request.meter not in ("auto", original_meter)
            or request.pickup_eighths not in (None, original_pickup)
        ):
            raise ValueError("Размер и затакт общие для всех дорожек. Сохраните существующий размер проекта")
        signature = recording_meter(
            onsets,
            tempo["bpm"],
            measured_accents(events, features.get("frames", [])),
            meter=original_meter if multi_track else request.meter,
            pickup_eighths=original_pickup if multi_track else request.pickup_eighths,
        )
        if multi_track:
            signature["meter_source"] = "project"
        grid = automatic_grid(anchors, tempo, signature)
    if multi_track and (grid.meter, grid.pickup_eighths) != (original_meter, original_pickup):
        raise ValueError("Размер и затакт общие для всех дорожек. Сохраните существующий размер проекта")
    for anchor in anchors:
        if abs(clock_time(rational_value(anchor["beat"]), grid) - anchor["time_us"]) > 1000:
            raise ValueError(
                f"Сетка противоречит принятому якорю на доле {rational_value(anchor['beat'])}; согласуйте точки сетки"
            )
    if events[0]["onset_us"] < grid.origin_us - 60000000 / grid.bpm / 8:
        raise ValueError("Первый звук раньше нулевой доли сетки; сдвиньте начало сетки")
    variants = []
    modes = (
        ((16, "acoustic"), (16, "next"), (8, "next"))
        if request.auto_grid
        else ((16, "next"), (16, "acoustic"), (8, "next"))
    )
    plan_clock = {"auto_grid": request.auto_grid, "replaces_phrase_clock": derived_clock}
    for subdivision, sustain in (*modes, (32, "acoustic"), (64, "acoustic")):
        fine = subdivision > 16
        if fine and not request.auto_grid and any(v["actionable"] for v in variants):
            break
        resolution = max(16, subdivision)
        variant = {
            "subdivision": subdivision,
            "resolution": resolution,
            "sustain": sustain,
            "cost": None,
            "events": [],
            "bars": len(raw["masterbars"]),
            "max_onset_error_ms": None,
        }
        try:
            quantized, cost = quantize_events(events, grid, subdivision, sustain, strict=request.auto_grid)
            count = bars_for_ticks(
                max(e["end_tick"] for e in quantized), resolution, grid.meter, grid.pickup_eighths
            )
            if count > MAX_RECORDING_BARS:
                raise ValueError(f"План длиннее {MAX_RECORDING_BARS} тактов; проверьте темп и начало сетки")
            metrics = timing_metrics(quantized)
            quality = quantization_quality(
                metrics, cost, len(events), [e["end_tick"] for e in quantized], resolution, subdivision
            )
            variant.update(
                cost=cost,
                quality=quality,
                events=quantized,
                bars=max(len(raw["masterbars"]), count),
                timing_metrics=metrics,
                max_onset_error_ms=metrics["max_onset_error_ms"],
            )
            if fine and any(
                v["actionable"] and v["sustain"] == "acoustic" and v["quality"] <= quality + 1
                for v in variants
            ):
                continue
            checked, _, _ = build_score(state, variant, grid, raw)
            anchors_after = plan_anchors(state, variant, grid, plan_clock)
            variant["other_tracks"] = check_other_tracks(state, checked, anchors_after)
            call_worker("export", score_json=checked["score_json"])
            variant.update(actionable=True, blocked_reason=None)
        except ValueError as error:
            variant.update(actionable=False, blocked_reason=str(error))
            if fine and any(v["actionable"] for v in variants):
                continue
        variants.append(variant)
    if request.auto_grid:
        variants.sort(
            key=lambda v: (not v["actionable"], v["sustain"] != "acoustic", v.get("quality", float("inf")))
        )
    result = {
        "id": str(uuid4()),
        "algorithm": ALGORITHM,
        "created_at": utc_now(),
        "project_id": state["id"],
        "input_fingerprint": plan_fingerprint(state),
        "grid": grid.model_dump(),
        **plan_clock,
        "analysis_id": request.analysis_id if request.source == "analysis" else None,
        "source": request.source,
        "variants": variants,
        "tempo_candidates": tempo_candidates(onsets, options=tempo),
        "tempo_source": tempo["tempo_source"] if request.auto_grid else "manual",
        "tempo_ambiguous": tempo["tempo_ambiguous"],
        "meter_source": signature["meter_source"],
        "meter_candidates": signature["meter_candidates"],
        "excluded_observations": max(0, analysis["alignment"]["observations"] - len(set(used)))
        if analysis
        else 0,
        "leading_silence_us": max(
            0, onsets[0] - (analysis.get("range", {}).get("start_us", 0) if analysis else 0)
        ),
        "warnings": [
            "Перестраивается вся выбранная партия. Темп GP общий для всех дорожек. Времена звука и нотный ритм сохраняются отдельно."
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
    resolution = variant.get("resolution", 16)
    units = resolution / 4
    lengths = bar_lengths(variant["bars"], resolution, grid.meter, grid.pickup_eighths)
    boundaries = [0, *accumulate(lengths)]
    numerator, denominator = METERS[grid.meter]

    def parts_for(start, end):
        return split_duration(start, end, resolution, grid.meter, grid.pickup_eighths)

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
                onset, offset = clock_time(start / units, grid), clock_time(end / units, grid)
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
        for part in parts_for(cursor, event["start_tick"]):
            append(part, {"notes": []})
        _, si, bi, vi, bei, ni = map(int, event["address"].split("/"))
        source_beat = raw["tracks"][track]["staves"][si]["bars"][bi]["voices"][vi]["beats"][bei]
        parts = parts_for(event["start_tick"], event["end_tick"])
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
    for part in parts_for(cursor, boundaries[-1]):
        append(part, {"notes": []})
    staff["bars"] = bars
    while len(raw["masterbars"]) < variant["bars"]:
        raw["masterbars"].append({"tempoautomations": []})
    for i, master in enumerate(raw["masterbars"]):
        master.update(
            timesignaturenumerator=numerator,
            timesignaturedenominator=denominator,
            isanacrusis=bool(i == 0 and grid.pickup_eighths),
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
                                "beats": [
                                    {
                                        "id": fresh(),
                                        "duration": part["duration"],
                                        "dots": part["dots"],
                                        "notes": [],
                                        "isempty": False,
                                    }
                                    for part in parts_for(
                                        boundaries[len(s["bars"])], boundaries[len(s["bars"]) + 1]
                                    )
                                ],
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
        tick = beat * units
        if tick >= boundaries[-1]:
            continue
        bar = bisect_right(boundaries, tick) - 1
        raw["masterbars"][bar]["tempoautomations"].append(
            {
                "islinear": False,
                "type": 0,
                "value": bpm,
                "ratioposition": (tick - boundaries[bar]) / lengths[bar],
            }
        )
    result = call_worker("describe", score_json=json.dumps(raw))
    if any(d["track"] == track for d in result["diagnostics"]):
        raise ValueError("После перестройки остался неверный такт; план не применяется")
    return result, mapping, timeline


def plan_anchors(state, variant, grid, plan):
    points = clock_points(grid)
    if len(points) < 2:
        points = [(0, grid.origin_us), (4, clock_time(4, grid))]
    replace = plan.get("replaces_phrase_clock")
    if plan.get("auto_grid") and (not state["anchors"] or replace):
        attacks = variant["events"]
        units = variant.get("resolution", 16) / 4
        stride = max(1, (len(attacks) + 125) // 126)
        selected = attacks[:-1:stride] + attacks[-1:]
        points = [(e["start_tick"] / units, e["onset_us"]) for e in selected]
        points.append((attacks[-1]["end_tick"] / units, attacks[-1]["offset_us"]))
        if points[0][0] > 0 and grid.origin_us < points[0][1]:
            points.insert(0, (0, grid.origin_us))
    new = [{"beat": {"num": round(b * 1000000), "den": 1000000}, "time_us": t} for b, t in points]
    combined = {rational_value(a["beat"]): a for a in new}
    if replace:
        if state.get("manual_sync_override"):
            raise Conflict("Синхронизация была изменена вручную; повторите предварительный просмотр")
    else:
        combined.update({rational_value(a["beat"]): a for a in state["anchors"]})
    return validate_anchors(list(combined.values()))


def check_other_tracks(state, score, anchors):
    track = state["selected_track"]
    before_score = [e for e in state["score"]["events"] if e["track"] != track]
    if before_score != [e for e in score["events"] if e["track"] != track]:
        raise ValueError("Изменилась нотная партия другой дорожки")
    old = [e for e in events_with_time(state) if e["track"] != track]
    current = {
        e["id"]: e
        for e in events_with_time({**state, "score": {**score, "events": before_score}, "anchors": anchors})
    }
    shifts, playback_shifts = [], []
    for event in old:
        updated = current[event["id"]]
        movement = max(abs(updated[k] - event[k]) for k in ("onset_us", "offset_us"))
        beat = rational_value(event["beat_position"])
        end = beat + rational_value(event["duration_beats"])
        playback = max(
            abs(score_time_us(b, score["tempo"]) - score_time_us(b, state["score"]["tempo"]))
            for b in (beat, end)
        )
        if "time" in event["locked_fields"] and (movement or playback):
            raise ValueError("Изменение общей сетки затрагивает закреплённое время другой дорожки")
        shifts.append(movement)
        playback_shifts.append(playback)
    return {
        "note_count": len(old),
        "max_recording_shift_ms": max(shifts, default=0) / 1000,
        "max_playback_shift_ms": max(playback_shifts, default=0) / 1000,
    }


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
    score, mapping, timeline = build_score(state, variant, grid, preserve_recording=True)
    anchors = plan_anchors(state, variant, grid, plan)
    check_other_tracks(state, score, anchors)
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
    save_grid(state, plan["grid"])
    if plan.get("auto_grid"):
        if not state["anchors"] or plan.get("replaces_phrase_clock"):
            state["automatic_anchors"] = deepcopy(anchors)
    else:
        state["manual_sync_override"] = True
    state["anchors"] = anchors
    state.setdefault("rhythm_edits", []).append(
        {"plan_id": plan["id"], "variant": index, "source_events": variant["events"], "grid": plan["grid"]}
    )
    return state
