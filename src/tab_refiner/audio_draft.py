"""Local provisional audio draft preview. No project or filesystem writes."""

import base64
import io
import wave
from itertools import groupby, pairwise
from threading import Event

import numpy as np

from .fusion import TRANSCRIPTION_VERSION, recognize_recording
from .gp import call_worker, import_gp
from .notation_grid import (
    MAX_RECORDING_BARS,
    SUBDIVISIONS,
    bar_lengths,
    bars_for_ticks,
    fit_attack_ticks,
    quantization_quality,
    uniform_score_meter,
    validate_pickup,
)
from .recording_tempo import estimate_grid
from .research_draft_free import candidates

MAX_AUDIO_BYTES = 11 * 1024 * 1024
TUNINGS = {
    "standard": [64, 59, 55, 50, 45, 40],
    "half-step": [63, 58, 54, 49, 44, 39],
    "drop-d": [64, 59, 55, 50, 45, 38],
    "bass-standard": [43, 38, 33, 28],
}


def resolve_grid_overlaps(notes):
    """Allow explicitly grouped simultaneous notes on distinct strings."""
    polyphonic = any(note.get("attack_group") is not None for note in notes)
    issues = []
    for _, at_tick in groupby(notes, key=lambda n: n["start_tick"]):
        group = list(at_tick)
        if len(group) <= 1:
            continue
        simultaneous = (
            group[0].get("attack_group") is not None
            and all(n.get("attack_group") == group[0]["attack_group"] for n in group)
            and len({n["fingering"]["string"] for n in group}) == len(group)
        )
        if not simultaneous:
            issues.extend({"source_id": n["source_id"], "reason": "attack_collision"} for n in group)
    if polyphonic:
        previous = {}
        for note in notes:
            string = note["fingering"]["string"]
            first = previous.get(string)
            if first is not None and first["start_tick"] < note["start_tick"] < first["end_tick"]:
                first["end_tick"] = note["start_tick"]
                first["duration_shortened"] = True
            previous[string] = note
    else:
        for first, second in pairwise(notes):
            if first["start_tick"] < second["start_tick"] < first["end_tick"]:
                first["end_tick"] = second["start_tick"]
                first["duration_shortened"] = True
    return issues


def make_grid(
    items,
    tuning,
    fret_count,
    capo,
    bpm,
    origin_us,
    *,
    subdivision=16,
    meter=None,
    pickup_eighths=0,
    attack_ticks=None,
    triplet_ticks=(),
):
    """Build a provisional monophonic grid with every exclusion explicit."""
    candidates([], tuning, fret_count, capo)
    if type(bpm) is not int or not 40 <= bpm <= 240:
        raise ValueError("tempo must be an integer in 40..240 BPM")
    if type(origin_us) is not int or not 0 <= origin_us <= 120_000_000:
        raise ValueError("invalid grid origin")
    if type(subdivision) is not int or (
        subdivision not in SUBDIVISIONS and not (subdivision == 48 and triplet_ticks)
    ):
        raise ValueError("unsupported draft subdivision")
    time_signature = meter or "4/4"
    validate_pickup(time_signature, pickup_eighths)
    tick_limit = sum(
        bar_lengths(
            MAX_RECORDING_BARS if meter is not None else 120, subdivision, time_signature, pickup_eighths
        )
    )
    tick_us = 240_000_000 / (bpm * subdivision)
    notes, issues = [], []
    used = set()
    for item in sorted(items, key=lambda n: (n["onset_us"], n["source_id"])):
        identity = item["source_id"]
        if identity in used:
            raise ValueError("repeated observation identity")
        used.add(identity)
        if not item["fingerings"] or item["midi"] is None:
            issues.append({"source_id": identity, "reason": "unplayable_pitch"})
            continue
        start = (
            attack_ticks[item["onset_us"]]
            if attack_ticks is not None
            else round((item["onset_us"] - origin_us) / tick_us)
        )
        end = max(start + 1, round((item["offset_us"] - origin_us) / tick_us))
        if item["onset_us"] < origin_us or end > tick_limit:
            issues.append({"source_id": identity, "reason": "outside_grid"})
            continue
        fingering = min(item["fingerings"], key=lambda f: (f["fret"], f["string"]))
        notes.append(
            {
                **item,
                "start_tick": start,
                "end_tick": end,
                "fingering": dict(fingering),
                "fingering_confirmed": False,
                "duration_shortened": False,
            }
        )
    issues.extend(resolve_grid_overlaps(notes))
    for note in notes:
        note["onset_error_us"] = round(origin_us + note["start_tick"] * tick_us - note["onset_us"])
        note["offset_error_us"] = round(origin_us + note["end_tick"] * tick_us - note["offset_us"])
    bars = bars_for_ticks(
        max((n["end_tick"] for n in notes), default=0), subdivision, time_signature, pickup_eighths
    )
    return {
        "schema": "draft-export-d1.v1",
        "provisional": True,
        "tuning": list(tuning),
        "fret_count": fret_count,
        "capo": capo,
        "bpm": bpm,
        "origin_us": origin_us,
        "bars": bars,
        "notes": notes,
        "issues": issues,
        "subdivision": subdivision,
        **({"triplet_ticks": triplet_ticks} if triplet_ticks else {}),
        "observations": items,
        "exportable": bool(notes) and not issues,
        "rhythm": f"user-specified {time_signature}, 1/{subdivision} grid",
        **({"meter": time_signature, "pickup_eighths": pickup_eighths} if meter is not None else {}),
        "fingering_policy": "lowest relative fret, then highest string; unconfirmed",
    }


def make_adaptive_grid(items, tuning, fret_count, capo, bpm, origin_us):
    """Research candidate; finer grid only for a pure attack collision."""
    baseline = make_grid(items, tuning, fret_count, capo, bpm, origin_us)
    if baseline["issues"] and all(i["reason"] == "attack_collision" for i in baseline["issues"]):
        return make_grid(items, tuning, fret_count, capo, bpm, origin_us, subdivision=32)
    return baseline


def grid_timing_metrics(grid):
    notes = grid["notes"]
    if not notes:
        return {}
    attacks = {n["start_tick"]: n["onset_error_us"] for n in notes}
    onset = [abs(v) / 1000 for v in attacks.values()]
    offset = [abs(n["offset_error_us"]) / 1000 for n in notes]
    duration = [abs(n["offset_error_us"] - n["onset_error_us"]) / 1000 for n in notes]
    cursor, gaps = notes[0]["end_tick"], 0
    for note in notes[1:]:
        if note["start_tick"] > cursor:
            gaps += 1
        cursor = max(cursor, note["end_tick"])
    return {
        "attack_count": len(attacks),
        "onset_mae_ms": sum(onset) / len(onset),
        "max_onset_error_ms": max(onset),
        "offset_mae_ms": sum(offset) / len(offset),
        "duration_mae_ms": sum(duration) / len(duration),
        "internal_rest_count": gaps,
        "duration_shortened_count": sum(n.get("duration_shortened", False) for n in notes),
    }


def recording_grid_cost(grid, attack_cost, attack_count):
    return quantization_quality(
        grid_timing_metrics(grid),
        attack_cost,
        attack_count,
        [n["end_tick"] for n in grid["notes"]],
        grid["subdivision"],
        grid["subdivision"],
    )


def make_recording_grid(
    items, tuning, fret_count, capo, bpm, origin_us, *, meter="4/4", pickup_eighths=0, adaptive=True
):
    """Select a readable grid by comparing measured attacks, releases and subdivisions."""
    onsets = sorted({n["onset_us"] for n in items})
    period = 60_000_000 / bpm
    candidates = []
    for subdivision in SUBDIVISIONS if adaptive else (16,):
        try:
            ticks, cost = fit_attack_ticks(
                onsets,
                lambda time: (time - origin_us) / period,
                lambda beat: round(origin_us + beat * period),
                resolution=subdivision,
                subdivision=subdivision,
                strict=True,
            )
        except ValueError:
            continue
        grid = make_grid(
            items,
            tuning,
            fret_count,
            capo,
            bpm,
            origin_us,
            subdivision=subdivision,
            meter=meter,
            pickup_eighths=pickup_eighths,
            attack_ticks=dict(zip(onsets, ticks, strict=True)),
        )
        if not grid["exportable"]:
            continue
        grid.update(
            timing_metrics=grid_timing_metrics(grid), grid_cost=recording_grid_cost(grid, cost, len(onsets))
        )
        candidates.append(grid)
    if not candidates:
        raise ValueError(
            "Ритмическая сетка не вмещает все атаки. Попробуйте более короткий участок или другой BPM."
        )
    best = min(g["grid_cost"] for g in candidates)
    selected = min((g for g in candidates if g["grid_cost"] <= best + 2), key=lambda g: g["subdivision"])
    selected["grid_candidates"] = [
        {"subdivision": g["subdivision"], "cost": g["grid_cost"], **g["timing_metrics"]} for g in candidates
    ]
    return selected


def render_gp(report, *, include_score=False):
    """Create GP through the existing semantic round-trip gate and verify attacks."""
    if report.get("schema") != "draft-export-d1.v1" or report.get("exportable") is not True:
        raise ValueError("unresolved draft; GP export refused")
    payload = {key: report[key] for key in ("tuning", "fret_count", "capo", "bpm", "bars", "subdivision")}
    if "meter" in report:
        payload.update(meter=report["meter"], pickup_eighths=report.get("pickup_eighths", 0))
    if "triplet_ticks" in report:
        payload["triplet_ticks"] = report["triplet_ticks"]
    payload["notes"] = [
        {key: n[key] for key in ("midi", "start_tick", "end_tick", "fingering")} for n in report["notes"]
    ]
    response = call_worker("audio_draft", compact=include_score, **payload)
    data = base64.b64decode(response["data"], validate=True)
    score = import_gp(data)
    expected = [
        (tick, n["midi"], n["fingering"]["string"], n["fingering"]["fret"], tick != n["start_tick"])
        for n in report["notes"]
        for tick in range(n["start_tick"], n["end_tick"])
    ]
    actual = []
    for n in score["events"]:
        units = report["subdivision"] / 4
        position, duration = n["beat_position"], n["duration_beats"]
        start = units * position["num"] / position["den"]
        length = units * duration["num"] / duration["den"]
        if not start.is_integer() or not length.is_integer() or length < 1:
            raise ValueError("GP reimport is off the provisional grid")
        actual.extend(
            (start + offset, n["base_midi"], n["string"], n["fret"], n["tie"] or offset > 0)
            for offset in range(int(length))
        )
    if sorted(actual) != sorted(expected) or score["diagnostics"] or score["bar_count"] != report["bars"]:
        raise ValueError("GP reimport differs from provisional grid")
    if "meter" in report:
        import json

        if uniform_score_meter(json.loads(score["score_json"])) != (
            report["meter"],
            report.get("pickup_eighths", 0),
        ):
            raise ValueError("GP reimport differs from the selected meter or pickup")
    result = {"data": response["data"], "score_verified": True}
    if include_score:
        result["score"] = score
    return result


def read_wav_pcm(data, bpm, tuning):
    if tuning not in TUNINGS or (bpm is not None and (type(bpm) is not int or not 40 <= bpm <= 240)):
        raise ValueError("Выберите строй и темп от 40 до 240 BPM")
    if not 0 < len(data) <= MAX_AUDIO_BYTES:
        raise ValueError("Запись превышает допустимый размер")
    try:
        with wave.open(io.BytesIO(data), "rb") as source:
            count = source.getnframes()
            if (
                source.getnchannels() != 1
                or source.getsampwidth() != 2
                or source.getframerate() != 44100
                or source.getcomptype() != "NONE"
                or not 4410 <= count <= 44100 * 120
            ):
                raise ValueError("Нужен WAV mono PCM16 44,1 кГц, от 0,1 до 120 секунд")
            raw = source.readframes(count)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Не удалось прочитать WAV") from exc
    if len(raw) != count * 2:
        raise ValueError("Повреждённый WAV")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def recognize_wav(data, bpm, tuning):
    samples = read_wav_pcm(data, bpm, tuning)
    track = {"index": 0, "tuning": TUNINGS[tuning], "capo": 0}
    phrase, features = recognize_recording(samples, track, 24, round(len(samples) / 44100 * 1e6), Event())
    return track, phrase, features


def read_draft_items(data, bpm, tuning, *, legacy=False):
    if legacy:
        # The fixed A5/A6 research baselines still reproduce their original
        # short-window recognizer. Interactive routes use the current one.
        from .audio import AudioConfig, extract_features
        from .research_audio import short_window_observations

        samples = read_wav_pcm(data, bpm, tuning)
        config = AudioConfig(profile="mono-clean")
        baseline = extract_features(samples, config)
        observations = short_window_observations(samples, config, baseline)
        return candidates(observations, TUNINGS[tuning], 24, 0)
    # The research evidence route retains the acoustic observations.
    track, _, features = recognize_wav(data, bpm, tuning)
    return candidates(features["observations"], track["tuning"], 24, 0)


def draft_grid_clock(items, bpm):
    onsets = [item["onset_us"] for item in items if item["fingerings"]]
    if not onsets:
        raise ValueError("Черновик не создан: нет пригодных нот")
    if bpm is None:
        try:
            bpm, _ = estimate_grid(onsets)
        except ValueError:
            bpm = 120
    return bpm, min(onsets)


def audio_draft(data, bpm, tuning, *, adaptive_grid=False):
    from .phrase_preview import phrase_preview

    track, phrase, _ = recognize_wav(data, bpm, tuning)
    rendered = phrase_preview(phrase, track, 24, bpm, adaptive_grid=adaptive_grid)
    return {
        "subdivision": rendered["subdivision"],
        "provisional": True,
        "recognizer": TRANSCRIPTION_VERSION,
        "bpm": rendered["bpm"],
        "origin_us": rendered["start_us"],
        "meter": rendered["meter"],
        "pickup_eighths": rendered["pickup_eighths"],
        "tempo_source": rendered["tempo_source"],
        "timing_metrics": rendered["timing_metrics"],
        "gp_roundtrip_verified": True,
        "gp_base64": rendered["gp_base64"],
        "note_count": rendered["note_count"],
        "duration_shortened_count": rendered["duration_shortened_count"],
    }
