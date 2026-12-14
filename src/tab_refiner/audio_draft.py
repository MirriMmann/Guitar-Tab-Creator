"""Local provisional audio draft preview. No project or filesystem writes."""

import base64
import io
import wave
from itertools import pairwise

import numpy as np

from .audio import AudioConfig, extract_features
from .gp import call_worker, import_gp
from .recording_tempo import estimate_grid
from .research_audio import ALGORITHM, short_window_observations
from .research_draft_free import candidates

MAX_AUDIO_BYTES = 11 * 1024 * 1024
TUNINGS = {
    "standard": [64, 59, 55, 50, 45, 40],
    "half-step": [63, 58, 54, 49, 44, 39],
    "drop-d": [64, 59, 55, 50, 45, 38],
}

MAX_TICKS = 1920


def make_grid(items, tuning, fret_count, capo, bpm, origin_us, *, subdivision=16):
    """Build a provisional monophonic grid with every exclusion explicit."""
    candidates([], tuning, fret_count, capo)
    if type(bpm) is not int or not 40 <= bpm <= 240:
        raise ValueError("tempo must be an integer in 40..240 BPM")
    if type(origin_us) is not int or not 0 <= origin_us <= 120_000_000:
        raise ValueError("invalid grid origin")
    if type(subdivision) is not int or subdivision not in (16, 32):
        raise ValueError("unsupported draft subdivision")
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
        start = round((item["onset_us"] - origin_us) / tick_us)
        end = max(start + 1, round((item["offset_us"] - origin_us) / tick_us))
        if item["onset_us"] < origin_us or end > 120 * subdivision:
            issues.append({"source_id": identity, "reason": "outside_grid"})
            continue
        fingering = min(item["fingerings"], key=lambda f: (f["fret"], f["string"]))
        notes.append({
            **item, "start_tick": start, "end_tick": end, "fingering": dict(fingering),
            "fingering_confirmed": False, "duration_shortened": False,
        })
    for first, second in pairwise(notes):
        if first["start_tick"] == second["start_tick"]:
            for note in (first, second):
                issues.append({"source_id": note["source_id"], "reason": "attack_collision"})
        elif first["end_tick"] > second["start_tick"]:
            first["end_tick"] = second["start_tick"]
            first["duration_shortened"] = True
    for note in notes:
        note["onset_error_us"] = round(origin_us + note["start_tick"] * tick_us - note["onset_us"])
        note["offset_error_us"] = round(origin_us + note["end_tick"] * tick_us - note["offset_us"])
    bars = (max((n["end_tick"] for n in notes), default=0) + subdivision - 1) // subdivision
    return {
        "schema": "draft-export-d1.v1", "provisional": True,
        "tuning": list(tuning), "fret_count": fret_count, "capo": capo, "bpm": bpm,
        "origin_us": origin_us, "bars": bars, "notes": notes, "issues": issues,
        "subdivision": subdivision,
        "observations": items, "exportable": bool(notes) and not issues,
        "rhythm": f"user-specified 4/4, 1/{subdivision} grid",
        "fingering_policy": "lowest relative fret, then highest string; unconfirmed",
    }


def make_adaptive_grid(items, tuning, fret_count, capo, bpm, origin_us):
    """Research candidate; finer grid only for a pure attack collision."""
    baseline = make_grid(items, tuning, fret_count, capo, bpm, origin_us)
    if baseline["issues"] and all(i["reason"] == "attack_collision" for i in baseline["issues"]):
        return make_grid(items, tuning, fret_count, capo, bpm, origin_us, subdivision=32)
    return baseline


def render_gp(report, *, include_score=False):
    """Create GP through the existing semantic round-trip gate and verify attacks."""
    if report.get("schema") != "draft-export-d1.v1" or report.get("exportable") is not True:
        raise ValueError("unresolved draft; GP export refused")
    payload = {
        key: report[key] for key in ("tuning", "fret_count", "capo", "bpm", "bars", "subdivision")
    }
    payload["notes"] = [
        {key: n[key] for key in ("midi", "start_tick", "end_tick", "fingering")}
        for n in report["notes"]
    ]
    response = call_worker("audio_draft", compact=include_score, **payload)
    data = base64.b64decode(response["data"], validate=True)
    score = import_gp(data)
    expected = [
        (tick, n["midi"], n["fingering"]["string"], n["fingering"]["fret"], tick != n["start_tick"])
        for n in report["notes"] for tick in range(n["start_tick"], n["end_tick"])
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
    if actual != expected or score["diagnostics"] or score["bar_count"] != report["bars"]:
        raise ValueError("GP reimport differs from provisional grid")
    result = {"data": response["data"], "score_verified": True}
    if include_score:
        result["score"] = score
    return result



def read_draft_items(data, bpm, tuning):
    if tuning not in TUNINGS or (bpm is not None and (type(bpm) is not int or not 40 <= bpm <= 240)):
        raise ValueError("Выберите строй и темп от 40 до 240 BPM")
    if not 0 < len(data) <= MAX_AUDIO_BYTES:
        raise ValueError("Запись превышает допустимый размер")
    try:
        with wave.open(io.BytesIO(data), "rb") as source:
            count = source.getnframes()
            if (
                source.getnchannels() != 1 or source.getsampwidth() != 2
                or source.getframerate() != 44100 or source.getcomptype() != "NONE"
                or not 4410 <= count <= 44100 * 120
            ):
                raise ValueError("Нужен WAV mono PCM16 44,1 кГц, от 0,1 до 120 секунд")
            raw = source.readframes(count)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Не удалось прочитать WAV") from exc
    if len(raw) != count * 2:
        raise ValueError("Повреждённый WAV")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    config = AudioConfig(profile="mono-clean")
    features = extract_features(samples, config)
    observations = short_window_observations(samples, config, features)
    return candidates(observations, TUNINGS[tuning], 24, 0)


def draft_grid_clock(items, bpm):
    return (bpm, 0) if bpm is not None else estimate_grid(
        item["onset_us"] for item in items if item["fingerings"]
    )


def audio_draft(data, bpm, tuning, *, adaptive_grid=False):
    items = read_draft_items(data, bpm, tuning)
    grid = make_adaptive_grid if adaptive_grid else make_grid
    bpm, origin = draft_grid_clock(items, bpm)
    report = grid(items, TUNINGS[tuning], 24, 0, bpm, origin)
    if not report["exportable"]:
        raise ValueError("Черновик не создан: нет пригодных нот или есть конфликт ритмической сетки/высоты")
    rendered = render_gp(report)
    return {
        **({"subdivision": report["subdivision"]} if adaptive_grid else {}),
        "provisional": True, "recognizer": ALGORITHM, "bpm": bpm, "origin_us": origin, "gp_roundtrip_verified": True,
        "gp_base64": rendered["data"], "note_count": len(report["notes"]),
        "duration_shortened_count": sum(n["duration_shortened"] for n in report["notes"]),
    }
