"""Build a provisional score and a recording clock from the selected attacks."""

import json
from collections import Counter
from fractions import Fraction
from threading import Event

from .audio import decode_pcm
from .audio_draft import TUNINGS, make_recording_grid, render_gp
from .domain import validate_anchors
from .fusion import recognize_recording
from .media import binaries, run_process
from .media_input import input_options, media_type
from .phrase_review import fragment_points, review_points, reviewed_notes
from .phrase_rhythm import phrase_grid
from .recording_tempo import recording_meter, tempo_options

MAX_VIDEO_BYTES = 128 * 1024 * 1024
MAX_VIDEO_SECONDS = 120


def phrase_preview(
    phrase,
    track,
    fret_count,
    bpm=None,
    *,
    choices=(),
    omitted=(),
    adaptive_grid=True,
    meter="auto",
    pickup_eighths=None,
    score_guide=None,
    contextual=True,
):
    points = review_points(phrase)
    notes = reviewed_notes(phrase["notes"], [*points, *fragment_points(phrase)], choices, omitted)
    if phrase["status"] != "provisional" or not notes:
        raise ValueError("Для предпросмотра нужны распознанные ноты")
    onsets = sorted({n["onset_us"] for n in notes})
    origin = onsets[0]
    items = [
        {
            "source_id": n["observation_id"],
            "midi": n["midi"],
            "onset_us": n["onset_us"] - origin,
            "offset_us": n["offset_us"] - origin,
            "fingerings": [{"string": n["string"], "fret": n["fret"]}],
            **({"attack_group": n["attack_group"]} if "attack_group" in n else {}),
        }
        for n in notes
    ]

    # The notation starts at the first measured sound, even for a late excerpt.
    guide = {
        n["observation_id"]: score_guide[n["source_event_id"]]
        for n in notes
        if score_guide and n.get("source_event_id") in score_guide
    }

    def for_tempo(value):
        if adaptive_grid and contextual:
            return phrase_grid(
                items,
                track,
                fret_count,
                value,
                onsets,
                phrase.get("rhythm_accents", []),
                meter,
                pickup_eighths,
                flexible=bpm is None,
                guide=guide,
            )
        signature = recording_meter(
            onsets,
            value,
            phrase.get("rhythm_accents", []),
            meter=meter,
            pickup_eighths=pickup_eighths,
        )
        grid = make_recording_grid(
            items,
            track["tuning"],
            fret_count,
            track["capo"],
            value,
            0,
            meter=signature["meter"],
            pickup_eighths=signature["pickup_eighths"],
            adaptive=adaptive_grid,
        )
        return grid, signature

    evaluated = {}

    def quality(value):
        try:
            evaluated[value] = for_tempo(value)
            return evaluated[value][0]["grid_cost"]
        except ValueError:
            return None

    tempo = tempo_options(onsets, bpm, grid_quality=quality, compare_octaves=adaptive_grid and contextual)
    grid, signature = evaluated.get(tempo["bpm"]) or for_tempo(tempo["bpm"])
    rendered = render_phrase(phrase, notes, grid, origin, tempo["tempo_source"], points)
    rendered.update(
        local_clock=grid.get("local_clock", False),
        triplet_count=len(grid.get("triplet_ticks", ())),
        tempo_candidates=tempo["tempo_candidates"],
        tempo_ambiguous=tempo["tempo_ambiguous"],
        meter_source=signature["meter_source"],
        meter_candidates=signature["meter_candidates"],
        leading_silence_us=max(0, origin - phrase.get("analysis_start_us", 0)),
        duration_shortened_count=sum(n["duration_shortened"] for n in grid["notes"]),
    )
    return rendered


def limited_anchors(anchors):
    if len(anchors) > 128:
        anchors = [anchors[round(i * (len(anchors) - 1) / 127)] for i in range(128)]
    return validate_anchors(anchors)


def render_phrase(phrase, notes, grid, origin, tempo_source, points):
    gp = render_gp(grid, include_score=True)
    step = Fraction(4, grid["subdivision"])

    def anchor(tick, time_us):
        beat = tick * step
        return {"beat": {"num": beat.numerator, "den": beat.denominator}, "time_us": time_us}

    starts = {}
    for n in grid["notes"]:
        starts[n["start_tick"]] = min(starts.get(n["start_tick"], n["onset_us"]), n["onset_us"])
    anchors = [anchor(tick, onset + origin) for tick, onset in sorted(starts.items())]
    last = max(grid["notes"], key=lambda n: (n["end_tick"], n["offset_us"]))
    anchors.append(anchor(last["end_tick"], max(n["offset_us"] for n in grid["notes"]) + origin))
    score = gp["score"]
    source = {note["observation_id"]: note for note in notes}
    attacks = {(n["start_tick"], n["fingering"]["string"]): n for n in grid["notes"]}
    addresses, timing, active = {}, {}, {}
    for event in score["events"]:
        position = Fraction(event["beat_position"]["num"], event["beat_position"]["den"]) / step
        string = event["string"]
        if not event["tie"]:
            active[string] = attacks[(int(position), string)]
            addresses[event["address"]] = source[active[string]["source_id"]]["onset_us"]
        current = active[string]
        a, b = current["start_tick"], current["end_tick"]
        note = source[current["source_id"]]
        duration = note["offset_us"] - note["onset_us"]
        length = Fraction(event["duration_beats"]["num"], event["duration_beats"]["den"]) / step
        onset = note["onset_us"] + round((position - a) * duration / (b - a))
        offset = note["onset_us"] + round((position + length - a) * duration / (b - a))
        timing[event["address"]] = {
            "onset_us": onset,
            "offset_us": max(onset + 1, offset),
            "observation_id": note["observation_id"],
            "source_event_id": note.get("source_event_id"),
        }
    excluded = Counter(n["reason"] for n in phrase["excluded"] if n["observation_id"] not in source)
    excluded["omitted"] += sum(n["observation_id"] not in source for n in phrase["notes"])
    return {
        "score_json": score["score_json"],
        "gp_base64": gp["data"],
        "note_count": len(notes),
        "excluded_count": sum(
            n["observation_id"] not in source and n["reason"] not in ("model_rejected", "model_candidate")
            for n in phrase["excluded"]
        )
        + sum(n["observation_id"] not in source for n in phrase["notes"]),
        "bar_count": grid["bars"],
        "subdivision": grid["subdivision"],
        "meter": grid.get("meter", "4/4"),
        "pickup_eighths": grid.get("pickup_eighths", 0),
        "excluded_summary": {reason: count for reason, count in excluded.items() if count},
        **({"timing_metrics": grid["timing_metrics"]} if "timing_metrics" in grid else {}),
        **({"grid_candidates": grid["grid_candidates"]} if "grid_candidates" in grid else {}),
        "bpm": grid["bpm"],
        "tempo": score["tempo"],
        "tempo_source": tempo_source,
        "anchors": limited_anchors(anchors),
        "addresses": addresses,
        "event_timing": timing,
        "start_us": min(note["onset_us"] for note in notes),
        "end_us": max(note["offset_us"] for note in notes),
        "track_index": 0,
        "recognition": phrase.get("recognition", "monophonic"),
        **({"models": phrase["models"]} if "models" in phrase else {}),
        "review_points": points,
        "fragments": phrase.get("fragments", []),
    }


def extract_video_phrase(path, tuning, *, local_models=False, recognition="auto", capture=None, capo=0):
    if tuning not in TUNINGS:
        raise ValueError("Выберите строй инструмента")
    if media_type(path)[0] != "mov":
        raise ValueError("Отправьте запись в формате MP4")
    _, ffprobe = binaries()
    cancel = Event()
    metadata = json.loads(
        run_process(
            [
                ffprobe,
                "-v",
                "error",
                "-max_alloc",
                "268435456",
                *input_options(path),
                "-select_streams",
                "a:0",
                "-show_entries",
                "format=duration:stream=channels",
                "-of",
                "json",
                "fd:",
            ],
            cancel,
            timeout=20,
            source=path,
            output_limit=1024**2,
        )
    )
    try:
        seconds = float(metadata["format"]["duration"])
        channels = int(metadata["streams"][0]["channels"])
    except (IndexError, KeyError, ValueError) as exc:
        raise ValueError("Для анализа нужен MP4 со звуковой дорожкой и известной длительностью") from exc
    if not 0.1 <= seconds <= MAX_VIDEO_SECONDS or not 1 <= channels <= 8:
        raise ValueError("Для предпросмотра нужен MP4 от 0,1 до 120 секунд со звуком до 8 каналов")
    samples = decode_pcm(path, channels, cancel, duration_seconds=seconds, input_format="mov", timeout=60)
    if len(samples) < 4410:
        raise ValueError("В MP4 нет звуковой дорожки для анализа")
    track = {"index": 0, "tuning": TUNINGS[tuning], "capo": capo}
    phrase, _ = recognize_recording(
        samples,
        track,
        24,
        round(seconds * 1e6),
        cancel,
        local_models=local_models,
        recognition=recognition,
        capture=capture,
    )
    return phrase, track
