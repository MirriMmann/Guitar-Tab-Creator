"""Build a provisional score and a recording clock from the selected attacks."""

import json
from fractions import Fraction
from threading import Event

import numpy as np

from .audio import extract_features, midi_frequency
from .audio_draft import TUNINGS, make_adaptive_grid, render_gp
from .domain import validate_anchors
from .fusion import AnalysisConfig, recording_phrase
from .media import binaries, run_process
from .phrase_review import review_points, reviewed_notes
from .recording_tempo import estimate_grid

MAX_VIDEO_BYTES = 128 * 1024 * 1024
MAX_VIDEO_SECONDS = 120


def phrase_preview(phrase, track, fret_count, bpm=None, *, choices=()):
    points = review_points(phrase)
    notes = reviewed_notes(phrase["notes"], points, choices)
    if phrase["status"] != "provisional" or not notes:
        raise ValueError("Для предпросмотра нужны распознанные одиночные ноты")
    origin = min(n["onset_us"] for n in notes)
    tempo_source = "manual"
    if bpm is None:
        try:
            bpm, _ = estimate_grid([n["onset_us"] for n in notes])
            tempo_source = "estimated"
        except ValueError:
            bpm, tempo_source = 120, "fallback"
    items = [
        {
            "source_id": n["observation_id"],
            "midi": n["midi"],
            "onset_us": n["onset_us"],
            "offset_us": n["offset_us"],
            "fingerings": [{"string": n["string"], "fret": n["fret"]}],
        }
        for n in notes
    ]
    # The grid works in phrase-relative time, even for a late excerpt.
    relative = [
        {**n, "onset_us": n["onset_us"] - origin, "offset_us": n["offset_us"] - origin} for n in items
    ]
    grid = make_adaptive_grid(relative, track["tuning"], fret_count, track["capo"], bpm, 0)
    if not grid["exportable"]:
        raise ValueError(
            "Ритмическая сетка не вмещает все атаки. Попробуйте более короткий участок или другой BPM."
        )
    return render_phrase(phrase, notes, grid, origin, tempo_source, points)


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

    anchors = [anchor(n["start_tick"], n["onset_us"] + origin) for n in grid["notes"]]
    last = grid["notes"][-1]
    anchors.append(anchor(last["end_tick"], last["offset_us"] + origin))
    score = gp["score"]
    source = {note["observation_id"]: note for note in notes}
    attacks = iter(grid["notes"])
    addresses, timing = {}, {}
    current = None
    for event in score["events"]:
        if not event["tie"]:
            current = next(attacks)
            addresses[event["address"]] = source[current["source_id"]]["onset_us"]
        a, b = current["start_tick"], current["end_tick"]
        note = source[current["source_id"]]
        duration = note["offset_us"] - note["onset_us"]
        position = Fraction(event["beat_position"]["num"], event["beat_position"]["den"]) / step
        length = Fraction(event["duration_beats"]["num"], event["duration_beats"]["den"]) / step
        onset = note["onset_us"] + round((position - a) * duration / (b - a))
        offset = note["onset_us"] + round((position + length - a) * duration / (b - a))
        timing[event["address"]] = {
            "onset_us": onset,
            "offset_us": max(onset + 1, offset),
            "observation_id": note["observation_id"],
            "source_event_id": note.get("source_event_id"),
        }
    return {
        "score_json": score["score_json"],
        "gp_base64": gp["data"],
        "note_count": len(notes),
        "excluded_count": len(phrase["excluded"]),
        "bar_count": grid["bars"],
        "subdivision": grid["subdivision"],
        "bpm": grid["bpm"],
        "tempo": score["tempo"],
        "tempo_source": tempo_source,
        "anchors": limited_anchors(anchors),
        "addresses": addresses,
        "event_timing": timing,
        "start_us": min(note["onset_us"] for note in notes),
        "end_us": max(note["offset_us"] for note in notes),
        "track_index": 0,
        "review_points": points,
    }


def extract_video_phrase(path, tuning):
    if tuning not in TUNINGS:
        raise ValueError("Выберите строй гитары")
    ffmpeg, ffprobe = binaries()
    cancel = Event()
    metadata = json.loads(
        run_process(
            [
                ffprobe,
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-f",
                "mov",
                "-select_streams",
                "a:0",
                "-show_entries",
                "format=duration:stream=channels",
                "-of",
                "json",
                str(path),
            ],
            cancel,
            timeout=20,
        )
    )
    try:
        seconds = float(metadata["format"]["duration"])
        channels = int(metadata["streams"][0]["channels"])
    except (IndexError, KeyError, ValueError) as exc:
        raise ValueError("Для анализа нужен MP4 со звуковой дорожкой и известной длительностью") from exc
    if not 0.1 <= seconds <= MAX_VIDEO_SECONDS or not 1 <= channels <= 8:
        raise ValueError("Для предпросмотра нужен MP4 от 0,1 до 120 секунд со звуком до 8 каналов")
    raw = run_process(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "mov",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ar",
            "44100",
            "-t",
            str(MAX_VIDEO_SECONDS),
            "-f",
            "f32le",
            "pipe:1",
        ],
        cancel,
        timeout=60,
    )
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, channels)
    if len(samples) < 4410:
        raise ValueError("В MP4 нет звуковой дорожки для анализа")
    track = {"index": 0, "tuning": TUNINGS[tuning], "capo": 0}
    fmin = max(25.0, min(65.0, float(midi_frequency(min(track["tuning"]))) * 0.8))
    config = AnalysisConfig(fmin=fmin)
    features = extract_features(samples, config, cancel=cancel)
    state = {"score": {"tracks": [track], "events": []}, "selected_track": 0, "fret_count": 24, "anchors": []}
    phrase = recording_phrase(
        state,
        features,
        {"matches": [], "alignment": {"mode": "order"}},
        config,
        cancel,
        0,
        round(seconds * 1e6),
    )
    return phrase, track
