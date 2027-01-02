"""Research-only A6a evidence ledger; no project writes or decision authority."""

import hashlib
import io
import json
import math
import wave
from fractions import Fraction

from .audio import ALGORITHM
from .audio_draft import MAX_AUDIO_BYTES
from .gp import import_gp
from .research_audio import ALGORITHM as LEGACY_ALGORITHM
from .research_draft_free import candidates
from .research_partial_grid import partial_grid

MAX_LEDGER_BYTES = 8 * 1024 * 1024
MAX_GP_BYTES = 32 * 1024 * 1024
MAX_OBSERVATIONS = 2400
SCHEMA = "partial-draft-ledger-a6.v1"
RECOGNIZERS = {LEGACY_ALGORITHM, "audio-baseline-7.0", ALGORITHM}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _bounded_json(value, depth=0, budget=None):
    """Bound ordinary JSON trees before canonical serialization; no custom objects."""
    if budget is None:
        budget = [500_000, MAX_LEDGER_BYTES]
    budget[0] -= 1
    _require(depth <= 12 and budget[0] >= 0, "ledger structure exceeds limits")
    if type(value) is dict:
        _require(len(value) <= 32, "ledger object exceeds limits")
        for key, child in value.items():
            _require(type(key) is str and len(key) <= 64, "invalid ledger key")
            _bounded_json(key, depth + 1, budget)
            _bounded_json(child, depth + 1, budget)
    elif type(value) is list:
        _require(len(value) <= MAX_OBSERVATIONS, "ledger array exceeds limits")
        for child in value:
            _bounded_json(child, depth + 1, budget)
    elif type(value) is str:
        _require(len(value) <= 256, "ledger string exceeds limits")
        budget[1] -= len(value.encode("utf-8"))
        _require(budget[1] >= 0, "ledger strings exceed limits")
    elif type(value) is int:
        _require(abs(value) <= 10**12, "ledger integer exceeds limits")
    elif type(value) is float:
        _require(math.isfinite(value), "nonfinite ledger number")
    else:
        _require(value is None or type(value) is bool, "invalid ledger value")


def _canonical(value):
    _bounded_json(value)
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    _require(len(data) <= MAX_LEDGER_BYTES, "ledger exceeds byte limit")
    return data


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate ledger key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"nonfinite ledger constant: {value}")


def _source_digests(wav, gp):
    _require(type(wav) is bytes and 0 < len(wav) <= MAX_AUDIO_BYTES, "invalid WAV bytes")
    _require(type(gp) is bytes and 0 < len(gp) <= MAX_GP_BYTES, "invalid GP bytes")
    try:
        with wave.open(io.BytesIO(wav), "rb") as source:
            count = source.getnframes()
            _require(
                source.getnchannels() == 1
                and source.getsampwidth() == 2
                and source.getframerate() == 44100
                and source.getcomptype() == "NONE"
                and 4410 <= count <= 44100 * 120,
                "invalid WAV format",
            )
            _require(len(source.readframes(count)) == count * 2, "truncated WAV")
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid WAV") from exc
    return hashlib.sha256(wav).hexdigest(), hashlib.sha256(gp).hexdigest()


def _validate_report(report):
    """Reconstruct the exact A5 derivation, not the acoustic recognition."""
    actual = _canonical(report)
    try:
        _require(
            type(report) is dict
            and report["schema"] == "partial-draft-a5.v1"
            and report["write_authority"] is False,
            "invalid A5 envelope",
        )
        items = report["all_observations"]
        grid = report["grid"]
        _require(
            type(items) is list
            and 0 < len(items) <= MAX_OBSERVATIONS
            and type(grid) is dict
            and grid["exportable"] is True,
            "unexportable A5 report",
        )
        rows = []
        for item in items:
            identifier = item["source_id"]
            _require(
                type(identifier) is str
                and 0 < len(identifier) <= 128
                and all(c.isascii() and (c.isalnum() or c in "._:-") for c in identifier),
                "invalid observation identity",
            )
            rows.append(
                {
                    "id": identifier,
                    "midi": item["measured_midi"],
                    "onset_us": item["onset_us"],
                    "offset_us": item["offset_us"],
                    "periodicity": item["periodicity"],
                    "spread_cents": item["spread_cents"],
                    "frames": item["frames"],
                    "alternatives": item["measured_alternatives"],
                }
            )
        tuning, fret_count, capo = grid["tuning"], grid["fret_count"], grid["capo"]
        rebuilt = partial_grid(
            candidates(rows, tuning, fret_count, capo),
            tuning,
            fret_count,
            capo,
            grid["bpm"],
            grid["origin_us"],
        )
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed A5 report") from exc
    _require(
        rebuilt["grid"]["exportable"] and _canonical(rebuilt) == actual,
        "A5 derivation or evidence partition differs",
    )
    # Explicit partition check is independent of equality to the reconstructed report.
    all_ids = [item["source_id"] for item in items]
    retained = [note["source_id"] for note in grid["notes"]]
    excluded = [entry["observation"]["source_id"] for entry in report["excluded"]]
    _require(
        len(all_ids) == len(set(all_ids))
        and len(retained) == len(set(retained))
        and len(excluded) == len(set(excluded))
        and not set(retained) & set(excluded)
        and set(retained) | set(excluded) == set(all_ids),
        "incomplete evidence partition",
    )
    _require(0 < len(retained) <= 1920, "invalid GP note count")
    return grid


def _validate_gp(grid, gp):
    """Check the supplied GP itself, with the same tick semantics as render_gp."""
    score = import_gp(gp)
    tracks = score["tracks"]
    _require(
        len(tracks) == 1 and tracks[0]["tuning"] == grid["tuning"] and tracks[0]["capo"] == grid["capo"],
        "GP instrument differs",
    )
    _require(
        score["tempo"]
        and score["tempo"][0]["beat"] == 0
        and all(t["bpm"] == grid["bpm"] for t in score["tempo"]),
        "GP tempo differs",
    )
    expected = [
        (tick, n["midi"], n["fingering"]["string"], n["fingering"]["fret"], tick != n["start_tick"], 1)
        for n in grid["notes"]
        for tick in range(n["start_tick"], n["end_tick"])
    ]
    scale = Fraction(grid["subdivision"], 4)
    actual = [
        (
            scale * Fraction(n["beat_position"]["num"], n["beat_position"]["den"]),
            n["base_midi"],
            n["string"],
            n["fret"],
            n["tie"],
            scale * Fraction(n["duration_beats"]["num"], n["duration_beats"]["den"]),
        )
        for n in score["events"]
    ]
    _require(
        actual == expected and not score["diagnostics"] and score["bar_count"] == grid["bars"],
        "GP musical content differs from provisional grid",
    )


def encode_ledger(report, wav, gp, *, recognizer=LEGACY_ALGORITHM):
    """Bind a validated server-owned A5 report to exact original WAV and GP bytes."""
    _require(type(recognizer) is str and recognizer in RECOGNIZERS, "invalid recognizer version")
    audio_hash, gp_hash = _source_digests(wav, gp)
    grid = _validate_report(report)
    _validate_gp(grid, gp)
    return _canonical(
        {
            "schema": SCHEMA,
            "recognizer": recognizer,
            "audio_sha256": audio_hash,
            "gp_sha256": gp_hash,
            "report": report,
            "write_authority": False,
        }
    )


def decode_ledger(data, wav, gp):
    """Return validated evidence, not authorization or proof of acoustic provenance."""
    _require(type(data) is bytes and 0 < len(data) <= MAX_LEDGER_BYTES, "invalid ledger bytes")
    try:
        ledger = json.loads(
            data.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
        )
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("malformed ledger JSON") from exc
    _require(
        type(ledger) is dict
        and set(ledger)
        == {
            "schema",
            "recognizer",
            "audio_sha256",
            "gp_sha256",
            "report",
            "write_authority",
        }
        and ledger["schema"] == SCHEMA
        and type(ledger["recognizer"]) is str
        and ledger["recognizer"] in RECOGNIZERS
        and ledger["write_authority"] is False,
        "invalid ledger envelope",
    )
    audio_hash, gp_hash = _source_digests(wav, gp)
    _require(
        ledger["audio_sha256"] == audio_hash and ledger["gp_sha256"] == gp_hash,
        "ledger source digest differs",
    )
    _require(_canonical(ledger) == data, "ledger is not canonical JSON")
    grid = _validate_report(ledger["report"])
    _validate_gp(grid, gp)
    return ledger
