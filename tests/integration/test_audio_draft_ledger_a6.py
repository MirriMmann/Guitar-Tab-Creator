"""A6a: evidence completeness, semantic binding, and malformed input rejection."""

import base64
import hashlib
import io
import json
import wave
from copy import deepcopy

import pytest

from tab_refiner.audio import ALGORITHM
from tab_refiner.audio_draft import render_gp
from tab_refiner.research_draft_free import candidates
from tab_refiner.research_partial_grid import partial_grid
from tab_refiner.research_partial_ledger import decode_ledger, encode_ledger

TUNING = [64, 59, 55, 50, 45, 40]
MAX_LEDGER_BYTES = 8 * 1024 * 1024


def row(identity, midi, onset, offset, periodicity=.99):
    return {
        "id": identity, "midi": midi, "onset_us": onset, "offset_us": offset,
        "periodicity": periodicity, "spread_cents": 10., "frames": 15, "alternatives": [],
    }


def report_for(rows):
    return partial_grid(candidates(rows, TUNING, 24, 0), TUNING, 24, 0, 120, 0)


def rendered(report):
    return base64.b64decode(render_gp(report["grid"])["data"], validate=True)


def wav_bytes(sample=0):
    # Synthetic bytes test binding, not recognition accuracy.
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as source:
        source.setnchannels(1)
        source.setsampwidth(2)
        source.setframerate(44100)
        source.writeframes(sample.to_bytes(2, "little", signed=True) * 44100)
    return buffer.getvalue()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture(scope="module")
def evidence():
    rows = [row("a", 64, 10000, 90000, .8), row("b", 67, 20000, 100000),
            row("c", 35, 400000, 500000), row("d", 69, 500000, 700000)]
    report = report_for(rows)
    return rows, report, wav_bytes(), rendered(report)


def test_partial_preview_supports_current_and_archived_recognizers(evidence):
    _, report, wav, gp = evidence
    for version in ("audio-baseline-7.0", ALGORITHM):
        data = encode_ledger(report, wav, gp, recognizer=version)
        assert decode_ledger(data, wav, gp)["recognizer"] == version
    with pytest.raises(ValueError, match="invalid recognizer version"):
        encode_ledger(report, wav, gp, recognizer="unknown")


def test_roundtrip_preserves_every_observation_and_exact_bindings(evidence):
    rows, report, wav, gp = evidence
    original = deepcopy(report)
    data = encode_ledger(report, wav, gp)
    ledger = decode_ledger(data, wav, gp)
    assert ledger["schema"] == "partial-draft-ledger-a6.v1"
    assert ledger["recognizer"] == "short-window-yin-r1"
    assert ledger["write_authority"] is False
    assert ledger["audio_sha256"] == hashlib.sha256(wav).hexdigest()
    assert ledger["gp_sha256"] == hashlib.sha256(gp).hexdigest()
    assert ledger["report"] == original
    assert report == original
    assert [n["source_id"] for n in ledger["report"]["all_observations"]] == ["a", "b", "c", "d"]
    assert [n["source_id"] for n in ledger["report"]["grid"]["notes"]] == ["b", "d"]
    assert [(e["observation"]["source_id"], e["reason"], e["retained_source_id"])
            for e in ledger["report"]["excluded"]] == [
        ("a", "attack_collision", "b"), ("c", "unplayable_pitch", None),
    ]
    assert data == canonical(ledger)
    assert encode_ledger(report_for(rows[::-1]), wav, gp) == data


@pytest.mark.parametrize("fault", [
    "missing_excluded", "duplicate_observation", "missing_observation",
    "overlapping_partition", "missing_grid_note", "altered_evidence",
    "wrong_competitor", "dangling_competitor", "unplayable_competitor",
    "unsupported_reason", "nonfinite", "authority", "wrong_schema",
    "boolean_tick", "unexpected_path",
])
def test_encoder_refuses_inconsistent_report(evidence, fault):
    _, report, wav, gp = evidence
    broken = deepcopy(report)
    if fault == "missing_excluded":
        broken["excluded"].pop()
    elif fault == "duplicate_observation":
        broken["all_observations"].append(deepcopy(broken["all_observations"][0]))
    elif fault == "missing_observation":
        broken["all_observations"].pop()
    elif fault == "overlapping_partition":
        broken["excluded"].append({
            "observation": deepcopy(broken["all_observations"][1]),
            "reason": "attack_collision", "retained_source_id": "b",
        })
    elif fault == "missing_grid_note":
        broken["grid"]["notes"].pop()
    elif fault == "altered_evidence":
        # A5 shares observation objects; detach this copy to corrupt only the exclusion.
        observation = deepcopy(broken["excluded"][0]["observation"])
        observation["frames"] += 1
        broken["excluded"][0]["observation"] = observation
        assert broken["all_observations"][0]["frames"] == 15
    elif fault == "wrong_competitor":
        broken["excluded"][0]["retained_source_id"] = "d"
    elif fault == "dangling_competitor":
        broken["excluded"][0]["retained_source_id"] = "absent"
    elif fault == "unplayable_competitor":
        broken["excluded"][1]["retained_source_id"] = "b"
    elif fault == "unsupported_reason":
        broken["excluded"][0]["reason"] = "probably_noise"
    elif fault == "nonfinite":
        broken["all_observations"][0]["periodicity"] = float("nan")
    elif fault == "authority":
        broken["write_authority"] = True
    elif fault == "wrong_schema":
        broken["schema"] = "unknown"
    elif fault == "boolean_tick":
        broken["grid"]["notes"][0]["start_tick"] = False
    elif fault == "unexpected_path":
        broken["all_observations"][0]["path"] = "/private/source.wav"
    with pytest.raises(ValueError):
        encode_ledger(broken, wav, gp)


def test_refuses_failed_empty_grid(evidence):
    _, _, wav, gp = evidence
    refused = report_for([row("c", 35, 400000, 500000)])
    assert refused["grid"]["exportable"] is False
    with pytest.raises(ValueError):
        encode_ledger(refused, wav, gp)


def test_valid_but_different_gp_is_not_the_bound_draft(evidence):
    _, report, wav, gp = evidence
    other = rendered(report_for([row("x", 72, 500000, 700000)]))
    assert gp != other
    with pytest.raises(ValueError):
        encode_ledger(report, wav, other)
    ledger = json.loads(encode_ledger(report, wav, gp))
    ledger["gp_sha256"] = hashlib.sha256(other).hexdigest()
    with pytest.raises(ValueError):
        decode_ledger(canonical(ledger), wav, other)


def test_decoder_rejects_different_original_bytes(evidence):
    _, report, wav, gp = evidence
    data = encode_ledger(report, wav, gp)
    with pytest.raises(ValueError):
        decode_ledger(data, wav_bytes(1), gp)
    with pytest.raises(ValueError):
        decode_ledger(data, wav, gp + b"altered")


@pytest.mark.parametrize("fault", ["schema", "authority", "missing", "duplicate_key", "nonfinite", "evidence"])
def test_decoder_revalidates_serialized_data(evidence, fault):
    _, report, wav, gp = evidence
    data = encode_ledger(report, wav, gp)
    ledger = json.loads(data)
    if fault == "schema":
        ledger["schema"] = "unknown"
    elif fault == "authority":
        ledger["write_authority"] = True
    elif fault == "missing":
        ledger["report"]["excluded"].pop()
    elif fault == "duplicate_key":
        data = b'{"schema":"partial-draft-ledger-a6.v1",' + data[1:]
    elif fault == "nonfinite":
        ledger["report"]["all_observations"][0]["periodicity"] = float("inf")
    elif fault == "evidence":
        ledger["report"]["excluded"][0]["observation"]["frames"] += 1
        assert ledger["report"]["all_observations"][0]["frames"] == 15
    with pytest.raises(ValueError):
        decode_ledger(data if fault == "duplicate_key" else canonical(ledger), wav, gp)


def test_bounds_reject_oversized_payload_and_observation_count(evidence):
    _, report, wav, gp = evidence
    with pytest.raises(ValueError):
        decode_ledger(b" " * (MAX_LEDGER_BYTES + 1), wav, gp)
    broken = deepcopy(report)
    broken["all_observations"] = [
        {**broken["all_observations"][0], "source_id": f"o{i}"} for i in range(2401)
    ]
    with pytest.raises(ValueError):
        encode_ledger(broken, wav, gp)


def test_bounds_reject_oversized_audio_and_gp(evidence):
    _, report, wav, gp = evidence
    with pytest.raises(ValueError):
        encode_ledger(report, b"x" * (11 * 1024 * 1024 + 1), gp)
    with pytest.raises(ValueError):
        encode_ledger(report, wav, b"x" * (32 * 1024 * 1024 + 1))
