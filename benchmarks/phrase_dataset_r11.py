"""Frozen R4/R9 data preparation, ported without DSP dependencies."""

import hashlib
import io
import json
from math import gcd, isfinite
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

TUNING = (64, 59, 55, 50, 45, 40)
RATES = (0.0, 0.25, 0.5)
SEED = 61521


def playable(note):
    return 40 <= round(note["midi"]) <= 88


def make_draft(truth, seed, rate):
    if not 0 <= rate <= 1 or not all(playable(n) for n in truth):
        raise ValueError("unsupported draft inputs")
    rng = Random(seed)
    corrupt = set(rng.sample(range(len(truth)), int(len(truth) * rate)))
    events, ids, labels = [], {}, {}
    for i, note in enumerate(truth):
        target = round(note["midi"])
        pitch = target
        if i in corrupt:
            pitch += rng.choice([d for d in (-2, -1, 1, 2, 12, -12) if 40 <= pitch + d <= 88])
        string = next(s for s, m in enumerate(TUNING, 1) if 0 <= pitch - m <= 24)
        address, event_id = f"0/0/0/0/{i}/0", f"event-{i}"
        ids[address] = event_id
        labels[event_id] = {"before": pitch, "target": target}
        events.append({
            "address": address, "track": 0, "bar": 0, "voice": 0, "beat_index": i,
            "beat_position": {"num": i, "den": 1}, "duration_beats": {"num": 1, "den": 1},
            "base_midi": pitch, "string": string, "fret": pitch - TUNING[string - 1],
            "bend_points": [], "slide_out": 0, "vibrato": 0,
            "tie_origin": None, "tie_destination": None, "slide_target": None,
        })
    state = {
        "score": {"events": events, "tracks": [{"index": 0, "tuning": list(TUNING), "capo": 0}],
                  "tempo": [{"beat": 0, "bpm": 120}], "diagnostics": []},
        "event_ids": ids, "selected_track": 0, "fret_count": 24,
        "timing": {}, "locks": {}, "anchors": [],
    }
    return state, labels


def score_proposals(result, labels):
    wrong = sum(x["before"] != x["target"] for x in labels.values())
    counts = {
        "events": len(labels), "wrong_before": wrong, "clean_before": len(labels) - wrong,
        "actionable": 0, "correct": 0, "harm_clean": 0, "wrong_to_wrong": 0,
        "strong_actionable": 0, "strong_correct": 0, "blocked_pitch": 0,
    }
    seen = set()
    for p in result["proposals"]:
        if p["kind"] != "pitch":
            continue
        if not p["actionable"]:
            counts["blocked_pitch"] += 1
            continue
        event_id = p["event_id"]
        if event_id in seen or event_id not in labels:
            raise ValueError("invalid actionable event identity")
        seen.add(event_id)
        label = labels[event_id]
        if p["target_midi"] == label["before"]:
            raise ValueError("pitch correction cannot be a no-op")
        correct = p["target_midi"] == label["target"]
        clean = label["before"] == label["target"]
        counts["actionable"] += 1
        counts["correct"] += int(correct)
        counts["harm_clean"] += int(not correct and clean)
        counts["wrong_to_wrong"] += int(not correct and not clean)
        if p["pitch_status"] == "strong_audio":
            counts["strong_actionable"] += 1
            counts["strong_correct"] += int(correct)
    counts["wrong_after_accept_all"] = wrong - counts["correct"] + counts["harm_clean"]
    return counts


def excerpts(truth):
    """Select strict isolated runs; no reference pitch or timestamp enters inference."""
    valid = [
        playable(a) and not any(
            i != j and min(a["offset_us"], b["offset_us"]) > max(a["onset_us"], b["onset_us"])
            for j, b in enumerate(truth)
        )
        for i, a in enumerate(truth)
    ]
    runs, start = [], None
    for i, ok in enumerate([*valid, False]):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= 8:
                runs.append((start, min(i, start + 32)))
            start = None
    return sorted(sorted(runs, key=lambda r: (-(r[1] - r[0]), r[0]))[:2])


def read_notes(document):
    notes = []
    for ann in document["annotations"]:
        if ann["namespace"] != "note_midi":
            continue
        for datum in ann["data"]:
            pitch = datum["value"]
            if isinstance(pitch, bool) or not isinstance(pitch, (int, float)):
                raise TypeError("unexpected note_midi value")
            start, duration = datum["time"], datum["duration"]
            if not all(isfinite(x) for x in (pitch, start, duration)) or start < 0 or duration <= 0:
                raise ValueError("invalid annotated note")
            notes.append({"midi": pitch, "onset_us": round(start * 1e6),
                          "offset_us": round((start + duration) * 1e6)})
    if not notes:
        raise ValueError(f"no note_midi annotations: {[a['namespace'] for a in document['annotations']]}")
    return sorted(notes, key=lambda n: n["onset_us"])


def pcm(raw):
    rate, data = wavfile.read(io.BytesIO(raw))
    if data.dtype.kind == "i":
        samples = data.astype(np.float32) / (2 ** (8 * data.dtype.itemsize - 1))
    elif data.dtype.kind == "u" and data.dtype.itemsize == 1:
        samples = (data.astype(np.float32) - 128) / 128
    elif data.dtype.kind == "f":
        samples = data.astype(np.float32)
    else:
        raise ValueError("unsupported PCM format")
    divisor = gcd(rate, 44100)
    return resample_poly(samples, 44100 // divisor, rate // divisor, axis=0).astype(np.float32)


PLAYERS = tuple(f"{i:02d}" for i in range(6))
ARCHIVES = {
    "annotation.zip": "b39b78e63d3446f2e54ddb7a54df9b10",
    "audio_mono-mic.zip": "275966d6610ac34999b58426beb119c3",
}
MAX_MEMBER = 20_000_000


def choose_tracks(ids, *, offset=0):
    """Select by filename only; fail if the fixed roster is incomplete."""
    if type(offset) is not int or offset not in (0, 2):
        raise ValueError("unsupported roster offset")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate track ID")
    selected = []
    for player in PLAYERS:
        candidates = sorted(i for i in ids if i.startswith(player + "_") and i.endswith("_solo"))
        if len(candidates) < offset + 2:
            raise ValueError(f"missing solo tracks for {player}")
        selected.extend(candidates[offset:offset + 2])
    return selected


def members(archive, suffix):
    result = {}
    for info in archive.infolist():
        name = Path(info.filename).name
        if not info.is_dir() and name.endswith(suffix):
            identifier = name.removesuffix(suffix)
            if identifier in result:
                raise ValueError("duplicate archive member ID")
            result[identifier] = info
    return result


def checked_read(archive, member):
    if member.file_size > MAX_MEMBER:
        raise ValueError("member exceeds size bound")
    return archive.read(member)


def verified_archives(root):
    provenance = {}
    for name, expected in ARCHIVES.items():
        md5 = hashlib.md5(usedforsecurity=False)
        sha = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                md5.update(chunk)
                sha.update(chunk)
        if md5.hexdigest() != expected:
            raise ValueError(f"official archive checksum mismatch: {name}")
        provenance[name] = {"md5": expected, "sha256": sha.hexdigest()}
    return provenance


def load_clips(root, *, offset=0):
    clips, roster = [], []
    with ZipFile(root / "annotation.zip") as annotations, ZipFile(root / "audio_mono-mic.zip") as audio:
        annotation_members = members(annotations, ".jams")
        audio_members = members(audio, "_mic.wav")
        for identifier in choose_tracks(list(annotation_members), offset=offset):
            labels = checked_read(annotations, annotation_members[identifier])
            raw = checked_read(audio, audio_members[identifier])
            truth = read_notes(json.loads(labels))
            samples = pcm(raw)
            metadata = {
                "track": identifier, "player": identifier[:2],
                "audio_sha256": hashlib.sha256(raw).hexdigest(),
                "annotation_sha256": hashlib.sha256(labels).hexdigest(),
            }
            runs = excerpts(truth)
            roster.append({**metadata, "total_notes": len(truth), "selected_runs": len(runs)})
            for i, j in runs:
                notes = truth[i:j]
                first, last = notes[0]["onset_us"], notes[-1]["offset_us"]
                left = max(0, first - 150000, max((n["offset_us"] for n in truth[:i]), default=0))
                right = min(last + 150000, truth[j]["onset_us"] if j < len(truth) else last + 150000)
                cut = samples[round(left * 0.0441):round(right * 0.0441)]
                if not len(cut):
                    raise ValueError("empty selected excerpt")
                clips.append(({**metadata, "id": f"{identifier}-{i}-{j}", "range_us": [left, right]},
                              cut.copy(), notes))
    return clips, roster


