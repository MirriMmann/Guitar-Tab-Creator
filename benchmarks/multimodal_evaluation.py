"""Offline, source-bound multimodal evaluation. Never edits a user project."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import linear_sum_assignment

from tab_refiner.domain import StrictModel

SCHEMA = "multimodal-evaluation-6.14.v1"
PREDICTIONS = "multimodal-predictions-6.14.v1"
ONSET_US = 50_000
PITCH_SEMITONES = 0.5
MAX_JSON_BYTES = 16 * 1024 * 1024


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError("evaluation JSON exceeds 16 MiB")
    return json.loads(data)


class Source(StrictModel):
    relative_path: str = Field(min_length=1, max_length=512)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    duration_us: int = Field(gt=0)

    @model_validator(mode="after")
    def relative(self):
        path = PurePosixPath(self.relative_path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in self.relative_path
            or ":" in self.relative_path
        ):
            raise ValueError("source must be relative to the private media root")
        return self


class TruthNote(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    kind: Literal["attack", "sustain", "unknown"] = "attack"
    onset_us: int | None = Field(default=None, ge=0)
    onset_uncertainty_us: int | None = Field(default=None, ge=0)
    offset_us: int | None = Field(default=None, ge=0)
    midi: int | None = Field(default=None, ge=0, le=127)
    string: int | None = Field(default=None, ge=1, le=6)
    fret: int | None = Field(default=None, ge=0, le=36)


class HandSample(StrictModel):
    time_us: int = Field(ge=0)
    visibility: Literal["visible", "absent", "occluded", "unknown"] = "unknown"
    min_fret: int | None = Field(default=None, ge=0, le=36)
    max_fret: int | None = Field(default=None, ge=0, le=36)
    contact: Literal["unknown", "possible", "clear"] = "unknown"
    string: int | None = Field(default=None, ge=1, le=6)
    fret: int | None = Field(default=None, ge=0, le=36)

    @model_validator(mode="after")
    def region(self):
        if (self.min_fret is None) != (self.max_fret is None):
            raise ValueError("both hand range bounds are required")
        if self.min_fret is not None and self.min_fret > self.max_fret:
            raise ValueError("reversed hand range")
        if self.min_fret is not None and self.visibility != "visible":
            raise ValueError("a hidden hand has no verified range")
        if (self.string is None) != (self.fret is None):
            raise ValueError("both contact coordinates are required")
        if self.contact != "clear" and self.string is not None:
            raise ValueError("unverified contact cannot label a string")
        if self.contact == "clear" and (self.visibility != "visible" or self.string is None):
            raise ValueError("clear contact needs visible, labelled string and fret")
        return self


class Clip(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    session_id: str = Field(min_length=1, max_length=128)
    split: Literal["development", "held_out"]
    previously_used: bool
    instrument: Literal["guitar", "bass"]
    playing: Literal["pick", "fingers", "unknown"]
    condition: str = Field(min_length=1, max_length=128)
    source: Source
    start_us: int = Field(ge=0)
    end_us: int = Field(gt=0)
    tuning: list[int] = Field(min_length=4, max_length=6)
    capo: int = Field(default=0, ge=0, le=36)
    fret_count: int = Field(default=24, ge=1, le=36)
    annotation: Literal["partial", "complete"] = "partial"
    provenance: Literal["unlabelled", "user_partial", "developer_reviewed", "independent"] = "unlabelled"
    annotation_method: str = Field(min_length=1, max_length=2000)
    notes: list[TruthNote] = Field(default_factory=list, max_length=1000)
    hands: list[HandSample] = Field(default_factory=list, max_length=1000)

    @model_validator(mode="after")
    def coherent(self):
        if (
            not self.start_us < self.end_us <= self.source.duration_us
            or self.end_us - self.start_us > 120_000_000
            or self.capo > self.fret_count
        ):
            raise ValueError("invalid clip range or capo")
        if any(type(n) is not int or not 0 <= n <= 127 for n in self.tuning):
            raise ValueError("invalid tuning")
        if self.split == "held_out" and self.previously_used:
            raise ValueError("previously used recording cannot become held-out")
        if len({n.id for n in self.notes}) != len(self.notes):
            raise ValueError("duplicate reference note identity")
        for note in self.notes:
            if note.onset_us is not None and not self.start_us <= note.onset_us < self.end_us:
                raise ValueError("note onset leaves annotated fragment")
            if note.offset_us is not None and (
                note.onset_us is None or not note.onset_us < note.offset_us <= self.end_us
            ):
                raise ValueError("invalid note end")
            if (note.string is None) != (note.fret is None):
                raise ValueError("both fingering coordinates are required")
            if note.string is not None:
                if note.string > len(self.tuning) or note.fret + self.capo > self.fret_count:
                    raise ValueError("reference fingering leaves instrument")
                if note.midi != self.tuning[note.string - 1] + self.capo + note.fret:
                    raise ValueError("reference pitch and fingering disagree")
            if self.annotation == "complete" and (
                note.kind == "unknown"
                or (
                    note.kind == "attack"
                    and (
                        note.onset_us is None
                        or note.midi is None
                        or note.onset_uncertainty_us is None
                        or note.onset_uncertainty_us > ONSET_US
                    )
                )
            ):
                raise ValueError("complete attacks need pitch and onset verified to 50 ms")
        if self.annotation == "complete" and self.provenance not in ("developer_reviewed", "independent"):
            raise ValueError("complete fragment needs documented review")
        for hand in self.hands:
            if not self.start_us <= hand.time_us < self.end_us:
                raise ValueError("hand timestamp leaves fragment")
            if hand.max_fret is not None and hand.max_fret > self.fret_count:
                raise ValueError("hand range leaves instrument")
            if hand.string is not None and (hand.string > len(self.tuning) or hand.fret > self.fret_count):
                raise ValueError("contact leaves instrument")
        return self


class Dataset(StrictModel):
    schema_version: Literal[SCHEMA] = SCHEMA
    clips: list[Clip] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def split_integrity(self):
        if len({c.id for c in self.clips}) != len(self.clips):
            raise ValueError("duplicate clip identity")
        groups = {}
        ranges = defaultdict(list)
        sources = {}
        for clip in self.clips:
            for key in (("session", clip.session_id), ("source", clip.source.sha256)):
                if key in groups and groups[key] != clip.split:
                    raise ValueError("session/source leaked between development and held-out")
                groups[key] = clip.split
            identity = clip.source.sha256
            if identity in sources and sources[identity] != clip.source.duration_us:
                raise ValueError("inconsistent source duration")
            sources[identity] = clip.source.duration_us
            ranges[identity].append((clip.start_us, clip.end_us))
        for spans in ranges.values():
            spans.sort()
            if any(left[1] > right[0] for left, right in pairwise(spans)):
                raise ValueError("overlapping fragments inflate evaluation counts")
        return self


class Prediction(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    onset_us: int = Field(ge=0)
    offset_us: int | None = Field(default=None, ge=0)
    midi: float | None = Field(default=None, ge=0, le=127, allow_inf_nan=False)
    string: int | None = Field(default=None, ge=1, le=6)
    fret: int | None = Field(default=None, ge=0, le=36)
    candidates: list[float] = Field(default_factory=list, max_length=128)
    strong_fields: list[Literal["pitch", "fingering"]] = Field(default_factory=list, max_length=2)

    @model_validator(mode="after")
    def known(self):
        if any(not math.isfinite(n) or not 0 <= n <= 127 for n in self.candidates):
            raise ValueError("non-finite pitch candidate")
        if (self.string is None) != (self.fret is None):
            raise ValueError("incomplete predicted fingering")
        if self.offset_us is not None and self.offset_us <= self.onset_us:
            raise ValueError("invalid predicted duration")
        if "pitch" in self.strong_fields and self.midi is None:
            raise ValueError("unknown pitch cannot be strong")
        if "fingering" in self.strong_fields and self.string is None:
            raise ValueError("unknown fingering cannot be strong")
        return self


class Review(StrictModel):
    completed: bool
    decisions: int = Field(ge=0)
    elapsed_us: int = Field(gt=0)
    provenance: Literal["observed", "synthetic"]


class DurationIssue(StrictModel):
    event_id: str
    onset_us: int = Field(ge=0)
    measured_offset_us: int = Field(ge=0)

    @model_validator(mode="after")
    def invalid_span(self):
        if self.measured_offset_us > self.onset_us:
            raise ValueError("duration issue must describe a non-positive interval")
        return self


class PredictedClip(StrictModel):
    id: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    events: list[Prediction] = Field(default_factory=list, max_length=1000)
    review: Review | None = None
    duration_issues: list[DurationIssue] = Field(default_factory=list, max_length=1000)

    @model_validator(mode="after")
    def issues_match_events(self):
        by_id = {p.id: p for p in self.events}
        if len({issue.event_id for issue in self.duration_issues}) != len(self.duration_issues):
            raise ValueError("duplicate observation issue")
        for issue in self.duration_issues:
            event = by_id.get(issue.event_id)
            if event is None or event.onset_us != issue.onset_us or event.offset_us is not None:
                raise ValueError("duration issue does not match the retained observation")
        return self


class Predictions(StrictModel):
    schema_version: Literal[PREDICTIONS] = PREDICTIONS
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: Literal[
        "audio_only",
        "audio_draft",
        "audio_video_draft",
        "audio_video_contact_draft",
        "audio_video_only",
        "audio_observations",
    ]
    algorithm: str = Field(min_length=1, max_length=256)
    clips: list[PredictedClip] = Field(max_length=1000)


def verify_sources(dataset, root):
    root = Path(root).resolve(strict=True)
    for clip in dataset.clips:
        path = (root / clip.source.relative_path).resolve(strict=True)
        if not path.is_relative_to(root) or digest(path) != clip.source.sha256:
            raise ValueError("source changed or leaves private media root")


def match(pred, truth, eligible):
    """Maximum cardinality first, then closest onset; each event is used once."""
    if not pred or not truth:
        return []
    penalty = len(pred) + len(truth) + 1
    cost = np.full((len(pred), len(truth) + len(pred)), float(penalty))
    cost[:, : len(truth)] = penalty * 2
    for i, p in enumerate(pred):
        for j, t in enumerate(truth):
            distance = abs(p.onset_us - t.onset_us)
            if distance <= ONSET_US and eligible(p, t):
                cost[i, j] = distance / ONSET_US
    rows, columns = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, columns) if j < len(truth) and cost[i, j] <= 1]


def ratio(a, b):
    return a / b if b else None


def note_counts(tp, predicted, references):
    return {
        "matched": tp,
        "predicted": predicted,
        "references": references,
        "precision": ratio(tp, predicted),
        "recall": ratio(tp, references),
        "f1": ratio(2 * tp, predicted + references),
    }


def exact_fingering_counts(matched, predicted, labelled, total_attacks):
    counts = note_counts(matched, predicted, labelled)
    if labelled != total_attacks:
        # Missing position labels cannot establish false positives.
        counts.update(precision=None, f1=None)
    return counts


def agrees_with_labelled_fields(prediction, reference):
    return (
        prediction.midi is not None
        and abs(prediction.midi - reference.midi) <= PITCH_SEMITONES
        and (
            reference.string is None
            or (prediction.string, prediction.fret) == (reference.string, reference.fret)
        )
        and (
            reference.offset_us is None
            or (
                prediction.offset_us is not None
                and abs(prediction.offset_us - reference.offset_us)
                <= max(ONSET_US, 0.2 * (reference.offset_us - reference.onset_us))
            )
        )
    )


def wilson(correct, total):
    if not total:
        return None
    z = 1.959963984540054
    p = correct / total
    denominator = 1 + z * z / total
    middle = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, middle - radius), min(1.0, middle + radius)]


def evaluate_clip(clip, prediction):
    truth = [n for n in clip.notes if n.kind == "attack"]
    pred = prediction.events if prediction else []
    onset = match(pred, truth, lambda p, t: True)
    pitch = match(pred, truth, lambda p, t: p.midi is not None and abs(p.midi - t.midi) <= PITCH_SEMITONES)
    candidates = match(
        pred,
        truth,
        lambda p, t: any(
            abs(n - t.midi) <= PITCH_SEMITONES
            for n in p.candidates + ([p.midi] if p.midi is not None else [])
        ),
    )
    known_positions = [t for t in truth if t.string is not None]
    exact_positions = match(
        pred,
        known_positions,
        lambda p, t: (
            p.midi is not None
            and abs(p.midi - t.midi) <= PITCH_SEMITONES
            and (p.string, p.fret) == (t.string, t.fret)
        ),
    )
    all_labelled_fields = match(pred, truth, agrees_with_labelled_fields)
    reference_changes = len(truth) - len(all_labelled_fields)
    unmatched_predictions = len(pred) - len(onset)
    by_pred = dict(onset)
    paired = [(pred[i], truth[j]) for i, j in onset]
    fingers = [(p, t) for p, t in paired if p.string is not None and t.string is not None]
    durations = [(p, t) for p, t in paired if p.offset_us is not None and t.offset_us is not None]
    strong = {}
    for field in ("pitch", "fingering"):
        counts = Counter(correct=0, wrong=0, unverifiable=0)
        for i, p in enumerate(pred):
            if field not in p.strong_fields:
                continue
            t = truth[by_pred[i]] if i in by_pred else None
            if field == "fingering" and t is not None and t.string is None:
                counts["unverifiable"] += 1
                continue
            correct = t is not None and (
                abs(p.midi - t.midi) <= PITCH_SEMITONES
                if field == "pitch"
                else (p.string, p.fret) == (t.string, t.fret)
            )
            counts["correct" if correct else "wrong"] += 1
        total = counts["correct"] + counts["wrong"]
        strong[field] = {
            **counts,
            "precision": ratio(counts["correct"], total),
            "wilson95": wilson(counts["correct"], total),
        }
    correct_fingers = sum((p.string, p.fret) == (t.string, t.fret) for p, t in fingers)
    duration_correct = sum(
        abs(p.offset_us - t.offset_us) <= max(ONSET_US, 0.2 * (t.offset_us - t.onset_us))
        for p, t in durations
    )
    octave_errors = sum(
        p.midi is not None
        and abs(p.midi - t.midi) > PITCH_SEMITONES
        and abs(abs(p.midi - t.midi) - 12 * round(abs(p.midi - t.midi) / 12)) <= PITCH_SEMITONES
        for p, t in paired
    )
    return {
        "id": clip.id,
        "instrument": clip.instrument,
        "playing": clip.playing,
        "condition": clip.condition,
        "onset": note_counts(len(onset), len(pred), len(truth)),
        "pitch_onset": note_counts(len(pitch), sum(p.midi is not None for p in pred), len(truth)),
        "pitch_coverage": ratio(sum(p.midi is not None for p, _ in paired), len(truth)),
        "candidate_recall": ratio(len(candidates), len(truth)),
        "candidate_matches": len(candidates),
        "octave_errors": octave_errors,
        "fingering": {
            "correct": correct_fingers,
            "compared": len(fingers),
            "labelled": sum(t.string is not None for t in truth),
            "accuracy": ratio(correct_fingers, len(fingers)),
        },
        "reference_edits": {
            "fully_matching": len(all_labelled_fields),
            "reference_changes_at_least": reference_changes,
            "extra_attacks_at_least": unmatched_predictions,
            "note_actions_lower_bound": reference_changes + unmatched_predictions,
        },
        "fingering_exact": exact_fingering_counts(
            len(exact_positions), sum(p.string is not None for p in pred), len(known_positions), len(truth)
        ),
        "onset_abs_error_us_sum": sum(abs(p.onset_us - t.onset_us) for p, t in paired),
        "onset_mae_us": ratio(sum(abs(p.onset_us - t.onset_us) for p, t in paired), len(paired)),
        "duration": {
            "correct": duration_correct,
            "compared": len(durations),
            "labelled": sum(t.offset_us is not None for t in truth),
            "offset_abs_error_us_sum": sum(abs(p.offset_us - t.offset_us) for p, t in durations),
            "length_abs_error_us_sum": sum(
                abs((p.offset_us - p.onset_us) - (t.offset_us - t.onset_us)) for p, t in durations
            ),
        },
        "strong_notes": strong,
        "review": (
            {**prediction.review.model_dump(), "fragment_us": clip.end_us - clip.start_us}
            if prediction and prediction.review
            else None
        ),
    }


def summarize(rows):
    result = {"clips": len(rows)}
    for metric in ("onset", "pitch_onset"):
        counts = [sum(row[metric][key] for row in rows) for key in ("matched", "predicted", "references")]
        result[metric] = note_counts(*counts)
    references = result["onset"]["references"]
    result["candidate_recall"] = ratio(sum(row["candidate_matches"] for row in rows), references)
    result["octave_errors"] = sum(row["octave_errors"] for row in rows)
    result["pitch_coverage"] = ratio(
        sum((row["pitch_coverage"] or 0) * row["onset"]["references"] for row in rows), references
    )
    for metric, keys in (
        ("fingering", ("correct", "compared", "labelled")),
        (
            "duration",
            ("correct", "compared", "labelled", "offset_abs_error_us_sum", "length_abs_error_us_sum"),
        ),
    ):
        totals = {key: sum(row[metric][key] for row in rows) for key in keys}
        result[metric] = {**totals, "accuracy": ratio(totals["correct"], totals["compared"])}
        result[metric]["coverage"] = ratio(totals["compared"], totals["labelled"])
    result["onset_mae_us"] = ratio(
        sum(row["onset_abs_error_us_sum"] for row in rows), result["onset"]["matched"]
    )
    positions = [
        sum(row["fingering_exact"][key] for row in rows) for key in ("matched", "predicted", "references")
    ]
    result["fingering_exact"] = exact_fingering_counts(*positions, references)
    result["reference_edits"] = {
        key: sum(row["reference_edits"][key] for row in rows)
        for key in (
            "fully_matching",
            "reference_changes_at_least",
            "extra_attacks_at_least",
            "note_actions_lower_bound",
        )
    }
    duration = result["duration"]
    duration["offset_mae_us"] = ratio(duration["offset_abs_error_us_sum"], duration["compared"])
    duration["length_mae_us"] = ratio(duration["length_abs_error_us_sum"], duration["compared"])
    result["strong_notes"] = {}
    for field in ("pitch", "fingering"):
        counts = {
            key: sum(row["strong_notes"][field][key] for row in rows)
            for key in ("correct", "wrong", "unverifiable")
        }
        total = counts["correct"] + counts["wrong"]
        result["strong_notes"][field] = {
            **counts,
            "precision": ratio(counts["correct"], total),
            "wilson95": wilson(counts["correct"], total),
        }
    reviews = [
        row["review"]
        for row in rows
        if row["review"] and row["review"]["completed"] and row["review"]["provenance"] == "observed"
    ]
    result["manual_review"] = {
        "measured_clips": len(reviews),
        "decisions": sum(r["decisions"] for r in reviews) if reviews else None,
        "elapsed_us": sum(r["elapsed_us"] for r in reviews) if reviews else None,
    }
    minutes = sum(r["fragment_us"] for r in reviews) / 60_000_000
    result["manual_review"]["decisions_per_recorded_minute"] = ratio(
        sum(r["decisions"] for r in reviews), minutes
    )
    result["manual_review"]["review_seconds_per_recorded_minute"] = ratio(
        sum(r["elapsed_us"] for r in reviews) / 1_000_000, minutes
    )
    return result


def corpus_summary(dataset):
    """Count unique source material separately from labelled, non-overlapping seeds."""
    sources = {c.source.sha256: c.source.duration_us for c in dataset.clips}
    eligible = [c for c in dataset.clips if c.annotation == "complete"]
    notes = [n for c in eligible for n in c.notes if n.kind == "attack"]
    hands = [h for c in eligible for h in c.hands]
    duration = sum(c.end_us - c.start_us for c in eligible)
    return {
        "source_recordings": len(sources),
        "sessions": len({c.session_id for c in dataset.clips}),
        "source_duration_us": sum(sources.values()),
        "labelled_fragments": len(eligible),
        "labelled_duration_us": duration,
        "attack_labels": len(notes),
        "fingering_labels": sum(n.string is not None for n in notes),
        "hand_samples": len(hands),
        "hand_ranges": sum(h.min_fret is not None for h in hands),
        "clear_contacts": sum(h.contact == "clear" for h in hands),
        "held_out_fragments": sum(c.split == "held_out" for c in eligible),
        "independent_fragments": sum(c.provenance == "independent" for c in eligible),
        "full_recording_fragments": sum(
            c.start_us == 0 and c.end_us == c.source.duration_us for c in eligible
        ),
        "meets_initial_corpus_size": len(eligible) >= 30 and duration >= 600_000_000,
    }


def evaluate(dataset, predictions, dataset_sha256):
    if predictions.dataset_sha256 != dataset_sha256:
        raise ValueError("prediction file belongs to another annotation revision")
    clips = {clip.id: clip for clip in dataset.clips}
    received = {}
    for prediction in predictions.clips:
        clip = clips.get(prediction.id)
        if clip is None or prediction.id in received or prediction.source_sha256 != clip.source.sha256:
            raise ValueError("unknown, duplicate or changed prediction source")
        if len({p.id for p in prediction.events}) != len(prediction.events):
            raise ValueError("duplicate predicted event identity")
        for p in prediction.events:
            if not clip.start_us <= p.onset_us < clip.end_us or (
                p.offset_us is not None and p.offset_us > clip.end_us
            ):
                raise ValueError("prediction leaves annotated fragment")
            if p.string is not None and (p.string > len(clip.tuning) or p.fret + clip.capo > clip.fret_count):
                raise ValueError("prediction leaves instrument")
            if p.string is not None and (
                p.midi is None
                or abs(p.midi - (clip.tuning[p.string - 1] + clip.capo + p.fret)) > PITCH_SEMITONES
            ):
                raise ValueError("predicted pitch and fingering disagree")
        received[prediction.id] = prediction
    eligible = [clip for clip in dataset.clips if clip.annotation == "complete"]
    rows = [evaluate_clip(clip, received.get(clip.id)) for clip in eligible]
    groups = defaultdict(list)
    for row in rows:
        groups[(row["instrument"], row["playing"], row["condition"])].append(row)
    return {
        "schema_version": "multimodal-report-6.14.v1",
        "dataset_sha256": dataset_sha256,
        "mode": predictions.mode,
        "algorithm": predictions.algorithm,
        "clips_total": len(dataset.clips),
        "corpus": corpus_summary(dataset),
        "clips_evaluable": len(eligible),
        "clips_partial": len(dataset.clips) - len(eligible),
        "clips_missing_predictions": sum(c.id not in received for c in eligible),
        "independent_acceptance": "not_assessed",
        "input_diagnostics": {
            "invalid_durations": sum(len(p.duration_issues) for p in received.values()),
            "affected_clips": sum(bool(p.duration_issues) for p in received.values()),
        },
        "annotation_provenance": dict(Counter(c.provenance for c in dataset.clips)),
        "protocol_sha256": digest(Path(__file__).with_name("protocol-stage6.14.json")),
        "by_provenance": {
            provenance: summarize([r for r in rows if clips[r["id"]].provenance == provenance])
            for provenance in ("developer_reviewed", "independent")
        },
        "summary": summarize(rows),
        "by_condition": [
            {"instrument": key[0], "playing": key[1], "condition": key[2], **summarize(group)}
            for key, group in sorted(groups.items())
        ],
        "by_split": {
            split: summarize([row for row in rows if clips[row["id"]].split == split])
            for split in ("development", "held_out")
        },
        "clips": rows,
        "limitations": [
            "Strong-note accuracy is not precision of proposed corrections.",
            "Unknown contact is not a fingering reference; hand metrics are not yet evaluated.",
            "Partial annotations never produce onset/F1 or time-saving claims.",
        ],
    }


def write_new(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def audio_baseline(dataset, media_root, dataset_sha256):
    """Read originals only; no GP, labels, cache, project DB or strong-status inference."""
    from threading import Event

    import av

    from tab_refiner.audio import ALGORITHM, AudioConfig, extract_features
    from tab_refiner.media import binaries, run_process

    verify_sources(dataset, media_root)
    ffmpeg, _ = binaries()
    clips = []
    for clip in dataset.clips:
        source = (Path(media_root) / clip.source.relative_path).resolve(strict=True)
        with av.open(str(source)) as container:
            streams = container.streams.audio
            if not streams:
                raise ValueError("source has no audio stream")
            channels = len(streams[0].codec_context.layout.channels)
        if not 1 <= channels <= 8:
            raise ValueError("unsupported audio channel count")
        data = run_process(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(source),
                "-ss",
                str(clip.start_us / 1e6),
                "-t",
                str((clip.end_us - clip.start_us) / 1e6),
                "-map",
                "0:a:0",
                "-vn",
                "-ar",
                "44100",
                "-acodec",
                "pcm_f32le",
                "-f",
                "f32le",
                "pipe:1",
            ],
            Event(),
        )
        samples = np.frombuffer(data, dtype="<f4").reshape(-1, channels)
        features = extract_features(samples, AudioConfig(profile="mono-clean"), start_us=clip.start_us)
        events, issues = [], []
        for item in features["observations"]:
            end = min(item["offset_us"], clip.end_us)
            if end <= item["onset_us"]:
                issues.append(
                    DurationIssue(event_id=item["id"], onset_us=item["onset_us"], measured_offset_us=end)
                )
                end = None
            events.append(
                Prediction(
                    id=item["id"],
                    onset_us=item["onset_us"],
                    offset_us=end,
                    midi=float(item["midi"]),
                    candidates=[float(n) for n in item["alternatives"]],
                )
            )
        clips.append(
            PredictedClip(id=clip.id, source_sha256=clip.source.sha256, events=events, duration_issues=issues)
        )
    # Detect replaced originals even if they changed during decoding.
    verify_sources(dataset, media_root)
    return Predictions(dataset_sha256=dataset_sha256, mode="audio_only", algorithm=ALGORITHM, clips=clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--media-root", type=Path, required=True)
    init.add_argument("--output", type=Path, required=True)
    for name in ("validate", "score", "baseline"):
        command = sub.add_parser(name)
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--media-root", type=Path, required=True)
        if name == "score":
            command.add_argument("--predictions", type=Path, required=True)
        if name != "validate":
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "init":
        import av

        root = args.media_root.resolve(strict=True)
        clips = []
        for path in sorted((root / "video-test").glob("*.mp4")):
            if not path.resolve(strict=True).is_relative_to(root):
                raise ValueError("source leaves private media root")
            with av.open(str(path)) as container:
                duration = container.duration
            if duration is None or duration <= 0:
                raise ValueError("unknown source duration; annotate explicitly")
            bass = path.stem.startswith("bass-")
            clips.append(
                Clip(
                    id=path.stem,
                    session_id="legacy-user-development",
                    split="development",
                    previously_used=True,
                    instrument="bass" if bass else "guitar",
                    playing="fingers" if "finger" in path.stem else "unknown",
                    condition="solo-user-recording",
                    source=Source(
                        relative_path=path.relative_to(root).as_posix(),
                        sha256=digest(path),
                        duration_us=duration,
                    ),
                    start_us=0,
                    end_us=duration,
                    tuning=[43, 38, 33, 28] if bass else [63, 58, 54, 49, 44, 39],
                    annotation_method="Unlabelled template. Confirm instrument, tuning and playing before review.",
                )
            )
        write_new(args.output, Dataset(clips=clips).model_dump())
        print(json.dumps({"created_clips": len(clips), "complete": 0}))
        return
    dataset = Dataset.model_validate(read_json(args.dataset))
    verify_sources(dataset, args.media_root)
    if args.command == "validate":
        print(
            json.dumps(
                {
                    "clips": len(dataset.clips),
                    "complete": sum(c.annotation == "complete" for c in dataset.clips),
                }
            )
        )
        return
    if args.command == "baseline":
        predictions = audio_baseline(dataset, args.media_root, digest(args.dataset))
        write_new(args.output, predictions.model_dump())
        print(json.dumps({"predicted_clips": len(predictions.clips), "mode": predictions.mode}))
        return
    predictions = Predictions.model_validate(read_json(args.predictions))
    report = evaluate(dataset, predictions, digest(args.dataset))
    write_new(args.output, report)
    print(
        json.dumps(
            {
                "clips_total": report["clips_total"],
                "clips_evaluable": report["clips_evaluable"],
                "independent_acceptance": report["independent_acceptance"],
            }
        )
    )


if __name__ == "__main__":
    main()
