"""Evaluation denominators, ambiguous labels and dataset leakage must fail safely."""

import copy

import pytest
from pydantic import ValidationError

from benchmarks.multimodal_evaluation import (
    Clip,
    Dataset,
    HandSample,
    Prediction,
    Predictions,
    TruthNote,
    digest,
    evaluate,
    match,
    read_json,
    verify_sources,
    wilson,
    write_new,
)
from benchmarks.multimodal_search_comparison import fingering_review_diagnostics

SHA = "a" * 64
DATASET_SHA = "b" * 64


def clip(**changes):
    value = {
        "id": "one",
        "session_id": "session-a",
        "split": "development",
        "previously_used": True,
        "instrument": "guitar",
        "playing": "pick",
        "condition": "clean",
        "start_us": 0,
        "end_us": 2_000_000,
        "source": {"relative_path": "one.mp4", "sha256": SHA, "duration_us": 2_000_000},
        "tuning": [63, 58, 54, 49, 44, 39],
        "annotation": "complete",
        "provenance": "developer_reviewed",
        "annotation_method": "Known synthetic contract; not evidence of real accuracy.",
        "notes": [
            {
                "id": "a",
                "onset_us": 100_000,
                "onset_uncertainty_us": 10_000,
                "offset_us": 600_000,
                "midi": 63,
                "string": 1,
                "fret": 0,
            }
        ],
    }
    value.update(changes)
    return value


def predictions(events=None, **changes):
    value = {
        "dataset_sha256": DATASET_SHA,
        "mode": "audio_only",
        "algorithm": "test",
        "clips": [{"id": "one", "source_sha256": SHA, "events": events or []}],
    }
    value.update(changes)
    return Predictions.model_validate(value)


def score(events=None, reference=None, **changes):
    return evaluate(
        Dataset.model_validate({"clips": [reference or clip()]}), predictions(events, **changes), DATASET_SHA
    )


def test_matching_maximizes_cardinality_before_closeness():
    pred = [Prediction(id="p", onset_us=40_000), Prediction(id="q", onset_us=80_000)]
    truth = [TruthNote(id="a", onset_us=0), TruthNote(id="b", onset_us=50_000)]
    assert set(match(pred, truth, lambda p, t: True)) == {(0, 0), (1, 1)}


def test_duplicate_predictions_do_not_reuse_one_attack_and_open_fret_is_known():
    events = [
        {
            "id": str(i),
            "onset_us": 100_000,
            "midi": 63.0,
            "string": 1,
            "fret": 0,
            "strong_fields": ["pitch", "fingering"],
        }
        for i in range(2)
    ]
    summary = score(events)["summary"]
    assert summary["onset"]["matched"] == 1
    assert summary["pitch_onset"]["precision"] == 0.5
    assert summary["fingering"]["accuracy"] == 1
    assert summary["strong_notes"]["pitch"]["wrong"] == 1
    assert summary["strong_notes"]["fingering"]["wrong"] == 1
    assert summary["candidate_recall"] == 1


@pytest.mark.parametrize("options", [None, [], [{"midi": 63, "string": 1, "fret": 0}]])
def test_fingering_review_distinguishes_retained_and_offered_positions(options):
    reference = Clip.model_validate(clip())
    correct = {"midi": 63, "string": 1, "fret": 0}
    stream = predictions([{"id": "p", "midi": 63, "string": 2, "fret": 5, "onset_us": 100_000}]).clips[0]
    phrase = {"notes": [{"observation_id": "p", "alternatives": [correct], "visual": {"weight": 0.6}}]}
    points = [] if options is None else [{"observation_id": "p", "alternatives": options}]
    assert fingering_review_diagnostics(reference, stream, phrase, points) == {
        "errors": 1,
        "outside_review": int(options is None),
        "retained_alternative": 1,
        "retained_in_review": int(options is not None),
        "offered_alternative": int(bool(options)),
        "with_visual_weight": 1,
    }


def test_hold_is_not_a_second_attack():
    reference = clip()
    reference["notes"].append({"id": "held", "kind": "sustain", "midi": 63})
    assert score(reference=reference)["summary"]["onset"]["references"] == 1


def test_partial_user_pitch_labels_cannot_claim_f1():
    reference = clip(annotation="partial", provenance="user_partial", notes=[{"id": "a", "midi": 63}])
    report = score(reference=reference)
    assert report["clips_evaluable"] == 0
    assert report["summary"]["pitch_onset"]["f1"] is None
    assert report["summary"]["strong_notes"]["pitch"]["precision"] is None
    assert report["summary"]["manual_review"]["elapsed_us"] is None
    assert report["independent_acceptance"] == "not_assessed"


def test_missing_prediction_is_a_failure_not_a_skipped_recording():
    report = score(clips=[])
    assert report["clips_missing_predictions"] == 1
    assert report["summary"]["pitch_onset"]["recall"] == 0
    assert report["summary"]["pitch_onset"]["f1"] == 0


def test_silence_with_false_attack_is_not_success():
    summary = score([{"id": "noise", "onset_us": 500_000, "midi": 63.0}], reference=clip(notes=[]))["summary"]
    assert summary["onset"]["precision"] == 0
    assert summary["onset"]["recall"] is None
    assert summary["pitch_onset"]["f1"] == 0


def test_pitch_candidates_and_double_octave_error_are_separate():
    summary = score(
        [
            {
                "id": "p",
                "onset_us": 100_000,
                "midi": 87.0,
                "candidates": [63.0, 75.0, 87.0],
                "strong_fields": ["pitch"],
            }
        ]
    )["summary"]
    assert summary["pitch_onset"]["f1"] == 0
    assert summary["candidate_recall"] == 1
    assert summary["pitch_coverage"] == 1
    assert summary["octave_errors"] == 1
    assert summary["strong_notes"]["pitch"]["wrong"] == 1


def test_unknown_truth_fingering_remains_unverifiable():
    reference = clip()
    reference["notes"][0].update(string=None, fret=None)
    summary = score(
        [
            {
                "id": "p",
                "onset_us": 100_000,
                "midi": 63.0,
                "string": 1,
                "fret": 0,
                "strong_fields": ["fingering"],
            }
        ],
        reference=reference,
    )["summary"]
    assert summary["strong_notes"]["fingering"]["unverifiable"] == 1
    assert summary["strong_notes"]["fingering"]["precision"] is None
    assert summary["fingering"]["compared"] == 0


def test_duration_has_20_percent_tolerance_and_instrument_breakdown():
    report = score([{"id": "p", "onset_us": 100_000, "offset_us": 690_000, "midi": 63.0}])
    assert report["summary"]["duration"]["accuracy"] == 1
    assert report["by_condition"][0]["playing"] == "pick"
    assert report["by_split"]["held_out"]["pitch_onset"]["f1"] is None


@pytest.mark.parametrize(
    "mutation",
    [
        {"previously_used": True, "split": "held_out"},
        {"notes": [{"id": "a", "midi": 63}]},
        {"notes": [{"id": "a", "onset_us": 100_000, "onset_uncertainty_us": 50_001, "midi": 63}]},
        {
            "notes": [
                {
                    "id": "a",
                    "onset_us": 100_000,
                    "onset_uncertainty_us": 100,
                    "midi": 64,
                    "string": 1,
                    "fret": 0,
                }
            ]
        },
        {"source": {"relative_path": "../private.mp4", "sha256": SHA, "duration_us": 2_000_000}},
        {"provenance": "unlabelled"},
    ],
)
def test_invalid_references_cannot_enter_evaluation(mutation):
    with pytest.raises(ValidationError):
        Clip.model_validate(clip(**mutation))


@pytest.mark.parametrize("same_key", ["session", "source"])
def test_recording_and_session_cannot_cross_splits(same_key):
    first = clip()
    second = clip(id="two", split="held_out", previously_used=False)
    if same_key == "session":
        second["source"] = {"relative_path": "two.mp4", "sha256": "c" * 64, "duration_us": 2_000_000}
    else:
        second["session_id"] = "session-b"
    with pytest.raises(ValidationError, match="leaked"):
        Dataset.model_validate({"clips": [first, second]})


def test_overlapping_crops_cannot_inflate_metrics():
    with pytest.raises(ValidationError, match="overlapping"):
        Dataset.model_validate({"clips": [clip(), clip(id="two")]})


def test_unknown_contact_cannot_claim_a_pressed_string():
    with pytest.raises(ValidationError):
        HandSample(time_us=0, visibility="visible", contact="possible", string=1, fret=12)
    assert HandSample(time_us=0, visibility="visible", min_fret=10, max_fret=13).contact == "unknown"


def test_prediction_revision_and_source_identity_are_mandatory():
    with pytest.raises(ValueError, match="revision"):
        score(dataset_sha256="c" * 64)
    with pytest.raises(ValueError, match="source"):
        score(clips=[{"id": "one", "source_sha256": "c" * 64}])
    with pytest.raises(ValueError, match="duplicate"):
        score(clips=[{"id": "one", "source_sha256": SHA}] * 2)


def test_impossible_predicted_fingering_cannot_be_counted_correct():
    with pytest.raises(ValueError, match="disagree"):
        score([{"id": "p", "onset_us": 100_000, "midi": 63.0, "string": 1, "fret": 12}])


def test_nan_and_strong_unknown_are_rejected():
    for fields in ({"midi": float("nan")}, {"candidates": [float("inf")]}, {"strong_fields": ["pitch"]}):
        with pytest.raises(ValidationError):
            Prediction(id="p", onset_us=0, **fields)


def test_source_verification_and_non_overwriting_outputs(tmp_path):
    source = tmp_path / "one.mp4"
    source.write_bytes(b"own test source")
    reference = clip()
    reference["source"]["sha256"] = digest(source)
    dataset = Dataset.model_validate({"clips": [reference]})
    verify_sources(dataset, tmp_path)
    before = copy.deepcopy(dataset.model_dump())
    out = tmp_path / "manifest.json"
    write_new(out, before)
    assert read_json(out) == before
    with pytest.raises(FileExistsError):
        write_new(out, {})
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_sources(dataset, tmp_path)
    assert dataset.model_dump() == before


def test_manual_measurement_is_optional_and_requires_an_observed_completed_task():
    case = {
        "id": "one",
        "source_sha256": SHA,
        "review": {"completed": True, "decisions": 3, "elapsed_us": 2_000_000, "provenance": "synthetic"},
    }
    assert score(clips=[case])["summary"]["manual_review"]["elapsed_us"] is None
    case["review"]["provenance"] = "observed"
    assert score(clips=[case])["summary"]["manual_review"]["decisions"] == 3
    case["review"]["completed"] = False
    assert score(clips=[case])["summary"]["manual_review"]["decisions"] is None


def test_wilson_empty_is_not_a_perfect_result():
    assert wilson(0, 0) is None
    lower, upper = wilson(60, 60)
    assert 0.93 < lower < 1 and upper == pytest.approx(1)


@pytest.mark.parametrize("measured_end", [600_000, 100_000, 90_000])
def test_baseline_reads_source_without_passing_reference_pitch_or_writing_next_to_it(
    tmp_path, monkeypatch, measured_end
):
    import wave

    import numpy as np

    from benchmarks.multimodal_evaluation import audio_baseline

    source = tmp_path / "one.wav"
    with wave.open(str(source), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(44100)
        stream.writeframes(b"\x00" * 44100 * 4)
    reference = clip()
    reference["source"].update(relative_path="one.wav", sha256=digest(source))
    dataset = Dataset.model_validate({"clips": [reference]})
    before = source.read_bytes()
    calls = []

    def extract(samples, config, **kwargs):
        calls.append((samples.shape, config.profile, kwargs))
        return {
            "observations": [
                {
                    "id": "p",
                    "onset_us": 100_000,
                    "offset_us": measured_end,
                    "midi": 75,
                    "alternatives": [63, 75],
                }
            ]
        }

    monkeypatch.setattr("tab_refiner.media.binaries", lambda: ("ffmpeg-unused", "ffprobe-unused"))
    monkeypatch.setattr(
        "tab_refiner.media.run_process", lambda cmd, cancel: np.zeros((44100, 2), dtype="<f4").tobytes()
    )
    monkeypatch.setattr("tab_refiner.audio.extract_features", extract)
    result = audio_baseline(dataset, tmp_path, DATASET_SHA)
    assert calls == [((44100, 2), "mono-clean", {"start_us": 0})]
    assert result.clips[0].events[0].midi == 75
    assert result.clips[0].events[0].string is None
    assert result.clips[0].events[0].strong_fields == []
    assert len(result.clips[0].duration_issues) == (measured_end <= 100_000)
    if measured_end <= 100_000:
        assert result.clips[0].events[0].offset_us is None
        assert result.clips[0].duration_issues[0].measured_offset_us == measured_end
    assert source.read_bytes() == before
    assert list(tmp_path.iterdir()) == [source]


def test_source_identity_is_rechecked_after_decode(tmp_path, monkeypatch):
    import wave

    import numpy as np

    from benchmarks.multimodal_evaluation import audio_baseline

    source = tmp_path / "one.wav"
    with wave.open(str(source), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(44100)
        stream.writeframes(b"\x00" * 44100 * 2)
    reference = clip()
    reference["source"].update(relative_path="one.wav", sha256=digest(source))
    dataset = Dataset.model_validate({"clips": [reference]})
    monkeypatch.setattr("tab_refiner.media.binaries", lambda: ("unused", "unused"))
    monkeypatch.setattr(
        "tab_refiner.media.run_process", lambda cmd, cancel: np.zeros(44100, dtype="<f4").tobytes()
    )

    def extract(*args, **kwargs):
        source.write_bytes(b"replaced")
        return {"observations": []}

    monkeypatch.setattr("tab_refiner.audio.extract_features", extract)
    with pytest.raises(ValueError, match="changed"):
        audio_baseline(dataset, tmp_path, DATASET_SHA)


@pytest.mark.parametrize(
    "onset,midi,matched",
    [
        (150_000, 63.5, 1),
        (150_001, 63.0, 0),
        (100_000, 63.50001, 0),
    ],
)
def test_frozen_onset_and_pitch_tolerances(onset, midi, matched):
    report = score([{"id": "p", "onset_us": onset, "midi": midi}])
    assert report["summary"]["pitch_onset"]["matched"] == matched


def test_corpus_counts_unique_recordings_and_nonoverlapping_labelled_fragments():
    from benchmarks.multimodal_evaluation import corpus_summary

    first = clip(end_us=1_000_000)
    second = clip(id="second-half", start_us=1_000_000)
    second["notes"][0].update(onset_us=1_100_000, offset_us=1_600_000)
    dataset = Dataset.model_validate({"clips": [first, second]})
    summary = corpus_summary(dataset)
    assert summary["source_recordings"] == 1
    assert summary["source_duration_us"] == 2_000_000
    assert summary["labelled_fragments"] == 2
    assert summary["labelled_duration_us"] == 2_000_000
    assert summary["attack_labels"] == 2
    assert summary["full_recording_fragments"] == 0
    assert summary["held_out_fragments"] == 0
    assert not summary["meets_initial_corpus_size"]


def test_corpus_size_alone_never_grants_independent_acceptance():
    references = []
    for i in range(30):
        row = clip(id=f"recording-{i}", end_us=20_000_000)
        row["source"] = {"relative_path": f"own-{i}.mp4", "sha256": f"{i:064x}", "duration_us": 20_000_000}
        references.append(row)
    dataset = Dataset.model_validate({"clips": references})
    report = evaluate(dataset, predictions(clips=[]), DATASET_SHA)
    assert report["corpus"]["meets_initial_corpus_size"]
    assert report["corpus"]["held_out_fragments"] == 0
    assert report["corpus"]["independent_fragments"] == 0
    assert report["independent_acceptance"] == "not_assessed"
    assert report["summary"]["pitch_onset"]["recall"] == 0


def test_exact_fingering_is_end_to_end_and_missing_predictions_reduce_recall():
    reference = clip()
    reference["notes"].append(
        {
            "id": "b",
            "onset_us": 800_000,
            "onset_uncertainty_us": 20_000,
            "midi": 65,
            "string": 1,
            "fret": 2,
        }
    )
    summary = score(
        [
            {"id": "right", "onset_us": 100_000, "midi": 63, "string": 1, "fret": 0},
            {"id": "same-pitch-wrong-string", "onset_us": 800_000, "midi": 65, "string": 2, "fret": 7},
            {"id": "extra", "onset_us": 1_200_000, "midi": 65, "string": 1, "fret": 2},
        ],
        reference=reference,
    )["summary"]
    assert summary["pitch_onset"]["matched"] == 2
    assert summary["fingering_exact"] == {
        "matched": 1,
        "predicted": 3,
        "references": 2,
        "precision": 1 / 3,
        "recall": 1 / 2,
        "f1": 2 / 5,
    }


def test_unknown_positions_do_not_become_false_precision_or_f1():
    reference = clip()
    reference["notes"].append(
        {
            "id": "unknown-position",
            "onset_us": 800_000,
            "onset_uncertainty_us": 20_000,
            "midi": 65,
        }
    )
    summary = score(
        [
            {"id": "right", "onset_us": 100_000, "midi": 63, "string": 1, "fret": 0},
            {"id": "unknown", "onset_us": 800_000, "midi": 65, "string": 1, "fret": 2},
        ],
        reference=reference,
    )["summary"]
    assert summary["fingering_exact"]["recall"] == 1
    assert summary["fingering_exact"]["references"] == 1
    assert summary["fingering_exact"]["precision"] is None
    assert summary["fingering_exact"]["f1"] is None


def test_duration_error_uses_labelled_releases_and_reports_coverage():
    reference = clip()
    reference["notes"].append(
        {
            "id": "b",
            "onset_us": 800_000,
            "onset_uncertainty_us": 20_000,
            "midi": 65,
            "offset_us": 1_100_000,
        }
    )
    summary = score(
        [{"id": "p", "onset_us": 120_000, "offset_us": 650_000, "midi": 63}],
        reference=reference,
    )["summary"]
    assert summary["onset_mae_us"] == 20_000
    assert summary["duration"]["labelled"] == 2
    assert summary["duration"]["compared"] == 1
    assert summary["duration"]["coverage"] == 1 / 2
    assert summary["duration"]["offset_mae_us"] == 50_000
    assert summary["duration"]["length_mae_us"] == 30_000


def test_reference_edit_bound_counts_wrong_fields_and_extra_attacks_without_inventing_review():
    reference = clip()
    reference["notes"].append(
        {
            "id": "unknown-position",
            "onset_us": 800_000,
            "onset_uncertainty_us": 20_000,
            "midi": 65,
        }
    )
    summary = score(
        [
            {
                "id": "wrong-length",
                "onset_us": 100_000,
                "offset_us": 400_000,
                "midi": 63,
                "string": 1,
                "fret": 0,
            },
            {"id": "known-pitch", "onset_us": 800_000, "midi": 65, "string": 2, "fret": 7},
            {"id": "extra", "onset_us": 1_200_000, "midi": 65},
        ],
        reference=reference,
    )["summary"]
    assert summary["reference_edits"] == {
        "fully_matching": 1,
        "reference_changes_at_least": 1,
        "extra_attacks_at_least": 1,
        "note_actions_lower_bound": 2,
    }
    assert summary["manual_review"]["decisions"] is None
