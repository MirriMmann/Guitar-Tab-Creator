"""Source integrity and fair mode comparison for the full-recording benchmark."""

import pytest

from benchmarks import recording_evaluation as benchmark
from benchmarks.multimodal_evaluation import (
    Clip,
    Dataset,
    PredictedClip,
    Prediction,
    Source,
    TruthNote,
    digest,
)
from benchmarks.recording_evaluation import BoundFile, Inputs, RecordingInput, RecordingSpec

DATASET_HASH = "a" * 64


def video_clip(root, **changes):
    path = root / "video.mp4"
    path.write_bytes(b"video fixture")
    values = {
        "id": "piece",
        "session_id": "fixture",
        "split": "development",
        "previously_used": True,
        "instrument": "guitar",
        "playing": "pick",
        "condition": "clean",
        "source": Source(relative_path=path.name, sha256=digest(path), duration_us=1_000_000),
        "start_us": 0,
        "end_us": 1_000_000,
        "tuning": [63, 58, 54, 49, 44, 39],
        "annotation": "complete",
        "provenance": "developer_reviewed",
        "annotation_method": "Synthetic independent timing fixture.",
        "notes": [
            TruthNote(id="a", onset_us=100_000, onset_uncertainty_us=10_000, midi=63, string=1, fret=0)
        ],
    }
    return Clip.model_validate({**values, **changes})


def bound(root, name, content):
    path = root / name
    path.write_bytes(content)
    return BoundFile(relative_path=name, sha256=digest(path))


def input_case(clip, **changes):
    values = {
        "id": "piece",
        "source_sha256": clip.source.sha256,
        "purpose": "regression",
        "geometry_provenance": "No geometry in this fixture.",
    }
    return RecordingInput.model_validate({**values, **changes})


def manifest(case):
    return Inputs(schema_version="recognition-baseline-inputs.v1", dataset_sha256=DATASET_HASH, cases=[case])


def test_reference_file_cannot_be_used_as_draft_even_under_another_name(tmp_path):
    clip = video_clip(tmp_path)
    reference = bound(tmp_path, "correct.gp", b"same GP")
    draft = bound(tmp_path, "wrong-name.gp", b"same GP")
    case = input_case(clip, reference_gp=reference, draft_gp=draft)
    with pytest.raises(ValueError, match="reference GP"):
        benchmark.validate_inputs(Dataset(clips=[clip]), manifest(case), tmp_path, DATASET_HASH)


def test_manifest_rejects_changed_gp_and_wrong_dataset_version(tmp_path):
    clip = video_clip(tmp_path)
    reference = bound(tmp_path, "correct.gp", b"reference")
    draft = bound(tmp_path, "draft.gp", b"incorrect")
    inputs = manifest(input_case(clip, reference_gp=reference, draft_gp=draft))
    dataset = Dataset(clips=[clip])
    assert benchmark.validate_inputs(dataset, inputs, tmp_path, DATASET_HASH)
    assert benchmark.available_modes(inputs.cases[0]) == ["audio_observations", "audio_only", "audio_draft"]
    with pytest.raises(ValueError, match="another reference"):
        benchmark.validate_inputs(dataset, inputs, tmp_path, "b" * 64)
    (tmp_path / draft.relative_path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="private input changed"):
        benchmark.validate_inputs(dataset, inputs, tmp_path, DATASET_HASH)


def test_partial_fragment_only_reports_matches_for_reviewed_attacks(tmp_path):
    clip = video_clip(tmp_path, annotation="partial", start_us=50_000, end_us=200_000)
    full = PredictedClip(
        id="piece",
        source_sha256=clip.source.sha256,
        events=[
            Prediction(id="before", onset_us=40_000, offset_us=80_000, midi=63),
            Prediction(id="p", onset_us=100_000, offset_us=300_000, midi=63),
            Prediction(id="unknown", onset_us=170_000, midi=70),
            Prediction(id="after", onset_us=200_000, midi=65),
        ],
    )
    sliced = benchmark.slice_prediction(clip, full)
    assert [(event.id, event.offset_us) for event in sliced.events] == [("p", 200_000), ("unknown", None)]
    assert benchmark.partial_diagnostics(clip, sliced) == {
        "id": clip.id,
        "reviewed_attacks": 1,
        "onset_matches": 1,
        "pitch_onset_matches": 1,
        "predicted_attacks": 2,
    }


def test_audio_without_draft_has_no_score_notes_or_reference_gp_access(tmp_path, monkeypatch):
    clip = video_clip(tmp_path)
    reference = bound(tmp_path, "correct.gp", b"reference")
    case = input_case(clip, reference_gp=reference)
    spec = RecordingSpec(clip.source, clip.tuning, clip.capo, clip.fret_count)
    observed = {"id": "obs-1", "midi": 63, "onset_us": 100_000, "offset_us": 300_000, "alternatives": [75]}
    monkeypatch.setattr(benchmark, "extract_audio", lambda *_: {"observations": [observed]})
    monkeypatch.setattr(benchmark, "peak_memory", lambda: 10)
    monkeypatch.setattr(benchmark, "prepare_project", lambda *_: pytest.fail("no calibration or draft"))
    monkeypatch.setattr(BoundFile, "checked_path", lambda *_: pytest.fail("reference read during inference"))

    def transcribe(state, features, comparison, *_):
        assert state["score"]["events"] == []
        assert comparison["matches"] == []
        assert features["observations"] == [observed]
        return {
            "notes": [
                {
                    **observed,
                    "observation_id": observed["id"],
                    "string": 1,
                    "fret": 0,
                    "review": None,
                    "visual": {"weight": 0},
                }
            ],
            "excluded": [],
        }

    monkeypatch.setattr(benchmark, "recording_phrase", transcribe)
    result = benchmark.run_recording(case, spec, tmp_path, tmp_path / "work")
    assert set(result["modes"]) == {"audio_observations", "audio_only"}
    assert result["modes"]["audio_only"]["phrase_review_points"] == 0
    assert result["modes"]["audio_only"]["predictions"]["events"][0]["fret"] == 0


def test_scoring_does_not_penalize_recording_without_a_draft(tmp_path):
    first = video_clip(tmp_path)
    second = first.model_copy(
        update={
            "id": "creation",
            "source": Source(
                relative_path="creation.mp4", sha256="c" * 64, duration_us=first.source.duration_us
            ),
        }
    )
    reference = bound(tmp_path, "correct.gp", b"reference")
    draft = bound(tmp_path, "wrong.gp", b"draft")
    cases = [
        input_case(first, reference_gp=reference, draft_gp=draft),
        input_case(second, id="creation", reference_gp=reference),
    ]
    inputs = Inputs(schema_version="recognition-baseline-inputs.v1", dataset_sha256=DATASET_HASH, cases=cases)
    obs = {"id": "obs-1", "midi": 63, "onset_us": 100_000, "offset_us": 300_000, "alternatives": []}
    phrase = {
        "notes": [
            {
                **obs,
                "observation_id": obs["id"],
                "string": 1,
                "fret": 0,
                "review": None,
                "visual": {"weight": 0},
            }
        ],
        "excluded": [],
    }
    results = {
        case.id: {
            "modes": {
                mode: benchmark.mode_result(
                    case, clip, [obs], None if mode == "audio_observations" else phrase, 1.0
                )
                for mode in benchmark.available_modes(case)
            }
        }
        for case, clip in zip(cases, [first, second], strict=True)
    }
    reports, paired = benchmark.score_recordings(
        Dataset(clips=[first, second]), inputs, results, tmp_path / "out"
    )
    assert reports["audio_only"]["summary"]["pitch_onset"]["references"] == 2
    assert reports["audio_draft"]["summary"]["pitch_onset"]["references"] == 1
    assert reports["audio_draft"]["unavailable_recordings"] == [{"id": "creation", "reason": "no_draft"}]
    assert paired["clip_ids"] == ["piece"]
    assert paired["modes"]["audio_only"]["pitch_onset"]["references"] == 1
