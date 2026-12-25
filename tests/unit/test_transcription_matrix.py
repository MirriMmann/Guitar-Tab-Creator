import json

import pytest

from benchmarks.librosa_comparison import digest
from benchmarks.transcription_matrix import evaluate, predict, write
from benchmarks.transcription_metrics import measure_rhythm, score, summarize_prediction


def note(time=0, midi=60, string=1, fret=4):
    return {
        "onset_us": time,
        "midi": midi,
        "string": string,
        "fret": fret,
        "observation_id": f"{time}-{string}",
    }


def pred(*notes):
    return {"notes": list(notes), "queue": [], "seconds": 0.1}


def test_attack_before_pitch_no_sliding_to_neighbour():
    measured = [(0, [note()]), (200_000, [note(200_000, 62)])]
    row = score(measured, pred(note(50_000, 62), note(251_000, 62)))
    assert row["missed_attacks"] == row["extra_attacks"] == row["pitch_errors"] == 1
    assert row["wrong_predictions_outside_queue"] == 2
    assert row["correct_pitches"] == 0
    assert row["attack_precision"] == row["attack_recall"] == 0.5
    assert row["consecutive_error_groups"] == [3]


def test_unison_one_to_one_and_missing_voice():
    expected = [(0, [note(), note(string=2, fret=9)])]
    row = score(expected, pred(note(string=2, fret=9)))
    assert row["correct_pairs"] == 1 and row["missing_voices"] == 1 and not row["missed_attacks"]
    assert row["chords"] == 1 and not row["correct_chords"]
    row = score(expected, pred(note(string=2, fret=9), note()))
    assert row["correct_chords"] == 1 and row["pitch_precision"] == 1


def test_order_only_does_not_score_timing():
    row = score([(None, [note()]), (None, [note(midi=62)])], pred(note(800000, 62)), "order")
    assert row["onset_mae_ms"] is None and "attack_precision" not in row
    assert row["correct_pairs"] == 1 and row["missed_attacks"] == 1


def test_search_and_review_are_separate():
    actual = pred(dict(note(), search_candidates=[note(string=2)]), dict(note(90000), search_candidates=[]))
    actual["queue"] = [dict(note(), alternatives=[note(string=2)])]
    row = score([(0, [note(string=2)]), (90000, [note(string=2)])], actual)
    assert row["selection_errors"] == row["fixable_in_queue"] == row["absent_from_search"] == 1
    assert row["wrong_predictions_outside_queue"] == 1
    assert row["reviews_per_100"] == 50 and row["consecutive_error_groups"] == [2]


def test_partial_and_unknown_do_not_create_false_errors():
    row = score([(0, [note(string=None, fret=None)])], pred(note(), note(500000)), "partial")
    assert row["pair_recall"] is None and row["correct_pitches"] == 1
    assert "pitch_precision" not in row and "extra_attacks" not in row
    assert row["selection_errors"] == row["wrong_predictions_outside_queue"] == 0


def test_manual_and_grid_are_not_inferred_from_review_size():
    data = pred(note(250000), note(900000))
    data["rhythm"] = {
        "bpm": 120,
        "anchors": [
            {"beat": {"num": i, "den": 1}, "time_us": t} for i, t in enumerate([250000, 900000, 1000000])
        ],
    }
    assert measure_rhythm(data)["grid_mae_ms"] == 75
    sections = [([(250000, [note()]), (900000, [note()])], "complete", 0, 1000000)]
    assert summarize_prediction(data, sections)["manual_actions_per_100"] is None
    assert summarize_prediction(data, sections, 1)["manual_actions_per_100"] == 50
    with pytest.raises(ValueError):
        summarize_prediction(data, sections, -1)


def test_capture_before_labels_and_no_private_events_in_aggregate(tmp_path, monkeypatch):
    video = tmp_path / "sample"
    video.write_bytes(b"fixture")
    plan = tmp_path / "plan.json"
    write(
        plan, {"case": {"video": {"relative_path": "sample", "sha256": digest(video)}, "tuning": "standard"}}
    )
    destination = tmp_path / "out"
    labels = tmp_path / "labels.json"

    def capture(*_):
        assert not labels.exists()
        yield "mp4", pred(note())

    monkeypatch.setattr("benchmarks.transcription_matrix.capture", capture)
    predict(plan, tmp_path, destination)
    write(labels, {"case": {"gp": {"sha256": "f" * 64}}})
    with pytest.raises(ValueError, match="different video"):
        evaluate(plan, tmp_path, destination, labels)
    write(labels, {"case": {}})
    monkeypatch.setattr(
        "benchmarks.transcription_metrics.reference_sections",
        lambda *_: [([(0, [note()])], "complete", 0, 100000)],
    )
    report = evaluate(plan, tmp_path, destination, labels)
    assert report["cases"]["case"]["modes"]["mp4"]["sections"][0]["correct_pairs"] == 1
    assert not any(x in json.dumps(report) for x in ["observation_id", "onset_us", "relative_path", "midi"])
    write(destination / "case/mp4.json", pred())
    with pytest.raises(ValueError, match="changed"):
        evaluate(plan, tmp_path, destination, labels)


def test_unsafe_recording_id(tmp_path):
    plan = tmp_path / "plan.json"
    write(plan, {"../other": {}})
    with pytest.raises(ValueError, match="Invalid recording"):
        predict(plan, tmp_path, tmp_path / "out")


def test_internal_candidate_hidden_by_truncation_and_counted_once():
    event = dict(note(), search_candidates=[note(string=3)], alternatives=[])
    measured = [(0, [note(string=3)])]
    row = score(measured, pred(event))
    assert row["selection_errors"] == 1
    assert row["absent_from_search"] == row["absent_from_saved_candidates"] == 0
    assert row["wrong_predictions_outside_queue"] == 1


def test_chord_extra_voice_missing_attack_run_boundary():
    measured = [(0, [note(), note(string=2)]), (125000, [note()]), (250000, [note()])]
    row = score(measured, pred(note(), note(string=2), note(string=3), note(125000)))
    assert row["extra_voices"] == 1 and row["extra_attacks"] == 0
    assert row["missed_attacks"] == 1 and row["correct_chords"] == 0
    assert row["consecutive_error_groups"] == [1, 1]


def test_predicted_extra_note_cannot_hide_timing_miss():
    row = score([(100000, [note()])], pred(note(49000), note(151000)))
    assert row["matched_attacks"] == 0
    assert row["extra_attacks"] == 2 and row["missed_attacks"] == 1


def test_archive_source_mismatch_is_refused(tmp_path):
    from benchmarks.issue16_capture import cached

    analysis = tmp_path / "analysis.json"
    write(analysis, {"asset_id": "x", "project_id": "p"})
    case = {"video": {"sha256": "a" * 64}}
    spec = {
        "state": {"id": "p", "assets": [{"id": "x", "source_sha256": "b" * 64}]},
        "analysis": {"relative_path": analysis.name, "sha256": digest(analysis)},
    }
    with pytest.raises(ValueError, match="Wrong archived"):
        list(cached(spec, case, tmp_path))


def test_recovery_offer_is_counted_once_and_requires_the_exact_position():
    data = pred()
    data["queue"] = [
        {**note(40000), "selected": None, "reasons": ["missing"], "alternatives": [note()]},
        {**note(80000), "selected": None, "reasons": ["missing"], "alternatives": [note(string=2)]},
    ]
    row = score([(0, [note()]), (80000, [note()])], data)
    assert row["recoverable_missing"] == row["missing_without_exact_offer"] == 1
    assert row["missed_attacks"] == 2
    assert score([(None, [note()])], data, "order")["missing_queue_unknown"] == 1
