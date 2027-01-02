from copy import deepcopy

import pytest

from benchmarks import acceptance_capture
from benchmarks.acceptance_score import aggregate, compare, load_frozen, measure


def note(identity, onset=0, string=1, fret=0, midi=64):
    return {"observation_id": identity, "onset_us": onset, "string": string, "fret": fret, "midi": midi}


def prediction(*notes):
    return {"notes": list(notes), "queue": []}


def test_shared_pitch_and_damage_are_separate_from_recovered_attacks():
    a, b, c = note("a"), note("b", 200000), note("c", 400000)
    sections = [([(0, [a]), (200000, [b]), (400000, [c])], "complete", 0, 600000)]
    wrong = dict(b, string=2, fret=5)
    previous = prediction(a, wrong)
    current = prediction(b, c)
    row = compare(previous, current, sections)
    assert row["common_pitch"] == 1
    assert row["wrong_before_common"] == 1 and row["wrong_after_common"] == 0
    assert row["lost_correct"] == 1 and row["gained_correct"] == 2
    assert row["after"]["missing"] == 1 and row["after"]["missed_attack"] == 1


def test_separate_wrong_pitch_extra_voice_and_unlabelled_fingering():
    event = note("e")
    expected = [(0, [dict(event, string=None, fret=None)]), (250000, [event])]
    actual = prediction(event, note("wrong", 250000, 1, 2, 66), note("ex", 250000, 2, 1, 60))
    counts, _, _ = measure(actual, [(expected, "complete", 0, 500000)])
    assert counts["known"] == 1 and counts["pitch_matched"] == 1 and counts["correct"] == 0
    assert counts["wrong_pitch"] == counts["extra_voice"] == 1
    assert counts["hidden"] == 2 and counts["extra_attack"] == 0


def test_budget_counts_only_exact_offers_and_never_reuses_a_missing_offer():
    a = note("a")
    b = note("b", string=2, fret=5)
    expected = [(0, [a, b]), (300000, [a])]
    wrong = note("wrong", 300000, 3, 9)
    actual = prediction(wrong)
    actual["queue"] = [
        dict(a, reasons=["missing"], selected=None, alternatives=[a, b]),
        dict(b, reasons=[], selected=b, alternatives=[]),
        dict(wrong, reasons=["position"], selected=wrong, alternatives=[a]),
    ]
    counts, budgets, _ = measure(actual, [(expected, "complete", 0, 500000)])
    assert counts["missing"] == 2 and counts["wrong_position"] == 1
    assert budgets == {"1": 1, "3": 2, "5": 2, "8": 2}
    assert counts["hidden"] == 0


def test_partial_labels_do_not_treat_unmarked_attacks_as_false_positives():
    a = note("a")
    b = note("b", 200000)
    extra = note("extra", 900000)
    actual = prediction(a, b, extra)
    original = deepcopy(actual)
    counts, _, _ = measure(actual, [([(0, [a])], "partial", 0, 800000)])
    assert counts["extra"] == counts["hidden"] == counts["errors"] == 0
    assert original == actual


def test_prevent_comparison_after_manifest_or_plan_change(tmp_path):
    (tmp_path / "predictions.json").write_text('{"plan_sha256":"p"}', encoding="utf8")
    with pytest.raises(ValueError, match="manifest"):
        load_frozen(tmp_path, "p", "unverified")
    with pytest.raises(ValueError, match="plans"):
        load_frozen(tmp_path, "edited")


def test_totals_use_matching_denominators_and_keep_partial_separate():
    a = note("a")
    b = note("b", string=2, fret=5)
    sections = [([(0, [a])], "complete", 0, 100)]
    improved = compare(prediction(b), prediction(a), sections)
    regressed = compare(prediction(a), prediction(b), sections)
    report = aggregate(
        {
            "a": {"annotations": ["order"], "baseline_to_auto": improved},
            "b": {"annotations": ["complete"], "baseline_to_auto": improved},
            "c": {"annotations": ["partial"], "baseline_to_auto": regressed},
        }
    )["baseline_to_auto"]
    assert report["nonpartial"]["before"]["reference"] == 2
    assert report["nonpartial"]["position_error_reduction"] == 1
    assert report["timed"]["gained_correct"] == 1
    assert report["order"]["gained_correct"] == 1
    assert report["partial"]["lost_correct"] == 1
    assert report["partial"]["position_error_reduction"] is None


def test_interrupted_case_can_resume_without_overwriting_predictions(tmp_path, monkeypatch):
    settings = {"plan_sha256": "a", "release": "b", "cases": {}}
    acceptance_capture.checkpoint(tmp_path, settings)

    def crash(row, source, folder):
        (folder / "scratch").touch()
        raise RuntimeError("interrupted")

    monkeypatch.setattr(acceptance_capture, "capture", crash)
    case = {"video": {"sha256": "abc"}}
    with pytest.raises(RuntimeError, match="interrupted"):
        acceptance_capture.capture_case(tmp_path, "case", case, None)
    assert not (tmp_path / "case").exists()
    saved = acceptance_capture.resume_manifest(tmp_path, settings, ["case"])
    monkeypatch.setattr(acceptance_capture, "capture", lambda *_: {"source_sha256": "abc"})
    _, fingerprint = acceptance_capture.capture_case(tmp_path, "case", case, None)
    saved["cases"]["case"] = fingerprint
    acceptance_capture.checkpoint(tmp_path, saved)
    assert acceptance_capture.resume_manifest(tmp_path, settings, ["case"]) == saved
    with pytest.raises(FileExistsError):
        acceptance_capture.capture_case(tmp_path, "case", case, None)
    with pytest.raises(ValueError, match="settings"):
        acceptance_capture.resume_manifest(tmp_path, {**settings, "release": "changed"}, ["case"])
    (tmp_path / "case" / "capture.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="prediction"):
        acceptance_capture.resume_manifest(tmp_path, settings, ["case"])
    (tmp_path / "progress.json").rename(tmp_path / "predictions.json")
    with pytest.raises(ValueError, match="immutable"):
        acceptance_capture.resume_manifest(tmp_path, settings, ["case"])
