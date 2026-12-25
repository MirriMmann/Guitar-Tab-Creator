from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.atlas import pitch
from benchmarks.atlas.compare import compare, reassign
from benchmarks.atlas.optical import alias_frequency, vibration_control
from benchmarks.atlas.pitch import Attack, assign_positions, positions, select_pitch
from benchmarks.atlas.spectra import fit_costs, template
from benchmarks.librosa_comparison import digest
from benchmarks.transcription_matrix import write
from tab_refiner.audio_draft import TUNINGS

BASS = TUNINGS["bass-standard"]
FLAT = TUNINGS["half-step"]


def test_instrument_bounds_and_anchors():
    assert positions(28, BASS, 24, 0) == [(4, 0)]
    assert positions(39, FLAT, 24, 0) == [(6, 0)]
    assert positions(65, FLAT, 24, 2)[0] == (1, 0)
    assert positions(87, FLAT, 24, 2) == [(1, 22)]
    assert not positions(88, FLAT, 24, 2)
    a = Attack(0, 43, 0, 100)
    b = Attack(1, 43, 0, 100)
    assert select_pitch([[a, b]], 0.9, anchors=[a, b]) == [a, b]
    assert select_pitch([[a, b]], 0.9, anchors=[a]) == [a]
    assert select_pitch([[Attack(2, 44, 0, 100, 0.4), b]], 0.5) == [b]


def test_repeat_requires_separate_peaks_with_valley():
    a = Attack(0, 30, 10_000, 50_000)
    b = Attack(1, 30, 70_000, 130_000)
    t = np.arange(9) * 10_000

    def select(curve):
        return select_pitch([[b]], 0.6, anchors=[a], curves={30: (t, curve)})

    assert select([0, 0.8, 0.7, 0.7, 0.7, 0.7, 0.7, 0.8, 0]) == [a]
    assert select([0, 0.8, 0.7, 0.3, 0.1, 0.1, 0.1, 0.1, 0]) == [a]
    assert select([0, 0.8, 0.7, 0.3, 0.1, 0.2, 0.3, 0.8, 0]) == [a, b]
    assert select_pitch([[b]], 0.6, anchors=[a]) == [a]
    with pytest.raises(ValueError):
        select([0.5])


def test_assignment_uses_whole_chord_and_keeps_impossible_voices():
    a, b, c, d = (Attack(i, m, 0, 100) for i, m in enumerate([43, 45, 28, 26]))
    costs = {0: {(1, 0): 0, (2, 5): 50}, 1: {(1, 2): 0}, 2: {(4, 0): 0}, 3: {(4, -2): 0}}
    result = assign_positions([d, c, b, a], costs, BASS, 24)
    assert result.optimal
    assert result.by_index == {0: (2, 5), 1: (1, 2), 2: (4, 0), 3: None}
    assert a.offset_us == 100
    assert assign_positions([], {}, BASS, 24).by_index == {}


@pytest.mark.parametrize("timeout", [False, True])
def test_unsorted_overlaps_and_locked_positions(monkeypatch, timeout):
    if timeout:
        monkeypatch.setattr(pitch, "milp", lambda *args, **kwargs: SimpleNamespace(success=False, x=None))
    events = [Attack(1, 43, 90, 110), Attack(2, 43, 110, 150), Attack(0, 43, 0, 100)]
    costs = {i: {(1, 0): 0} for i in range(3)}
    assignment = assign_positions(events, costs, BASS, 24, locked={1: (1, 0)})
    assert assignment.by_index == {0: None, 1: (1, 0), 2: (1, 0)}
    assert assignment.optimal != timeout
    with pytest.raises(ValueError, match="Overlapping"):
        assign_positions(events, costs, BASS, 24, locked={0: (1, 0), 1: (1, 0)})
    with pytest.raises(ValueError, match="Unplayable"):
        assign_positions(events, costs, BASS, 24, locked={1: (1, 3)})


def test_reassign_never_uses_other_pitch_or_overwrites_original():
    note = {
        "onset_us": 0,
        "offset_us": 100,
        "midi": 43,
        "string": 2,
        "fret": 5,
        "cost_components": {"audio": 0.1},
        "alternatives": [
            {"midi": 44, "string": 1, "fret": 1, "cost": -5},
            {"midi": 43, "string": 1, "fret": 0, "cost": 0},
        ],
    }
    revised, counts = reassign([note], BASS, move_penalty=0)
    assert counts["moved"] == 1 and counts["held"] == 0
    assert revised[0] == dict(note, string=1, fret=0)
    assert note["string"] == 2
    assert reassign([note], BASS)[0] == [note]
    doubles, counts = reassign([note] * 3, BASS)
    assert counts["held"] == 1 and len(doubles) == 3
    assert sum(n["string"] is None for n in doubles) == 1


def test_check_frozen_before_reference_access(tmp_path):
    plan = tmp_path / "plan.json"
    write(plan, {"one": {"tuning": "half-step"}})
    (tmp_path / "one").mkdir()
    write(tmp_path / "one/mp4.json", {})
    write(
        tmp_path / "predictions.json",
        {
            "plan_sha256": digest(plan),
            "cases": {"one": {"tuning": "half-step", "predictions": {"mp4": "invalid"}}},
        },
    )
    with pytest.raises(ValueError, match="Prediction changed"):
        compare(tmp_path, "mp4", plan, tmp_path / "missing.json", tmp_path, 0.5)


def test_spectral_control_handles_silence_missing_profiles_and_string_conflicts():
    x, y, z = np.eye(3)
    a, b, c = (1, 0), (2, 5), (1, 2)
    bank = {a: x, b: y, c: z}
    assert fit_costs(x, bank, [[a, b]])[0] == {a: 0, b: 1}
    assert fit_costs(y + z, bank, [[a, b], [c]])[0] == {b: pytest.approx(0)}
    assert fit_costs(x, bank, [[a], [c]]) is None
    assert fit_costs(x, {a: x}, [[a, b]]) is None
    assert fit_costs(x * 0, bank, [[a, b]]) is None
    assert template({(2, 0): x, (2, 4): y}, (2, 2)) is not None
    with pytest.raises(ValueError):
        fit_costs(x, {a: [1, 0]}, [[a]])


@pytest.mark.parametrize("fps", [60, 240])
def test_optical_control_uses_actual_timestamps_and_rejects_camera_motion(fps):
    t = np.arange(fps) / fps
    pts = np.tile(np.rint(t * 1e6), (2, 1))
    lanes = np.zeros((2, len(t), 4))
    lanes[1, :, 3] = np.sin(2 * np.pi * 440 * t)

    def control(times, bg, quiet=(True, False)):
        return vibration_control(times, lanes, bg, quiet, [69])

    out = control(pts, 0 * lanes)
    assert out["fps"] == pytest.approx(fps, rel=0.001)
    assert out["matched"][1, 3, 0] > 0 and not out["matched"][1, :3, 0].any()
    assert not control(pts, lanes)["matched"].any()
    assert control(pts, lanes, (False, False)) is None
    pts[1, 3] = pts[1, 2]
    assert control(pts, lanes) is None
    assert alias_frequency(440, 60) == 20


def test_review_margins_use_both_neighbours_and_skip_chords():
    from benchmarks.atlas.review import rank_positions, review_hits

    base = {"midi": 43, "string": 1, "fret": 0, "cost_components": {"audio": 0.0}, "alternatives": []}
    notes = [dict(base, onset_us=i * 100_000, offset_us=(i + 1) * 100_000) for i in range(3)]
    alt = {"midi": 43, "string": 2, "fret": 5, "cost": 0.0}
    notes[1]["alternatives"] = [dict(alt, string=3, fret=10)]
    notes[2]["alternatives"] = [dict(alt, cost=0.005)]
    order = rank_positions(notes)
    assert order == [2, 1]
    truth = [(n["onset_us"], [alt if i == 1 else base]) for i, n in enumerate(notes)]
    result = review_hits(notes, order, [(truth, "complete", 0, 300_000)])
    assert result["position_errors"] == 1
    assert result["hits"] == {"1": 0, "3": 1, "5": 1, "8": 1}
    assert review_hits(notes, order, [(truth, "order", 0, 300_000)]) is None
    assert rank_positions(notes + [notes[-1]]) is None
