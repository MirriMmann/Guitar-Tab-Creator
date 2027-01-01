from threading import Event

import pytest

from tab_refiner.audio import Cancelled
from tab_refiner.phrase_paths import fragment_plans
from tab_refiner.phrase_review import PhraseDecision, apply_decision, chosen_notes, review_points


def notes(length=3):
    return [
        {
            "observation_id": f"obs-{i}",
            "onset_us": i * 300000,
            "offset_us": (i + 1) * 300000,
            "midi": 64 + i,
            "string": 1,
            "fret": i,
            "source_event_id": str(i),
            "cost_components": {"audio": 0.0},
            "alternatives": [
                {"midi": 64 + i, "string": 2, "fret": 5 + i, "cost": 0.0},
                {"midi": 65 + i, "string": 1, "fret": 1 + i, "cost": -1},
            ],
        }
        for i in range(length)
    ]


def make_phrase(source):
    return {"notes": source, "excluded": [], "fragments": fragment_plans(source, Event())}


def test_keep_equal_paths_and_undo_only_the_linked_notes():
    source = notes(4)
    source[3]["review"] = {"reasons": ["pitch"], "alternatives": [{"midi": 68, "string": 1, "fret": 4}]}
    phrase = make_phrase(source)
    assert len(phrase["fragments"]) == 1 and len(review_points(phrase)) == 1
    assert chosen_notes(phrase, None) == source
    action = PhraseDecision(observation_id="obs-0", fragment=1, fragment_indices=[0, 2])
    saved = apply_decision(phrase, None, action)
    assert [n["string"] for n in chosen_notes(phrase, saved)] == [2, 1, 2, 1]
    with pytest.raises(ValueError):
        apply_decision(phrase, saved, action)
    single = PhraseDecision(observation_id="obs-3", choice={"midi": 68, "string": 1, "fret": 4})
    saved = apply_decision(phrase, saved, single)
    undo = PhraseDecision(observation_id="obs-0", fragment=-1)
    assert apply_decision(phrase, saved, undo) == apply_decision(phrase, None, single)
    assert chosen_notes(phrase, None) == source


@pytest.mark.parametrize(
    "field", ["contact", "motion", "locked", "chord", "gap", "review", "pitch", "expensive"]
)
def test_barriers(field):
    a = notes(3)
    if field in ("contact", "motion"):
        a[1]["cost_components"][field] = -0.01
    elif field == "chord":
        a[1]["attack_group"] = "attack-0"
    elif field == "review":
        a[1]["review"] = {"reasons": ["pitch"], "alternatives": []}
    elif field == "gap":
        a[1]["onset_us"] = 1000000
        a[1]["offset_us"] = 1100000
        a[2]["onset_us"] = 1800000
        a[2]["offset_us"] = 2000000
    elif field == "pitch":
        a[1]["pitch_disagreement"] = True
    elif field == "expensive":
        a[1]["alternatives"][0]["cost"] = 1
    assert not fragment_plans(a, Event(), locked={"1"} if field == "locked" else set())


def test_multiple_nonoverlapping_routes():
    a = notes(8)
    for n in a:
        n["string"] = 2
        n["fret"] += 5
        n["alternatives"] = [
            {"midi": n["midi"], "string": s, "fret": n["fret"] + d, "cost": 0.0} for s, d in [(1, -5), (3, 4)]
        ]
    p = make_phrase(a)
    assert sorted(len(g["original"]) for g in p["fragments"]) == [2, 6]
    assert all(len(g["routes"]) == 2 for g in p["fragments"])
    s = apply_decision(p, None, PhraseDecision(observation_id="obs-0", fragment=1))
    s = apply_decision(p, s, PhraseDecision(observation_id="obs-6", fragment=2))
    assert all(n["string"] != 2 for n in chosen_notes(p, s))
    s = apply_decision(p, s, PhraseDecision(observation_id="obs-0", fragment=-1))
    assert chosen_notes(p, s)[:6] == a[:6]
    assert chosen_notes(p, s)[6]["string"] != 2


@pytest.mark.parametrize(
    "action,subset", [(2, None), (1, [4]), (1, [1, 1]), (0, [0]), (-1, None), (None, [0])]
)
def test_reject_stale_or_invalid_selection(action, subset):
    with pytest.raises(ValueError):
        apply_decision(
            make_phrase(notes()),
            None,
            PhraseDecision(observation_id="obs-0", fragment=action, fragment_indices=subset),
        )


def test_cancel():
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        fragment_plans(notes(), cancel)


def test_held_chord_string_is_never_offered_to_following_fragment():
    source = notes(4)
    source[0].update(string=2, fret=5, attack_group="held", offset_us=950000)
    assert not fragment_plans(source, Event())


def test_same_time_without_group_is_also_protected():
    source = notes(3)
    source[1]["onset_us"] = source[0]["onset_us"]
    assert not fragment_plans(source, Event())


def test_comparison_without_weak_cues_detects_a_flip():
    source = notes(3)
    for n in source:
        n["cost_components"]["visual"] = 0.05
        n["alternatives"][0]["cost"] = 0.02
    assert not fragment_plans(source, Event())[0]["routes"][0]["unstable"]
    for n in source:
        n["alternatives"][0]["weak"] = 0.0
    assert fragment_plans(source, Event())[0]["routes"][0]["unstable"]


def test_review_replay_undo_and_budgets():
    from benchmarks.phrase_fragments import replay_first

    snapshots = replay_first(make_phrase(notes(8)))
    assert list(snapshots) == ["1", "3", "5", "8"]
    assert snapshots["1"]["obs-0"] == (2, 5)
    assert snapshots["1"]["obs-7"] == (1, 7)
    assert snapshots["3"]["obs-7"] == (2, 12)
    assert snapshots["3"] == snapshots["8"]


def test_two_groups_cannot_move_overlapping_notes_to_same_free_string():
    source = notes(4)
    source[1]["offset_us"] += 100_000
    for n in source[2:]:
        n.update(string=3, fret=n["fret"] + 9)
    phrase = make_phrase(source)
    first = apply_decision(phrase, None, PhraseDecision(observation_id="obs-0", fragment=1))
    second = apply_decision(phrase, first, PhraseDecision(observation_id="obs-2", fragment=1))
    with pytest.raises(ValueError, match="Струна уже занята"):
        chosen_notes(phrase, second)
    assert chosen_notes(phrase, first)[2]["string"] == 3


def test_selective_oracle_charges_for_unchecking_and_changing_routes():
    from benchmarks.phrase_fragments import selective_oracle

    actions = [([0, 1, 2], [[1, 2, 3], [4, 5, 6]]), ([3, 4], [[7, 8]])]
    truth = {0: 4, 1: 2, 2: 6, 3: 7, 4: 8}
    assert selective_oracle(actions, truth, {0, 2, 3, 4}) == {"1": 0, "3": 2, "5": 4, "8": 4}
