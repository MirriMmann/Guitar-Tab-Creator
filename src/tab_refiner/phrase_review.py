"""Review decisions apply only to a replayable preview candidate."""

from typing import Annotated

from pydantic import Field

from .domain import StrictModel


class PhrasePosition(StrictModel):
    midi: int = Field(ge=0, le=127)
    string: int = Field(ge=1, le=6)
    fret: int = Field(ge=0, le=36)


class PhraseChoice(PhrasePosition):
    observation_id: str = Field(pattern=r"^obs-[0-9]+$", max_length=16)


class PhraseDecision(StrictModel):
    observation_id: str = Field(pattern=r"^obs-[0-9]+$", max_length=16)
    choice: PhrasePosition | None = None
    omit: bool = False
    fragment: int | None = Field(default=None, ge=-1, le=2)
    fragment_indices: list[Annotated[int, Field(ge=0, le=5)]] | None = Field(
        default=None, min_length=1, max_length=6
    )


PhraseChoices = Annotated[list[PhraseChoice], Field(max_length=1920)]


def review_points(phrase):
    points = []
    for note in phrase["notes"]:
        review = note.get("review")
        if "review" not in note and note.get("pitch_disagreement"):
            review = {
                "reasons": ["pitch"],
                "alternatives": [
                    position(c) for c in note.get("alternatives", []) if c["midi"] != note["midi"]
                ][:2],
            }
        if review is not None:
            points.append(
                {
                    **review,
                    "observation_id": note["observation_id"],
                    "onset_us": note["onset_us"],
                    "offset_us": note["offset_us"],
                    "selected": position(note),
                }
            )
    for note in phrase["excluded"]:
        alternatives = [position(c) for c in note.get("alternatives", [])]
        if note["reason"] == "unknown" or alternatives:
            point = {
                "observation_id": note["observation_id"],
                "onset_us": note["onset_us"],
                "offset_us": note["offset_us"],
                "selected": None,
                "reasons": ["missing"],
                "alternatives": alternatives,
            }
            if alternatives:
                point["recovery"] = {
                    k: note[k]
                    for k in (
                        "observation_id",
                        "onset_us",
                        "offset_us",
                        "source_event_id",
                        "attack_group",
                        "visual",
                        "model_evidence",
                        "attack_evidence",
                    )
                    if k in note
                }
            points.append(point)
    return sorted(points, key=lambda p: p["onset_us"])


def position(note):
    return {key: note[key] for key in ("midi", "string", "fret")}


def reviewed_notes(notes, points, choices, omitted=()):
    alternatives = {p["observation_id"]: p["alternatives"] for p in points}
    edits = {choice.observation_id: position(choice.model_dump()) for choice in choices}
    if len(edits) != len(choices) or any(
        value not in alternatives.get(key, ()) for key, value in edits.items()
    ):
        raise ValueError("Вариант больше не доступен. Постройте предпросмотр заново.")
    omitted_ids = set(omitted)
    if omitted_ids & edits.keys() or not omitted_ids <= {
        point["observation_id"] for point in points if point["selected"] is not None
    }:
        raise ValueError("Исключить можно только выбранную спорную ноту")
    result = [
        {**note, **edits.get(note["observation_id"], {})}
        for note in notes
        if note["observation_id"] not in omitted_ids
    ]
    existing = {note["observation_id"] for note in notes}
    for point in points:
        identity = point["observation_id"]
        if identity not in existing and identity in edits:
            result.append({**point["recovery"], **edits[identity]})
    result.sort(key=lambda note: note["onset_us"])
    moved = {p["observation_id"] for p in points if p.get("fragment")} & edits.keys()
    if moved:
        # Two disjoint groups (or a recovered note and a group) can choose
        # the same previously free string. Validate their combined preview.
        held, moved_until = {}, {}
        for note in result:
            string = note["string"]
            changed = note["observation_id"] in moved
            busy = held if changed else moved_until
            if busy.get(string, -1) > note["onset_us"]:
                raise ValueError("Струна уже занята другой нотой. Измените выбор во фрагменте.")
            end = max(note["offset_us"], note["onset_us"] + 1)
            held[string] = max(end, held.get(string, -1))
            if changed:
                moved_until[string] = end
    return result


def review_state(saved=None):
    if saved is None:
        return {"choices": [], "reviewed": []}
    return {
        "choices": [PhraseChoice.model_validate(choice).model_dump() for choice in saved["choices"]],
        "reviewed": list(saved["reviewed"]),
        **({"omitted": list(saved["omitted"])} if saved.get("omitted") else {}),
        **(
            {"fragment_decisions": dict(saved["fragment_decisions"])}
            if saved.get("fragment_decisions")
            else {}
        ),
    }


def fragment_points(phrase):
    """Extra allowed positions, kept separate from the mandatory single-note queue."""
    for fragment in phrase.get("fragments", []):
        for i, original in enumerate(fragment["original"]):
            yield {
                "observation_id": original["observation_id"],
                "selected": position(original),
                "fragment": True,
                "alternatives": [route["positions"][i] for route in fragment["routes"]],
            }


def change_fragment(phrase, saved, decision):
    key = decision.observation_id
    group = next((g for g in phrase.get("fragments", []) if g["observation_id"] == key), None)
    action = decision.fragment
    if not group or decision.choice or decision.omit or action > len(group["routes"]):
        raise ValueError("Вариант фрагмента недоступен")
    subset = decision.fragment_indices
    if subset is not None and (
        action <= 0 or max(subset) >= len(group["original"]) or len(set(subset)) != len(subset)
    ):
        raise ValueError("Проверьте выбранные ноты фрагмента")
    updated = review_state(saved)
    decisions = updated.setdefault("fragment_decisions", {})
    ids = {n["observation_id"] for n in group["original"]}
    if ids.intersection(updated["reviewed"] + updated.get("omitted", [])):
        raise ValueError("В этом месте есть ручная правка")
    if action == -1:
        if key not in decisions:
            raise ValueError("Нет решения для отмены")
        del decisions[key]
        updated["choices"] = [c for c in updated["choices"] if c["observation_id"] not in ids]
        if not decisions:
            del updated["fragment_decisions"]
        return updated
    if key in decisions or any(c["observation_id"] in ids for c in updated["choices"]):
        raise ValueError("Сначала отмените решение по фрагменту")
    decisions[key] = action
    if action:
        route = group["routes"][action - 1]
        for i, (n, p) in enumerate(zip(group["original"], route["positions"], strict=True)):
            if subset is not None and i not in subset:
                continue
            if n["midi"] != p["midi"]:
                raise ValueError("Изменение высоты во фрагменте недопустимо")
            updated["choices"].append({"observation_id": n["observation_id"], **p})
    return updated


def apply_decision(phrase, saved, decision):
    if decision.fragment is not None:
        return change_fragment(phrase, saved, decision)
    if decision.fragment_indices is not None:
        raise ValueError("Сначала выберите фрагмент")
    points = review_points(phrase)
    key = decision.observation_id
    point = next((point for point in points if point["observation_id"] == key), None)
    if point is None:
        raise ValueError("Выберите спорное место из сохранённого анализа")
    updated = review_state(saved)
    choices = [choice for choice in updated["choices"] if choice["observation_id"] != key]
    omitted = set(updated.get("omitted", ())) - {key}
    if decision.omit:
        if decision.choice is not None or point["selected"] is None:
            raise ValueError("Исключить можно только выбранную спорную ноту")
        omitted.add(key)
    if decision.choice is not None:
        choice = decision.choice.model_dump()
        if choice not in point["alternatives"]:
            raise ValueError("Вариант больше не доступен. Постройте предпросмотр заново.")
        choices.append({"observation_id": key, **choice})
    reviewed = set(updated["reviewed"])
    reviewed.add(key)
    order = {p["observation_id"]: i for i, p in enumerate(points)}
    choices.sort(key=lambda c: order.get(c["observation_id"], len(order)))
    return {
        "choices": choices,
        **(
            {"fragment_decisions": updated["fragment_decisions"]} if updated.get("fragment_decisions") else {}
        ),
        "reviewed": [p["observation_id"] for p in points if p["observation_id"] in reviewed],
        **(
            {"omitted": [p["observation_id"] for p in points if p["observation_id"] in omitted]}
            if omitted
            else {}
        ),
    }


def chosen_notes(phrase, saved):
    saved = review_state(saved)
    choices = [PhraseChoice.model_validate(choice) for choice in saved["choices"]]
    return reviewed_notes(
        phrase["notes"], [*review_points(phrase), *fragment_points(phrase)], choices, saved.get("omitted", ())
    )
