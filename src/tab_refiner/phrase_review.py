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
        if note["reason"] == "unknown":
            points.append(
                {
                    "observation_id": note["observation_id"],
                    "onset_us": note["onset_us"],
                    "offset_us": note["offset_us"],
                    "selected": None,
                    "reasons": ["missing"],
                    "alternatives": [],
                }
            )
    return sorted(points, key=lambda p: p["onset_us"])


def position(note):
    return {key: note[key] for key in ("midi", "string", "fret")}


def reviewed_notes(notes, points, choices):
    alternatives = {p["observation_id"]: p["alternatives"] for p in points}
    edits = {choice.observation_id: position(choice.model_dump()) for choice in choices}
    if len(edits) != len(choices) or any(
        value not in alternatives.get(key, ()) for key, value in edits.items()
    ):
        raise ValueError("Вариант больше не доступен. Постройте предпросмотр заново.")
    return [{**note, **edits.get(note["observation_id"], {})} for note in notes]


def review_state(saved=None):
    if saved is None:
        return {"choices": [], "reviewed": []}
    return {
        "choices": [PhraseChoice.model_validate(choice).model_dump() for choice in saved["choices"]],
        "reviewed": list(saved["reviewed"]),
    }


def apply_decision(phrase, saved, decision):
    points = review_points(phrase)
    key = decision.observation_id
    point = next((point for point in points if point["observation_id"] == key), None)
    if point is None:
        raise ValueError("Выберите спорное место из сохранённого анализа")
    updated = review_state(saved)
    choices = [choice for choice in updated["choices"] if choice["observation_id"] != key]
    if decision.choice is not None:
        choice = decision.choice.model_dump()
        if choice not in point["alternatives"]:
            raise ValueError("Вариант больше не доступен. Постройте предпросмотр заново.")
        choices.append({"observation_id": key, **choice})
    reviewed = set(updated["reviewed"])
    reviewed.add(key)
    order = {p["observation_id"]: i for i, p in enumerate(points)}
    choices.sort(key=lambda c: order[c["observation_id"]])
    return {
        "choices": choices,
        "reviewed": [p["observation_id"] for p in points if p["observation_id"] in reviewed],
    }


def chosen_notes(phrase, saved):
    choices = [PhraseChoice.model_validate(choice) for choice in review_state(saved)["choices"]]
    return reviewed_notes(phrase["notes"], review_points(phrase), choices)
