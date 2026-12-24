"""Musical/time contracts, independent of media libraries and UI."""

from fractions import Fraction
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Rational(StrictModel):
    num: int
    den: int = Field(ge=1, le=1_000_000)

    def value(self) -> Fraction:
        return Fraction(self.num, self.den)


class Anchor(StrictModel):
    beat: Rational
    time_us: int = Field(ge=0)


class BendPoint(StrictModel):
    position: float = Field(ge=0, le=1)
    cents: float = Field(ge=-1200, le=1200)


class NotePatch(StrictModel):
    string: int | None = Field(default=None, ge=1, le=6)
    fret: int | None = Field(default=None, ge=0, le=36)
    duration: Literal[1, 2, 4, 8, 16, 32, 64] | None = None
    dots: int | None = Field(default=None, ge=0, le=2)
    bend_points: list[BendPoint] | None = Field(default=None, max_length=64)
    slide_out: Literal[0, 1, 2] | None = None
    tie: bool | None = None
    hammer: bool | None = None
    vibrato: Literal[0, 1, 2] | None = None
    palm_mute: bool | None = None
    onset_us: int | None = Field(default=None, ge=0)
    offset_us: int | None = Field(default=None, ge=0)
    locked_fields: list[Literal["pitch", "string", "fret", "time", "technique"]] | None = None

    @model_validator(mode="after")
    def validate_curve(self):
        if self.bend_points:
            if any(b.position <= a.position for a, b in zip(self.bend_points, self.bend_points[1:])):
                raise ValueError("Позиции точек бенда должны строго возрастать")
            if self.bend_points[0].position != 0 or self.bend_points[-1].position != 1:
                raise ValueError("Кривая бенда должна начинаться в 0 и заканчиваться в 1")
        if self.onset_us is not None and self.offset_us is not None and self.offset_us <= self.onset_us:
            raise ValueError("Конец ноты должен быть позже начала")
        return self


def rational_value(value: dict) -> float:
    return float(Fraction(value["num"], value["den"]))


def validate_anchors(anchors: list[dict]) -> list[dict]:
    parsed = [Anchor.model_validate(a) for a in anchors]
    parsed.sort(key=lambda a: a.beat.value())
    for a, b in pairwise(parsed):
        if b.beat.value() <= a.beat.value() or b.time_us <= a.time_us:
            raise ValueError(
                f"Точки синхронизации противоречат друг другу: доля {a.beat.value()} "
                f"({a.time_us / 1e6:.3f} с) и доля {b.beat.value()} ({b.time_us / 1e6:.3f} с)"
            )
    return [a.model_dump() for a in parsed]


def automatic_sync_clock(state):
    """Only clocks with known automatic provenance may be rebuilt silently."""
    anchors = state["anchors"]
    if not anchors or state.get("manual_sync_override", False):
        return False
    if "automatic_anchors" in state:
        return state["automatic_anchors"] == anchors
    if state.get("recording_publication") and not any(
        review.get("status") == "accepted" and review.get("accepted_patch") in anchors
        for review in state.get("reviews", {}).values()
    ):
        return True
    selected = {
        state["event_ids"][e["address"]]
        for e in state["score"]["events"]
        if e["track"] == state["selected_track"]
    }
    return any(
        review.get("status") == "accepted"
        and review.get("event_id") in selected
        and review.get("accepted_patch", {}).get("anchors") == anchors
        for review in state.get("reviews", {}).values()
    )


def score_time_us(beat: float, tempo: list[dict]) -> int:
    total, previous, bpm = 0.0, 0.0, float(tempo[0]["bpm"] if tempo else 120)
    for point in tempo:
        position = float(point["beat"])
        if position > beat:
            break
        total += (position - previous) * 60_000_000 / bpm
        previous, bpm = position, float(point["bpm"])
    return round(total + (beat - previous) * 60_000_000 / bpm)


def beat_to_time_us(beat: float, anchors: list[dict], tempo: list[dict]) -> int:
    if not anchors:
        return score_time_us(beat, tempo)
    if len(anchors) == 1:
        a = anchors[0]
        return a["time_us"] + score_time_us(beat, tempo) - score_time_us(rational_value(a["beat"]), tempo)
    pairs = list(pairwise(anchors))
    left, right = pairs[-1]
    for a, b in pairs:
        if beat <= rational_value(b["beat"]):
            left, right = a, b
            break
    b0, b1 = rational_value(left["beat"]), rational_value(right["beat"])
    return round(left["time_us"] + (beat - b0) * (right["time_us"] - left["time_us"]) / (b1 - b0))


def events_with_time(state: dict) -> list[dict]:
    result = []
    for event in state["score"]["events"]:
        event = dict(event)
        event_id = state["event_ids"][event["address"]]
        beat = rational_value(event["beat_position"])
        duration = rational_value(event["duration_beats"])
        override = state["timing"].get(event_id, {})
        event.update(
            id=event_id,
            source_address=state.get("event_origins", {}).get(event_id, event["address"]),
            onset_us=override.get(
                "onset_us", beat_to_time_us(beat, state["anchors"], state["score"]["tempo"])
            ),
            offset_us=override.get(
                "offset_us", beat_to_time_us(beat + duration, state["anchors"], state["score"]["tempo"])
            ),
            locked_fields=state["locks"].get(event_id, []),
        )
        for field in ("slide_target", "tie_origin", "tie_destination"):
            event[field] = state["event_ids"].get(event[field])
        result.append(event)
    return result
