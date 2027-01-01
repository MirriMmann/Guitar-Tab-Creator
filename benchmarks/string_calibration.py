"""Optional player-confirmed calibration takes for the private #20 replay."""

import json
from threading import Event
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from benchmarks.atlas.string_tone import RATE, measure
from benchmarks.recording_evaluation import BoundFile
from tab_refiner.audio import decode_pcm
from tab_refiner.domain import StrictModel


class Setup(StrictModel):
    instrument: str = Field(min_length=1)
    technique: Literal["pick", "finger"]
    tuning: list[Annotated[int, Field(ge=0, le=103)]] = Field(min_length=4, max_length=6)
    capo: int = Field(ge=0, le=24)


class Target(StrictModel):
    setup: Setup
    session: str = Field(min_length=1)


class Mark(StrictModel):
    string: int = Field(ge=1, le=6)
    fret: int = Field(ge=0, le=24)
    onset_us: int = Field(ge=0)
    end_us: int = Field(le=120000000, gt=0)


class Take(Target):
    provenance: Literal["player_confirmed"]
    source: BoundFile
    notes: list[Mark] = Field(min_length=1, max_length=256)


class Manifest(StrictModel):
    targets: dict[str, Target]
    takes: list[Take]


def build_profile(pcm, setup, marks):
    result = {}
    last = 0
    for n in marks:
        pos = n.string, n.fret
        if (
            pos in result
            or n.onset_us < last
            or n.end_us <= n.onset_us
            or n.string > len(setup.tuning)
            or n.fret + setup.capo > 24
        ):
            raise ValueError("Invalid, overlapping or duplicate player mark")
        midi = setup.tuning[n.string - 1] + setup.capo + n.fret
        a, b = [round(t * RATE / 1e6) for t in (n.onset_us, n.end_us)]
        if b > len(pcm):
            raise ValueError("Mark beyond calibration take")
        tone, reason = measure(pcm[a:b], midi)
        if reason:
            raise ValueError(f"Unusable calibration mark: {reason}")
        result[pos] = tone
        last = n.end_us
    return result


def load_profiles(data, cases, previews, media):
    manifest = Manifest.model_validate(data)
    evaluation = {case["video"]["sha256"] for case in cases.values()}
    sessions = {target.session for target in manifest.targets.values()}
    profiles = []
    used = set()
    for take in manifest.takes:
        if take.session in sessions or take.source.sha256 in evaluation:
            raise ValueError("Calibration and scoring must use separate sessions and sources")
        if take.source.sha256 in used:
            raise ValueError("Repeated calibration source")
        used.add(take.source.sha256)
        if any(existing == take.setup for existing, _ in profiles):
            raise ValueError("Use a single calibration session per setup")
        path = take.source.checked_path(media)
        pcm = decode_pcm(path, 1, Event(), duration_seconds=max(n.end_us for n in take.notes) / 1e6)
        profiles.append((take.setup, build_profile(np.ravel(pcm), take.setup, take.notes)))
    by_target = {}
    for name, target in manifest.targets.items():
        if name not in cases or not name.replace("-", "").isalnum():
            raise ValueError("Unknown calibration target")
        track = json.loads((previews / name / "data.json").read_text(encoding="utf8"))["track"]
        if target.setup.tuning != track["tuning"] or target.setup.capo != track["capo"]:
            raise ValueError("Target tuning or capo does not match preview")
        for setup, profile in profiles:
            if setup == target.setup:
                by_target[name] = profile
    return by_target
