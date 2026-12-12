"""Paired image-to-fingering development ablation conditional on a known pitch.

Rendered colour patches are not real hands. No reference labels enter detection.
An intentionally wrong coloured patch exposes false regional evidence.
"""

import json
from threading import Event

import numpy as np

from tab_refiner.automatic_hand import ALGORITHM, TemporalHand, detect_hand
from tab_refiner.fusion import candidate_states, search_paths
from tab_refiner.gp import ROOT
from tab_refiner.vision import fret_x


def patch(fret, colour=(100, 145, 200), occluded=False):
    image = np.full((96, 512, 3), (30, 35, 40), np.uint8)
    lo, hi = (
        round(float(fret_x(max(0, fret - 1))) / float(fret_x(24)) * 511),
        round(float(fret_x(min(24, fret + 1))) / float(fret_x(24)) * 511),
    )
    if not occluded:
        image[4:92, lo : hi + 1] = colour
    return image


def main():
    totals = {
        name: {"cases": 0, "correct": 0, "visible": 0}
        for name in (
            "audio_draft",
            "path_without_video",
            "automatic_visible",
            "automatic_occluded",
            "wrong_colour_region",
            "correct_draft_conflicting_region",
        )
    }
    records = []
    for strings, tuning in [(6, [64, 59, 55, 50, 45, 40]), (4, [43, 38, 33, 28])]:
        for capo in (0, 2):
            for midi in range(min(tuning) + capo + 12, max(tuning) + capo + 13, 2):
                pairs = [(s, midi - m - capo) for s, m in enumerate(tuning, 1) if 0 <= midi - m - capo <= 24]
                if len(pairs) < 2:
                    continue
                truth = next(((s, f) for s, f in reversed(pairs) if 4 <= f + capo <= 21 and f > 0), None)
                if truth is None or truth == pairs[0]:
                    continue
                original = pairs[0]
                member = {"base_midi": midi, "string": original[0], "fret": original[1], "locked_fields": []}
                group = {**member, "members": [member]}
                state = {
                    "selected_track": 0,
                    "fret_count": 24,
                    "score": {"tracks": [{"index": 0, "tuning": tuning, "capo": capo}]},
                }
                obs = {"midi": float(midi), "periodicity": 0.99, "alternatives": []}
                row = {"strings": strings, "capo": capo, "midi": midi, "truth": truth, "predictions": {}}
                for mode, total in totals.items():
                    visual = {"weight": 0.0}
                    if mode.startswith("automatic") or mode in (
                        "wrong_colour_region",
                        "correct_draft_conflicting_region",
                    ):
                        drawn = truth[1] + capo if mode.startswith("automatic") else original[1] + capo
                        estimate = detect_hand(
                            patch(drawn, occluded=mode == "automatic_occluded"),
                            0,
                            24,
                            np.linspace(0, 1, strings),
                        )
                        temporal = TemporalHand()
                        for i in range(3):
                            visual = temporal.update(
                                estimate,
                                {
                                    "source_pts_us": i * 66667,
                                    "time_us": i * 66667,
                                    "valid_until_us": (i + 1) * 66667,
                                    "calibration_id": "key",
                                    "valid": True,
                                    "matrix": np.eye(3).tolist(),
                                },
                            )
                    mode_group = (
                        group
                        if mode != "correct_draft_conflicting_region"
                        else {
                            **group,
                            "string": truth[0],
                            "fret": truth[1],
                            "members": [{**member, "string": truth[0], "fret": truth[1]}],
                        }
                    )
                    candidates = candidate_states(state, mode_group, obs, visual)
                    choice = next(c for c in candidates if c["kind"] == "note")
                    if mode != "audio_draft":
                        paths = search_paths([{"onset_us": 0, "candidates": candidates}], Event())
                        choice = candidates[paths[0]["steps"][0]["candidate_index"]]
                    predicted = (choice.get("string"), choice.get("fret"))
                    total["cases"] += 1
                    total["correct"] += predicted == truth
                    total["visible"] += visual["weight"] > 0
                    row["predictions"][mode] = predicted
                records.append(row)
    report = {
        "algorithm": ALGORITHM,
        "scope": "Fixed development renderings, known pitch and synthetic hand-like colour patches. Only deliberately wrong ambiguous draft pairs are selected. Conditional fingering accuracy only; not biological detection, DSP accuracy or independent acceptance. The conflicting-region counterfactual starts from the correct draft pair.",
        "totals": totals,
        "cases": records,
        "contact_confirmed": 0,
        "warning": "Wrong-colour-region control can mislead the ranking. No strong automatic fingering authority; default audio+draft.",
    }
    (ROOT / "docs/reports/stage6.11-synthetic-automatic-hand.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
