"""Paired ablation on unchanged stage2 PCM/drafts, with latent synthetic fingerings."""

import json
from copy import deepcopy
from threading import Event

import numpy as np

from benchmarks.audio_baseline import synthesize, synthetic_state
from tab_refiner.alignment import compare_draft, draft_groups, fingerings
from tab_refiner.audio import AudioConfig, extract_features
from tab_refiner.fusion import ALGORITHM, AnalysisConfig, combine, foreground_range
from tab_refiner.gp import ROOT


def main():
    protocol = json.loads((ROOT / "benchmarks/protocol-stage4.json").read_text(encoding="utf8"))
    audio_protocol = json.loads((ROOT / "benchmarks/protocol-stage2.json").read_text(encoding="utf8"))
    rng, finger_rng = (
        np.random.default_rng(audio_protocol["seed"]),
        np.random.default_rng(protocol["fingering_seed"]),
    )
    records = []
    for condition, count in audio_protocol["conditions"].items():
        totals = {
            mode: {
                "matched": 0,
                "fingering_correct": 0,
                "pitch_correct": 0,
                "pitch_proposals": 0,
                "strong_pitch_errors": 0,
                "strong_fingering_errors": 0,
                "visual_segments": 0,
            }
            for mode in protocol["paired_modes"]
        }
        for clip in range(count):
            samples, notes = synthesize(rng, condition, audio_protocol["notes_per_clip"])
            state, _ = synthetic_state(notes, rng)
            duration = round(len(samples) / 44100 * 1e6)
            config = AudioConfig(profile="mix" if condition == "mix" else "mono-clean")
            features = extract_features(
                samples, config, expected_midis=[e["base_midi"] for e in state["score"]["events"]]
            )
            base = compare_draft(state, features, config, 0, duration, Event())
            groups = {g["id"]: g for g in draft_groups(state, 0, duration, "order")}
            truth, marks = {}, []
            for i, note in enumerate(notes):
                options = [
                    (s, note["midi"] - m)
                    for s, m in enumerate(state["score"]["tracks"][0]["tuning"], 1)
                    if 0 <= note["midi"] - m <= 24
                ]
                string, fret = options[int(finger_rng.integers(len(options)))]
                truth[f"event-{i}"] = (string, fret, note["midi"])
                start = 0 if i == 0 else (notes[i - 1]["offset_us"] + note["onset_us"]) // 2
                end = duration if i == len(notes) - 1 else (note["offset_us"] + notes[i + 1]["onset_us"]) // 2
                marks.append(
                    {
                        "id": f"mark-{i}",
                        "asset_id": "video",
                        "track": 0,
                        "start_pts_us": start,
                        "end_pts_us": end,
                        "min_fret": max(0, fret - 1),
                        "max_fret": min(24, fret + 2),
                    }
                )
            state["assets"] = [
                {
                    "id": "video",
                    "status": "ready",
                    "has_video": True,
                    "scale": 1.0,
                    "offset_us": 0,
                    "duration_us": duration,
                }
            ]
            state["vision"] = {"hand_ranges": marks}
            tracking = {
                "id": "benchmark",
                "asset_id": "video",
                "calibrations": [{"id": "key", "frets": [{"fret": f, "role": "fit"} for f in (0, 24)]}],
                "frames": [
                    {
                        "time_us": 0,
                        "valid_until_us": duration,
                        "valid": True,
                        "matrix": np.eye(3).tolist(),
                        "calibration_id": "key",
                    }
                ],
            }
            for mode in protocol["paired_modes"]:
                result, current = deepcopy(base), deepcopy(state)
                totals[mode]["matched"] += len(base["matches"])
                if mode == "missing_range":
                    current["vision"]["hand_ranges"] = []
                if mode == "wrong_manual_range":
                    for mark in current["vision"]["hand_ranges"]:
                        mark["min_fret"], mark["max_fret"] = (0, 3) if mark["min_fret"] > 6 else (17, 21)
                if mode != "audio_draft":
                    fusion = combine(
                        current,
                        features,
                        result,
                        AnalysisConfig(profile=config.profile),
                        tracking,
                        Event(),
                        0,
                        duration,
                    )
                    totals[mode]["visual_segments"] += fusion["visual_segments"]
                    predicted = (
                        {
                            s["event_id"]: s["candidates"][step["candidate_index"]]
                            for s, step in zip(fusion["segments"], fusion["paths"][0]["steps"])
                        }
                        if fusion["paths"]
                        else {}
                    )
                else:
                    predicted = {
                        m["event_id"]: (fingerings(round(m["midi"]), groups[m["event_id"]], state) or [{}])[0]
                        for m in base["matches"]
                    }
                for event_id, c in predicted.items():
                    totals[mode]["fingering_correct"] += (
                        c.get("string"),
                        c.get("fret"),
                        c.get("midi"),
                    ) == truth[event_id]
                for p in result["proposals"]:
                    if p["kind"] != "pitch" or not p["actionable"]:
                        continue
                    correct = p["target_midi"] == truth[p["event_id"]][2]
                    totals[mode]["pitch_proposals"] += 1
                    totals[mode]["pitch_correct"] += correct
                    totals[mode]["strong_pitch_errors"] += p["pitch_status"] == "strong_audio" and not correct
            print(f"{condition} {clip + 1}/{count}", flush=True)
        for total in totals.values():
            total["rank1_accuracy"] = total["fingering_correct"] / max(1, total["matched"])
        records.append({"condition": condition, "modes": totals})
    background = np.full((96, 512), 50, np.uint8)
    moved = background.copy()
    moved[10:85, 220:300] = 220
    motion = {
        "moving_patch": foreground_range(background, moved, 0, 24),
        "static_hand": foreground_range(moved, moved, 0, 24),
        "uniform_exposure": foreground_range(background, background + 40, 0, 24),
    }
    report = {
        "algorithm": ALGORITHM,
        "protocol": protocol,
        "evaluation_status": "Development/regression; synthetic oracle ranges, not real hand accuracy or independent acceptance",
        "conditions": records,
        "motion_experiment": motion,
        "automatic_promoted": False,
        "default_mode": "audio_draft",
    }
    output = ROOT / "docs/reports/stage4-synthetic-fusion.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(output)


if __name__ == "__main__":
    main()
