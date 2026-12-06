"""Paired development regression on the five local clips; never edit source projects.

Reuse the stage3 limited, open-neck geometry deliberately: it must not be
extrapolated into the hand. No real string/contact or timing-accuracy claim.
"""

import argparse
import hashlib
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from threading import Event
from uuid import uuid4

from tab_refiner.analysis import run_analysis
from tab_refiner.audio import AudioConfig
from tab_refiner.fusion import AnalysisConfig, motion_experiment, save_hand_range
from tab_refiner.gp import ROOT, import_gp
from tab_refiner.project import Projects
from tab_refiner.vision import Calibration, TrackingConfig, fit_geometry, run_tracking, save_calibration


def save_job(store, state, result, kind):
    store.put_job(
        state["id"],
        {
            "id": result["id"],
            "kind": kind,
            "analysis_id" if kind == "analysis" else "tracking_id": result["id"],
            "asset_id": result["asset_id"],
            "status": "completed",
            "created_at": result["created_at"],
            "project_revision": state["revision"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--annotations", type=Path, help="Viewed, locally saved expanded source-frame marks")
    args = parser.parse_args()
    store = Projects(ROOT / ".local/projects")
    marks = json.loads(args.annotations.read_text(encoding="utf8")) if args.annotations else None
    prior_path = (
        ROOT
        / "artifacts/stage4"
        / ("real-expanded-fusion-report.json" if marks else "real-fusion-report.json")
    )
    prior = (
        {c["name"]: c for c in json.loads(prior_path.read_text(encoding="utf8"))["cases"]}
        if args.reuse_existing and prior_path.exists()
        else {}
    )
    geometry = json.loads((ROOT / "docs/reports/stage3-real-vision.json").read_text(encoding="utf8"))
    cases = []
    for item in geometry["cases"]:
        name = item["name"]
        started = time.perf_counter()
        source_state = store.get(item["project_id"])
        original_score = source_state["score"]["score_json"]
        if name in prior:
            state = store.get(prior[name]["project_id"])
            if state["revision"] != 2 or state["score"]["score_json"] != original_score:
                raise ValueError("Тестовый проект изменён; создайте новый прогон")
        else:
            gp = (store.directory(source_state["id"]) / "original.gp").read_bytes()
            state = store.create(
                import_gp(gp), gp, f"{'Рука' if marks else 'Объединение'} · {name}", "draft.gp"
            )
            assets = deepcopy(source_state["assets"])
            for asset in assets:
                src = store.directory(source_state["id"]) / "assets" / asset["id"]
                dst = store.directory(state["id"]) / "assets" / asset["id"]
                for path in src.rglob("*"):
                    if path.is_file() and path.suffix != ".tmp":
                        target = dst / path.relative_to(src)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.link(path, target)  # immutable media/cache, new project owns only its history

            def attach(s, assets=assets, source_state=source_state, name=name):
                s.update(
                    assets=assets,
                    range=source_state["range"],
                    vision=deepcopy(source_state["vision"]) if marks is None else {"calibrations": []},
                )
                if marks:
                    item = marks["cases"][name]
                    calibration = Calibration(
                        asset_id=assets[0]["id"],
                        track=s["selected_track"],
                        source_pts_us=item["pts"],
                        string_count=len(s["score"]["tracks"][s["selected_track"]]["tuning"]),
                        frets=[
                            {
                                "fret": f,
                                "first": {"x": x / 1920, "y": y / 1080},
                                "last": {"x": u / 1920, "y": w / 1080},
                                "role": r,
                            }
                            for f, x, y, u, w, r in item["lines"]
                        ],
                    )
                    geometry = fit_geometry(
                        calibration, assets[0]["width"], assets[0]["height"], s["fret_count"]
                    )
                    if not geometry["valid"]:
                        raise ValueError("Новая разметка не прошла независимый контроль")
                    return save_calibration(s, calibration.model_dump())
                return s

            state = store.change(
                state["id"],
                0,
                str(uuid4()),
                {"kind": "fixture"},
                attach,
                "Developer fixture",
            )
            asset = state["assets"][0]
            # Provisional broad bands from the viewed source-frame samples,
            # not labels inferred from correct GP. They exceed the old ROI.
            lo, hi = marks["cases"][name]["range"] if marks else ((3, 11) if "bass" in name else (6, 17))
            payload = {
                "asset_id": asset["id"],
                "track": state["selected_track"],
                "start_pts_us": 0,
                "end_pts_us": asset["duration_us"],
                "min_fret": lo,
                "max_fret": hi,
            }
            state = store.change(
                state["id"],
                1,
                str(uuid4()),
                {"kind": "hand_range", "payload": payload},
                lambda s, payload=payload: save_hand_range(s, payload),
                "Provisional developer range",
            )
        asset = state["assets"][0]
        end = state["range"]["end_us"]
        tracking = run_tracking(
            store, state, asset["id"], TrackingConfig(), 0, end, str(uuid4()), Event(), lambda *a: None
        )
        save_job(store, state, tracking, "vision")
        baseline = run_analysis(
            store, state, asset["id"], AudioConfig(), 0, end, str(uuid4()), Event(), lambda *a: None
        )
        save_job(store, state, baseline, "analysis")
        fused = run_analysis(
            store,
            state,
            asset["id"],
            AnalysisConfig(fusion="manual", tracking_id=tracking["id"]),
            0,
            end,
            str(uuid4()),
            Event(),
            lambda *a: None,
        )
        save_job(store, state, fused, "analysis")
        assert fused["features"]["cache_key"] == baseline["features"]["cache_key"]
        assert fused["matches"] == baseline["matches"]

        def pitches(result):
            return [
                {k: p[k] for k in ("event_id", "target_midi", "pitch_status", "actionable")}
                for p in result["proposals"]
                if p["kind"] == "pitch"
            ]

        assert pitches(fused) == pitches(baseline)
        assert store.get(source_state["id"])["score"]["score_json"] == original_score
        assert store.get(state["id"])["score"]["score_json"] == original_score
        motion = motion_experiment(store.directory(state["id"]), state, tracking["id"], Event())
        folder = ROOT / "artifacts/stage4"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}-motion.json").write_text(json.dumps(motion, ensure_ascii=False), encoding="utf8")
        case = {
            "name": name,
            "project_id": state["id"],
            "tracking_id": tracking["id"],
            "baseline_id": baseline["id"],
            "fusion_id": fused["id"],
            "fusion_algorithm": fused["fusion"]["algorithm"],
            "source_sha256": asset["source_sha256"],
            "geometry_sha256": hashlib.sha256(
                json.dumps(state["vision"]["calibrations"], sort_keys=True).encode()
            ).hexdigest(),
            "audio_cache_key": baseline["features"]["cache_key"],
            "tracking_summary": tracking["summary"],
            "hand_ranges": [
                {k: v[k] for k in ("start_pts_us", "end_pts_us", "min_fret", "max_fret")}
                for v in state["vision"]["hand_ranges"]
            ],
            "matched": len(fused["matches"]),
            "visual_segments": fused["fusion"]["visual_segments"],
            "pitch_proposals": len(pitches(fused)),
            "actionable_pitch": sum(p["actionable"] for p in pitches(fused)),
            "strong_audio_pitch": sum(p["pitch_status"] == "strong_audio" for p in pitches(fused)),
            "same_pitch_outputs": True,
            "same_audio_features": True,
            "scores_unchanged": True,
            "visual_disabled_reasons": sorted({s["visual"]["reason"] for s in fused["fusion"]["segments"]}),
            "motion_frames": len(motion["frames"]),
            "motion_detected": sum(f["status"] != "unknown" for f in motion["frames"]),
            "motion_promoted": False,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        cases.append(case)
        print(name, case["matched"], case["visual_segments"], case["motion_detected"], flush=True)
        report = {
            "scope": "Five user clips, paired development regression. "
            + (
                "New initial manual calibration spans the hand area; provisional labels, not independent accuracy truth."
                if marks
                else "Old stage3 geometry deliberately retained; it covers open neck outside the hand."
            ),
            "manual_annotations": "Provisional broad whole-clip bands from three viewed frames, not independently verified hand/contact trajectories; no real accuracy or time-saving claim.",
            "release_decision": "No independent real accuracy/time-saving acceptance. Default stays audio+draft; manual fusion opt-in, automatic motion never used for proposals.",
            "cases": cases,
        }
        prior_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (ROOT / "docs/reports/stage4-real-fusion.json").write_bytes(prior_path.read_bytes())


if __name__ == "__main__":
    main()
