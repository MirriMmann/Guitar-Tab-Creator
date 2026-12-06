"""Reproducible development checks using explicit, locally saved source-frame marks."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from threading import Event
from uuid import uuid4

import cv2
import numpy as np

from tab_refiner.gp import ROOT, import_gp
from tab_refiner.media import source_frame
from tab_refiner.project import Projects
from tab_refiner.vision import Calibration, TrackingConfig, fit_geometry, grid, run_tracking, save_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--projects", type=Path, default=ROOT / "artifacts/stage3/real-projects")
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    store = Projects(args.projects)
    annotations = json.loads(args.annotations.read_text(encoding="utf8"))
    pairs = {
        c["name"]: c
        for c in json.loads((ROOT / "artifacts/stage2/real-audio-report.json").read_text(encoding="utf8"))[
            "cases"
        ]
    }
    prior_path = ROOT / "artifacts/stage3/real-vision-report.json"
    prior = (
        {c["name"]: c for c in json.loads(prior_path.read_text(encoding="utf8"))["cases"]}
        if args.reuse_existing and prior_path.exists()
        else {}
    )
    cases = []
    for item in annotations["cases"]:
        started = time.perf_counter()
        name = item["name"]
        meta = json.loads((ROOT / "artifacts/stage1/real-media" / name / "metadata.json").read_text())
        original = ROOT / "real-test/video-test" / (name + ".mp4")
        gp_path = ROOT / ".local/projects" / pairs[name]["project_id"] / "original.gp"
        gp = gp_path.read_bytes()
        if name in prior:
            state = store.get(prior[name]["project_id"])
            if state["revision"] != 2:
                raise ValueError("Тестовый проект изменён; используйте новый проект")
            asset = state["assets"][0]
        else:
            state = store.create(import_gp(gp), gp, f"Гриф · {name}", gp_path.name)
            asset_id = str(uuid4())
            folder = store.directory(state["id"]) / "assets" / asset_id
            folder.mkdir()
            shutil.copyfile(original, folder / "source.mp4")
            for filename in ("audio.wav", "preview.mp4"):
                shutil.copyfile(ROOT / "artifacts/stage1/real-media" / name / filename, folder / filename)
            asset = {
                **meta,
                "id": asset_id,
                "name": original.name,
                "source_file": "source.mp4",
                "status": "ready",
            }
            state = store.change(
                state["id"],
                0,
                str(uuid4()),
                {"kind": "import"},
                lambda s, asset=asset, meta=meta: {
                    **s,
                    "assets": [asset],
                    "range": {"start_us": 0, "end_us": meta["duration_us"]},
                },
                "Import",
            )
            payload = {**item["calibration"], "asset_id": asset_id}
            state = store.change(
                state["id"],
                1,
                str(uuid4()),
                {"kind": "calibration", "payload": payload},
                lambda s, payload=payload: save_calibration(s, payload),
                "Developer calibration",
            )
        c = Calibration.model_validate(state["vision"]["calibrations"][0])
        geometry = fit_geometry(c, asset["width"], asset["height"], 24)
        result = run_tracking(
            store,
            state,
            asset["id"],
            TrackingConfig(),
            0,
            meta["duration_us"],
            str(uuid4()),
            Event(),
            lambda stage, msg, *rest, name=name: print(name, stage, msg, flush=True),
        )
        store.put_job(
            state["id"],
            {
                "id": result["id"],
                "kind": "vision",
                "tracking_id": result["id"],
                "asset_id": asset["id"],
                "status": "completed",
                "created_at": result["created_at"],
                "project_revision": state["revision"],
            },
        )
        valid = [f for f in result["frames"] if f["valid"]]
        for f in result["frames"]:
            assert f["valid"] or (f["matrix"] is None and f["visual_weight"] == 0)
        samples = []
        if valid:
            for i, f in enumerate([valid[0], valid[len(valid) // 2], valid[-1]]):
                data, pts = source_frame(str(original), f["source_pts_us"], meta["source_start_us"])
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                overlay = grid(f["matrix"], c, 24, f.get("plane_taper", 0))
                for line in overlay["frets"] + overlay["strings"]:
                    points = np.round(np.asarray(line["points"]) * [asset["width"], asset["height"]]).astype(
                        np.int32
                    )
                    cv2.polylines(image, [points], False, (130, 230, 180), 2)
                output = ROOT / "artifacts/stage3" / f"{name}-overlay-{i}.jpg"
                cv2.imwrite(str(output), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                samples.append({"source_pts_us": pts, "file": output.name})
        after = [f for f in result["frames"] if f["source_pts_us"] >= c.source_pts_us]
        elapsed = round(time.perf_counter() - started, 2)
        old = prior.get(name, {})
        cold = old.get(
            "cold_elapsed_seconds", old.get("elapsed_seconds") if not old.get("cache_hit", True) else None
        )
        cases.append(
            {
                "name": name,
                "project_id": state["id"],
                "tracking_id": result["id"],
                "algorithm": result["algorithm"],
                "source_sha256": meta["source_sha256"],
                "annotation_sha256": hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest(),
                "keyframe_pts_us": c.source_pts_us,
                "fit_rms_px": geometry["fit_rms_px"],
                "check_errors_px": geometry["check_errors_px"],
                "geometry_valid": geometry["valid"],
                "config": result["config"],
                "summary": result["summary"],
                "coverage_after_keyframe": sum(f["valid"] for f in after) / max(1, len(after)),
                "losses": [
                    {"time_us": f["time_us"], "reason": f["reason"]}
                    for i, f in enumerate(result["frames"])
                    if not f["valid"] and (i == 0 or result["frames"][i - 1]["valid"])
                ],
                "overlay_samples": samples,
                "cache_hit": result["cache_hit"],
                "elapsed_seconds": elapsed,
                "cold_elapsed_seconds": elapsed if not result["cache_hit"] else cold,
                "score_unchanged": store.get(state["id"])["score"]["score_json"]
                == state["score"]["score_json"],
            }
        )
    prior_path.write_text(
        json.dumps(
            {
                "scope": annotations["scope"],
                "metric_limit": "Initial manual line residuals are not independent tracking accuracy. No ground-truth trajectories or finger contact labels. Media overlays remain local.",
                "cases": cases,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    print(prior_path)


if __name__ == "__main__":
    main()
