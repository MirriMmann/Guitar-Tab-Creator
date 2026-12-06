"""Fixed synthetic development checks, not independent real-video acceptance."""

import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.vision_fixture import board_frame, calibration
from tab_refiner.vision import ALGORITHM, BoardTracker, Calibration, TrackingConfig, project_points


def main():
    cases = []
    points = [[1 - 2 ** (-f / 12), p] for f in (0, 3, 6, 9, 12) for p in (0, 0.5, 1)]
    for name in ("motion_and_occlusion", "mirror", "moving_foreground", "camera_cut", "blur"):
        started = time.perf_counter()
        tracker = BoardTracker(TrackingConfig())
        errors = []
        false_valid = 0
        lost = 0
        recovered = False
        loss_frames = range(30, 40)
        for i in range(70):
            image, matrix = board_frame(
                i
                if i not in loss_frames or name in ("motion_and_occlusion", "mirror", "moving_foreground")
                else i + 40
            )
            if name == "mirror":
                image = cv2.flip(image, 1)
                matrix = np.array([[-1, 0, 1], [0, 1, 0], [0, 0, 1]]) @ matrix
            if name == "moving_foreground" and 5 <= i < 22:
                cv2.rectangle(image, (100 + i * 2, 100), (280 + i * 2, 250), (90, 130, 170), -1)
            if name == "camera_cut" and i in loss_frames:
                shift = np.array([[1, 0, 220], [0, 1, 0]], dtype=float)
                image = cv2.warpAffine(image, shift, (720, 400))
                matrix = np.array([[1, 0, 220 / 720], [0, 1, 0], [0, 0, 1]]) @ matrix
            if name == "blur" and i in loss_frames:
                image = cv2.GaussianBlur(image, (41, 41), 12)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if i in (0, 40):
                result = tracker.reset(
                    gray, i * 50000, Calibration.model_validate(calibration(matrix, i * 50000)), 24
                )
            else:
                result = tracker.update(gray, i * 50000)
            if result["valid"]:
                error = float(
                    np.max(
                        np.linalg.norm(
                            (project_points(result["matrix"], points) - project_points(matrix, points))
                            * [720, 400],
                            axis=1,
                        )
                    )
                )
                errors.append(error)
                false_valid += int(error > 5 or i in loss_frames)
                if i > 40:
                    recovered = True
            else:
                lost += 1
                assert result["matrix"] is None
        cases.append(
            {
                "name": name,
                "frames": 70,
                "valid": len(errors),
                "lost": lost,
                "coverage": len(errors) / 70,
                "false_valid_gt5px_or_occluded": false_valid,
                "max_grid_error_px": max(errors, default=None),
                "p95_grid_error_px": float(np.quantile(errors, 0.95)) if errors else None,
                "recovered_after_explicit_keyframe": recovered,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        )
    report = {
        "algorithm": ALGORITHM,
        "scope": "Synthetic development/regression, seed 438; no held-out real tracking accuracy claim.",
        "protocol": {
            "frames_per_case": 70,
            "source_rate": 20,
            "resolution": [720, 400],
            "explicit_keys": [0, 40],
            "expected_invalid_frames": [30, 39],
            "error_points": "15 known fret/string intersections",
            "false_valid_tolerance_px": 5,
        },
        "environment": {"platform": platform.platform(), "opencv": cv2.__version__},
        "cases": cases,
    }
    output = Path("artifacts/stage3/synthetic-vision.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
