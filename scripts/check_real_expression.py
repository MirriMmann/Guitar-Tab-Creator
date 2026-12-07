"""Five private development clips: technique candidates and guarded rhythm previews."""

import argparse
import base64
import json
import os
from copy import deepcopy
from threading import Event
from uuid import uuid4

from tab_refiner.analysis import run_analysis
from tab_refiner.fusion import AnalysisConfig
from tab_refiner.gp import ROOT, call_worker, import_gp
from tab_refiner.project import Projects
from tab_refiner.rhythm import RhythmRequest, apply_plan, make_plan, save_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "artifacts/stage5"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "real-expression-report.json"
    prior = (
        {c["name"]: c for c in json.loads(output.read_text(encoding="utf8"))["cases"]}
        if args.reuse_existing and output.exists()
        else {}
    )
    source_report = json.loads((ROOT / "docs/reports/stage4-real-fusion.json").read_text(encoding="utf8"))
    store = Projects(ROOT / ".local/projects")
    cases = []
    for case in source_report["cases"]:
        name = case["name"]
        original = store.get(case["project_id"])
        if name in prior:
            state = store.get(prior[name]["project_id"])
            if state["revision"] != 2 or state["score"]["score_json"] != original["score"]["score_json"]:
                raise ValueError("Тестовый проект изменён пользователем; создайте новый прогон")
        else:
            gp = (store.directory(original["id"]) / "original.gp").read_bytes()
            state = store.create(import_gp(gp), gp, f"Техники и ритм · {name}", "draft.gp")
            assets = deepcopy(original["assets"])
            for asset in assets:
                src = store.directory(original["id"]) / "assets" / asset["id"]
                dst = store.directory(state["id"]) / "assets" / asset["id"]
                for path in src.rglob("*"):
                    if path.is_file() and path.suffix != ".tmp":
                        target = dst / path.relative_to(src)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.link(path, target)
            state = store.change(
                state["id"],
                0,
                str(uuid4()),
                {"kind": "fixture"},
                lambda s, assets=assets, original=original: {
                    **s,
                    "assets": assets,
                    "range": original["range"],
                },
                "Development fixture",
            )
        asset = state["assets"][0]
        result = run_analysis(
            store,
            state,
            asset["id"],
            AnalysisConfig(techniques=True),
            0,
            asset["duration_us"],
            str(uuid4()),
            Event(),
            lambda *a: None,
        )
        store.put_job(
            state["id"],
            {
                "id": result["id"],
                "kind": "analysis",
                "analysis_id": result["id"],
                "asset_id": asset["id"],
                "status": "completed",
                "created_at": result["created_at"],
                "project_revision": state["revision"],
            },
        )
        if state["revision"] == 1:
            origin = min((m["onset_us"] for m in result["matches"]), default=0)
            payload = {"bpm": 120.0, "origin_us": origin}
            state = store.change(
                state["id"],
                1,
                str(uuid4()),
                {"kind": "rhythm_grid", "payload": payload},
                lambda s, payload=payload: save_grid(s, payload),
                "Development grid",
            )
        candidate_counts = {}
        for proposal in result["proposals"]:
            if proposal["kind"] == "technique":
                candidate_counts[proposal["technique"]] = candidate_counts.get(proposal["technique"], 0) + 1
        preview = {"available": False}
        try:
            plan = make_plan(state, store.directory(state["id"]), RhythmRequest(analysis_id=result["id"]))
            choices = [i for i, v in enumerate(plan["variants"]) if v["actionable"]]
            preview = {
                "available": bool(choices),
                "plan_id": plan["id"],
                "variants": [
                    {
                        k: v[k]
                        for k in (
                            "subdivision",
                            "sustain",
                            "bars",
                            "max_onset_error_ms",
                            "actionable",
                            "blocked_reason",
                        )
                    }
                    for v in plan["variants"]
                ],
            }
            if choices:
                applied = apply_plan(
                    deepcopy(state),
                    store.directory(state["id"]),
                    {"plan_id": plan["id"], "variant": choices[0]},
                )
                gp = call_worker("export", score_json=applied["score"]["score_json"])
                midi = call_worker("midi", score_json=applied["score"]["score_json"])
                (folder / (name + "-rhythm-preview.gp")).write_bytes(base64.b64decode(gp["data"]))
                (folder / (name + "-rhythm-preview.mid")).write_bytes(base64.b64decode(midi["data"]))
                preview["roundtrip_diagnostics"] = import_gp(base64.b64decode(gp["data"]))["diagnostics"]
                preview["applied_only_to_memory_copy"] = True
        except ValueError as error:
            preview["blocked_reason"] = str(error)
        assert store.get(state["id"])["score"]["score_json"] == original["score"]["score_json"]
        assert store.get(original["id"])["score"]["score_json"] == original["score"]["score_json"]
        cases.append(
            {
                "name": name,
                "project_id": state["id"],
                "analysis_id": result["id"],
                "source_sha256": asset["source_sha256"],
                "audio_algorithm": result["features"]["algorithm"],
                "technique_algorithm": result["technique_report"]["algorithm"],
                "audio_cache_key": result["features"]["cache_key"],
                "matches": len(result["matches"]),
                "technique_candidates": candidate_counts,
                "rhythm_preview": preview,
                "scores_unchanged": True,
                "real_technique_accuracy": "Unknown: no independently verified curve/contact/onset labels",
            }
        )
        print(name, candidate_counts, preview.get("available"), preview.get("blocked_reason"), flush=True)
        report = {
            "scope": "Five private clips, development/regression only. No true technique labels or real F1 claim. No pitch fixes or rhythm plans accepted in the saved projects.",
            "cases": cases,
        }
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    (ROOT / "docs/reports/stage5-real-expression.json").write_bytes(output.read_bytes())


if __name__ == "__main__":
    main()
