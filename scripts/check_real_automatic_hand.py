"""Read-only user originals; a separate development library for automatic video checks."""

import hashlib
import json
import shutil
from copy import deepcopy
from threading import Event
from uuid import uuid4

from scripts.check_real_audio import PAIRS
from tab_refiner.analysis import run_analysis
from tab_refiner.automatic_hand import ALGORITHM
from tab_refiner.fusion import AnalysisConfig
from tab_refiner.gp import ROOT, import_gp
from tab_refiner.media import prepare_media
from tab_refiner.project import Projects
from tab_refiner.vision import Calibration, TrackingConfig, run_tracking, save_calibration


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    marks = json.loads((ROOT / "artifacts/stage4/expanded-marks.json").read_text(encoding="utf8"))["cases"]
    store = Projects(ROOT / ".local/stage6.11-real")
    manifest = ROOT / ".local/stage6.11-real-index.json"
    index = json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
    records = []
    for name, draft_name in PAIRS:
        print(name, flush=True)
        source = ROOT / "real-test/video-test" / (name + ".mp4")
        draft = ROOT / "real-test/tab-test" / draft_name
        hashes = {"video": digest(source), "gp": digest(draft)}
        if name in index:
            state = store.get(index[name])
        else:
            gp = draft.read_bytes()
            state = store.create(import_gp(gp), gp, "6.11 development " + name, draft.name)
            asset_id = str(uuid4())
            folder = store.directory(state["id"]) / "assets" / asset_id
            folder.mkdir()
            copied = folder / "source.mp4"
            shutil.copyfile(source, copied)
            meta = prepare_media(copied, folder, Event(), lambda *a: None)
            asset = {
                **meta,
                "id": asset_id,
                "source_file": "source.mp4",
                "status": "ready",
                "name": source.name,
            }
            track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
            item = marks[name]
            payload = Calibration(
                asset_id=asset_id,
                track=state["selected_track"],
                source_pts_us=item["pts"],
                string_count=len(track["tuning"]),
                frets=[
                    {
                        "fret": f,
                        "first": {"x": x / 1920, "y": y / 1080},
                        "last": {"x": u / 1920, "y": v / 1080},
                        "role": role,
                    }
                    for f, x, y, u, v, role in item["lines"]
                ],
            )

            def attach(s, asset=asset, payload=payload):
                s.update(assets=[asset], range={"start_us": 0, "end_us": asset["duration_us"]})
                return save_calibration(s, payload.model_dump())

            state = store.change(
                state["id"], 0, str(uuid4()), {"kind": "fixture"}, attach, "Developer geometry"
            )
            index[name] = state["id"]
            manifest.write_text(json.dumps(index), encoding="utf8")
        before = deepcopy(state)
        asset = state["assets"][0]
        tracking = run_tracking(
            store,
            state,
            asset["id"],
            TrackingConfig(),
            0,
            asset["duration_us"],
            str(uuid4()),
            Event(),
            lambda *a: None,
        )
        baseline = run_analysis(
            store,
            state,
            asset["id"],
            AnalysisConfig(),
            0,
            asset["duration_us"],
            str(uuid4()),
            Event(),
            lambda *a: None,
        )
        auto = run_analysis(
            store,
            state,
            asset["id"],
            AnalysisConfig(fusion="auto", tracking_id=tracking["id"]),
            0,
            asset["duration_us"],
            str(uuid4()),
            Event(),
            lambda *a: None,
        )
        base_p = [p for p in baseline["proposals"] if p["kind"] == "pitch"]
        auto_p = [p for p in auto["proposals"] if p["kind"] == "pitch"]
        gate = lambda ps: [
            (p["event_id"], p["target_midi"], p["pitch_status"], p["actionable"], p.get("manual_reviewable"))
            for p in ps
        ]
        assert gate(base_p) == gate(auto_p)
        assert all(
            {(c["midi"], c["string"], c["fret"]) for c in a["alternatives"]}
            == {(c["midi"], c["string"], c["fret"]) for c in b["alternatives"]}
            for a, b in zip(base_p, auto_p)
        )
        assert store.get(state["id"]) == before
        assert digest(source) == hashes["video"] and digest(draft) == hashes["gp"]
        automatic = auto["fusion"]["automatic_hand"]
        record = {
            "name": name,
            "source_sha256": hashes["video"],
            "draft_sha256": hashes["gp"],
            "tracking": tracking["summary"],
            "hand_summary": automatic["summary"],
            "matched": len(auto["matches"]),
            "visual_segments": auto["fusion"]["visual_segments"],
            "audio_gates_unchanged": True,
            "all_pitch_alternatives_preserved": True,
            "project_unchanged": True,
            "originals_unchanged": True,
            "new_fingering_proposals": sum(p["kind"] == "fingering" for p in auto["proposals"]),
            "new_actionable_fingering_proposals": sum(
                p["kind"] == "fingering" and p["actionable"] for p in auto["proposals"]
            ),
            "unknown_reasons": sorted({f["reason"] for f in automatic["frames"] if not f["weight"]}),
            "pitch_choices": [
                {
                    "before_midi": p["before"]["base_midi"],
                    "target_midi": p["target_midi"],
                    "choices": [{k: c[k] for k in ("midi", "string", "fret")} for c in p["alternatives"]],
                }
                for p in auto_p
            ],
        }
        if name.startswith("second"):
            record["user_reference"] = {
                "string": 1,
                "physical_frets": [12, 11, 10, 0],
                "scope": "User-confirmed note/string set; no per-frame hand or onset annotation.",
            }
            record["open_first_available"] = any(
                c["midi"] == 63 and c["string"] == 1 and c["fret"] == 0
                for p in auto_p
                for c in p["alternatives"]
            )
        records.append(record)
        report = {
            "algorithm": ALGORITHM,
            "scope": "Five previously viewed development videos; geometry reused from stage4 developer marks. No independent hand/contact trajectory labels. No actual proposals accepted.",
            "bass_note": "Same standard tuning and melody, pick vs fingers; recognition disagreement is not a tuning change.",
            "cases": records,
        }
        (ROOT / "docs/reports/stage6.11-real-automatic-hand.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        print(record["hand_summary"], "visual segments", record["visual_segments"], flush=True)


if __name__ == "__main__":
    main()
