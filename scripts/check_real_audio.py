"""Local checks against user references, keeping all private source files outside Git."""

import argparse
import hashlib
import json
import shutil
import time
from itertools import groupby
from pathlib import Path
from threading import Event
from uuid import uuid4

from tab_refiner.analysis import run_analysis
from tab_refiner.audio import AudioConfig
from tab_refiner.gp import ROOT, import_gp
from tab_refiner.project import Projects

PAIRS = [
    ("first-easy-two-notes", "first-easy-one-mistake.gp5"),
    ("second-medium-temp-test", "second-medium-two-mistakes.gp"),
    ("third-hard-full-melody", "third-hard-two-mistakes.gp"),
    ("bass-finger-full-melody", "bass-finger-and-pick-melody-two-mistakes.gp"),
    ("bass-pick-full-melody", "bass-finger-and-pick-melody-two-mistakes.gp"),
]


def edit_distance(left, right):
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        new = [i]
        for j, b in enumerate(right, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1]


def collapsed(values):
    return [value for value, _ in groupby(values)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects", type=Path, default=ROOT / "artifacts/stage2/real-projects")
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    store = Projects(args.projects)
    output = ROOT / "artifacts/stage2/real-audio-report.json"
    previous = (
        {case["name"]: case for case in json.loads(output.read_text(encoding="utf8"))["cases"]}
        if args.reuse_existing and output.exists()
        else {}
    )
    cases = []
    for name, draft_name in PAIRS:
        started = time.perf_counter()
        source = ROOT / "real-test/video-test" / f"{name}.mp4"
        draft = ROOT / "real-test/tab-test" / draft_name
        reference_name = "bass-finger-and-pick-melody" if name.startswith("bass") else name
        reference = ROOT / "real-test/tab-test/try-version" / f"{reference_name}.gp"
        metadata = json.loads((ROOT / "artifacts/stage1/real-media" / name / "metadata.json").read_text())
        if metadata["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError("Медиа изменилось: повторите scripts/check_real_media.py")
        if name in previous:
            state = store.get(previous[name]["project_id"])
            if (
                state["revision"] != 1
                or state["original"]["sha256"] != hashlib.sha256(draft.read_bytes()).hexdigest()
            ):
                raise ValueError("Тестовый проект изменён; запустите без --reuse-existing для новой копии")
            asset_id = state["assets"][0]["id"]
        else:
            state = store.create(
                import_gp(draft.read_bytes()), draft.read_bytes(), f"Аудиосверка · {name}", draft.name
            )
            asset_id = str(uuid4())
            folder = store.directory(state["id"]) / "assets" / asset_id
            folder.mkdir()
            shutil.copyfile(source, folder / "source.mp4")
            for filename in ("audio.wav", "preview.mp4"):
                shutil.copyfile(ROOT / "artifacts/stage1/real-media" / name / filename, folder / filename)
            asset = {
                **metadata,
                "id": asset_id,
                "source_file": "source.mp4",
                "name": source.name,
                "status": "ready",
            }
            state = store.change(
                state["id"],
                state["revision"],
                str(uuid4()),
                {"kind": "import"},
                lambda s, asset=asset, duration=metadata["duration_us"]: {
                    **s,
                    "assets": [asset],
                    "range": {"start_us": 0, "end_us": duration},
                },
                "Импорт",
            )
        result = run_analysis(
            store,
            state,
            asset_id,
            AudioConfig(),
            0,
            metadata["duration_us"],
            str(uuid4()),
            Event(),
            lambda stage, message, *rest, name=name: print(name, stage, message, flush=True),
        )
        store.put_job(
            state["id"],
            {
                "id": result["id"],
                "kind": "analysis",
                "status": "completed",
                "analysis_id": result["id"],
                "created_at": result["created_at"],
                "project_revision": state["revision"],
            },
        )
        original = [e["base_midi"] for e in state["score"]["events"] if e["track"] == 0]
        by_id = {
            state["event_ids"][e["address"]]: i
            for i, e in enumerate(state["score"]["events"])
            if e["track"] == 0
        }
        proposed = list(original)
        changes = []
        for proposal in result["proposals"]:
            if proposal["kind"] == "pitch" and proposal["actionable"]:
                index = by_id[proposal["event_id"]]
                proposed[index] = proposal["target_midi"]
                changes.append(
                    {
                        "event_index_1based": index + 1,
                        "before_midi": original[index],
                        "proposed_midi": proposal["target_midi"],
                        "pitch_status": proposal["pitch_status"],
                    }
                )
        truth = import_gp(reference.read_bytes())
        true_pitches = [e["base_midi"] for e in truth["events"] if e["track"] == 0]
        # Independent user clarification: the six first-GP repeated glyphs
        # mean two held notes, not six attacks. Do not generalize to other clips.
        attack_truth = collapsed(true_pitches) if name.startswith("first") else None
        notes = result["features"]["observations"]
        cases.append(
            {
                "name": name,
                "draft_sha256": hashlib.sha256(draft.read_bytes()).hexdigest(),
                "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
                "project_id": state["id"],
                "analysis_id": result["id"],
                "draft_notes": len(original),
                "reference_written_notes": len(true_pitches),
                "observations": len(notes),
                "alignment": result["alignment"],
                "algorithm": result["features"]["algorithm"],
                "config": result["config"],
                "channel": result["features"]["channel"],
                "warnings": result["warnings"],
                "pitch_proposals": changes,
                "non_actionable_pitch_proposals": [
                    {
                        "before_midi": p["before"]["base_midi"],
                        "target_midi": p["target_midi"],
                        "pitch_status": p["pitch_status"],
                        "reason": p["reason"],
                    }
                    for p in result["proposals"]
                    if p["kind"] == "pitch" and not p["actionable"]
                ],
                "sequence_distance_before": edit_distance(original, true_pitches),
                "sequence_distance_after_hypothetical_pitch_review": edit_distance(proposed, true_pitches),
                "collapsed_pitch_sequence_distance_before": edit_distance(
                    collapsed(original), collapsed(true_pitches)
                ),
                "collapsed_pitch_sequence_distance_after": edit_distance(
                    collapsed(proposed), collapsed(true_pitches)
                ),
                "confirmed_first_clip_attack_truth": attack_truth,
                "confirmed_first_clip_detected_pitches": [round(o["midi"]) for o in notes]
                if attack_truth
                else None,
                "rhythm_diagnostics_draft": state["score"]["diagnostics"],
                "rhythm_diagnostics_reference": truth["diagnostics"],
                "elapsed_seconds": round(time.perf_counter() - started, 2),
                "no_changes_applied": True,
            }
        )
    output = ROOT / "artifacts/stage2/real-audio-report.json"
    output.write_text(
        json.dumps(
            {
                "scope": "Development checks, not held-out acceptance; no onset/duration ground truth in seconds. Hypothetical pitch changes are not automatically applied to any project.",
                "first_reference_clarification": "User confirmed two first-string attacks: fret 12 and open; repeated glyphs are held notes.",
                "bass_reference_clarification": "User confirms same melody, standard tuning and approximately 120 bpm in both bass recordings; treat the finger recording disagreement as an unresolved recognition/alignment failure, not evidence of changed instrument tuning.",
                "cases": cases,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    print(output)


if __name__ == "__main__":
    main()
