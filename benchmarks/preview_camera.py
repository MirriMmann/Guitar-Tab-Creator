"""Compare first-tab camera evidence with the same acoustic pass. Private files stay local."""

import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4

from benchmarks.recording_evaluation import BoundFile
from benchmarks.transcription_matrix import checked_labels, verified_sections, write
from benchmarks.transcription_metrics import score
from tab_refiner.phrase_preview import extract_video_phrase
from tab_refiner.phrase_review import review_points
from tab_refiner.preview_vision import visual_pass
from tab_refiner.recording_preview import file_digest


def capture(folder, case, media):
    folder.mkdir(parents=True, exist_ok=False)
    source = folder / "source.mp4"
    shutil.copyfile(BoundFile.model_validate(case["video"]).checked_path(media), source)
    capture = {}
    phrase, track = extract_video_phrase(source, case["tuning"], local_models=True, capture=capture)
    data = {
        "id": str(uuid4()),
        "source_sha256": case["video"]["sha256"],
        "phrase": phrase,
        "track": track,
        "vision": {"models": True},
    }
    write(folder / "data.json", data)
    write(folder / "acoustics.json", capture)
    write(folder / "output.json", visual_pass(folder, data))


def counts(phrase, sections):
    prediction = {"notes": phrase["notes"], "queue": review_points(phrase)}
    rows = [score(expected, prediction, kind, a, b) for expected, kind, a, b in sections]
    return sum(row["correct_pairs"] for row in rows)


def evaluate(folder, case, sections):
    data = json.loads((folder / "data.json").read_text(encoding="utf8"))
    if (
        data["source_sha256"] != case["video"]["sha256"]
        or file_digest(folder / "source.mp4") != data["source_sha256"]
    ):
        raise ValueError("Unexpected media")
    vision, final = json.loads((folder / "output.json").read_text(encoding="utf8"))
    original = data["phrase"]
    selected = final or original

    def positions(phrase):
        return {(n["observation_id"], n["midi"], n["string"], n["fret"]) for n in phrase["notes"]}

    return {
        "status": vision["status"],
        "audio": counts(original, sections),
        "first_tab": counts(selected, sections),
        "changed_positions": len(positions(selected) - positions(original)),
        "review_points": len(review_points(selected)),
        "supported": vision.get("supported", 0),
        "attacks": len({n["onset_us"] for n in selected["notes"]}),
        "tracking": round(vision.get("coverage", 0), 4),
        "checks_px": [round(v, 2) for v in vision.get("check_errors_px", [])],
        "source_sha256": data["source_sha256"],
        "hand_model": vision.get("model_sha256"),
        "audio_model": original.get("models", {}).get("audio", {}).get("model_sha256"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--media", type=Path, default=Path("real-test"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    media = args.media.resolve()
    cases = json.loads(args.plan.read_text(encoding="utf8"))
    folders = {}
    seen = set()
    for name, case in cases.items():
        digest = case["video"]["sha256"]
        if digest in seen:
            continue
        seen.add(digest)
        if not name.replace("-", "").isalnum():
            raise ValueError("Invalid recording ID")
        folders[name] = args.output / name
        if not args.score_only:
            capture(folders[name], case, media)
    labels = checked_labels(cases, args.references)
    rows = {}
    for name, folder in folders.items():
        sections = verified_sections(name, cases, labels, media)
        rows[name] = evaluate(folder, cases[name], sections)
        print(name, rows[name]["audio"], rows[name]["first_tab"], flush=True)
    write(args.output / "camera-metrics.json", rows)


if __name__ == "__main__":
    main()
