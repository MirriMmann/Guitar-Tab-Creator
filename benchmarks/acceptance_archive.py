"""Replay previous saved evidence and an approximate GP in a private work directory."""

import argparse
import json
import sqlite3
from pathlib import Path

from benchmarks.issue16_capture import replay
from benchmarks.librosa_comparison import digest, read
from benchmarks.transcription_matrix import predict, write


def draft_trial(baseline, work, name):
    spec = read(baseline / "plan.json")[name]
    expected = spec["draft"]["sha256"]
    library = baseline / "trial" / name / "library"
    for db in library.glob("*/*.sqlite*"):
        if db.suffix not in (".sqlite", ".sqlite3"):
            continue
        with sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as connection:
            state = json.loads(connection.execute("SELECT state FROM project").fetchone()[0])
        if state["original"]["sha256"] != expected:
            continue
        (path,) = (db.parent / "analyses").glob("*.json")
        analysis = read(path)
        asset = next(a for a in state["assets"] if a["id"] == analysis["asset_id"])
        if analysis["project_id"] != state["id"] or asset["source_sha256"] != spec["video"]["sha256"]:
            raise ValueError("Wrong source or draft project")
        output = work / "draft.json"
        write(output, replay(state, analysis, True))
        write(
            work / "draft-manifest.json",
            {"draft_sha256": expected, "prediction_sha256": digest(output), "analysis_sha256": digest(path)},
        )
        return
    raise ValueError("Matching archived draft not found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--media", type=Path, default=Path("real-test"))
    options = parser.parse_args()
    folder = options.baseline.resolve(strict=True)
    work = options.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    archived = read(folder / "archive.json")
    rows = {}
    for name in options.cases:
        if not name.replace("-", "").isalnum():
            raise ValueError("Invalid case")
        case = archived[name]
        analysis = (folder.parent / case["analysis"]).resolve(strict=True)
        if not analysis.is_relative_to(folder.parent) or analysis.parent.name != "analyses":
            raise ValueError("Unexpected analysis path")
        copy = work / (name + "-analysis.json")
        with copy.open("xb") as output:
            output.write(analysis.read_bytes())
        rows[name] = {**case, "analysis": {"relative_path": copy.name, "sha256": digest(copy)}}
    archive = work / "archive.json"
    write(archive, rows)
    predict(
        folder / "plan.json",
        options.media.resolve(strict=True),
        work / "replayed",
        options.cases,
        archive=archive,
    )
    if options.draft not in options.cases:
        raise ValueError("Use one of the selected recordings")
    draft_trial(folder, work, options.draft)


if __name__ == "__main__":
    main()
