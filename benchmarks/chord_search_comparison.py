"""Local end-to-end chord benchmark for private recordings and written reference chords."""

import argparse
import base64
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from fastapi.testclient import TestClient

from benchmarks.librosa_comparison import digest, write
from tab_refiner.api import create_app
from tab_refiner.gp import import_gp
from tab_refiner.model_runtime import model_availability
from tab_refiner.phrase_preview import extract_video_phrase


def reference_groups(score):
    groups = defaultdict(list)
    track = score["tracks"][0]["index"]
    for event in score["events"]:
        if event["track"] == track and not event["tie"]:
            beat = event["beat_position"]
            groups[Fraction(beat["num"], beat["den"])].append(
                (event["base_midi"], event["string"], event["fret"])
            )
    return [Counter(groups[key]) for key in sorted(groups)]


def predicted_groups(phrase):
    groups = defaultdict(list)
    for note in phrase["notes"]:
        groups[note["onset_us"]].append((note["midi"], note["string"], note["fret"]))
    return [Counter(groups[key]) for key in sorted(groups)]


def pair_score(expected, actual):
    exp_pitches = Counter()
    act_pitches = Counter()
    for (midi, _, _), count in expected.items():
        exp_pitches[midi] += count
    for (midi, _, _), count in actual.items():
        act_pitches[midi] += count
    return sum((exp_pitches & act_pitches).values()), sum((expected & actual).values())


def group_metrics(expected, actual, *, align_equal_counts=False):
    # Equal counts can still contain both false and missed attacks. Use one
    # alignment protocol across variants when evaluating that possibility.
    # Pitch matches from alignment are optimistic without annotated timestamps.
    if len(expected) == len(actual) and not align_equal_counts:
        pairs = list(zip(expected, actual, strict=True))
    else:
        scores = [[(0, 0, 0) for _ in range(len(actual) + 1)] for _ in range(len(expected) + 1)]
        back = {}
        for i in range(len(expected) + 1):
            for j in range(len(actual) + 1):
                if not i and not j:
                    continue
                choices = []
                if i:
                    a, b, c = scores[i - 1][j]
                    choices.append(((a, b, c - 1), (i - 1, j), False))
                if j:
                    a, b, c = scores[i][j - 1]
                    choices.append(((a, b, c - 1), (i, j - 1), False))
                if i and j:
                    a, b, c = scores[i - 1][j - 1]
                    p, f = pair_score(expected[i - 1], actual[j - 1])
                    choices.append(((a + p, b + f, c), (i - 1, j - 1), True))
                scores[i][j], position, matched = max(choices, key=lambda x: x[0])
                back[i, j] = position, matched
        pairs = []
        i, j = len(expected), len(actual)
        while i or j:
            position, matched = back[i, j]
            if matched:
                pairs.append((expected[i - 1], actual[j - 1]))
            i, j = position
    counts = [pair_score(a, b) for a, b in pairs]
    total_ref = sum(sum(c.values()) for c in expected)
    total_pred = sum(sum(c.values()) for c in actual)
    correct = sum(f for _, f in counts)
    return {
        "reference_groups": len(expected),
        "predicted_groups": len(actual),
        "reference_notes": total_ref,
        "predicted_notes": total_pred,
        "correct_pitches": sum(p for p, _ in counts),
        "correct_pairs": correct,
        "fully_correct_groups": sum(a == b for a, b in pairs),
        "minimum_note_changes": total_ref - correct + max(0, total_pred - total_ref),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.media_root.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if not model_availability()["audio"]:
        raise RuntimeError("Prepare the local Basic Pitch environment")
    app = create_app(output / "projects", origin="http://testserver")
    reports = []
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        for label in ("five", "six"):
            video = next((root / "video-test").glob(label + "*.mp4"))
            gp = next((root / "tab-test" / "try-version").glob(label + "*.gp"))
            response = client.post(
                "/api/v1/recording-preview",
                params={
                    "tuning": "half-step",
                    "local_models": True,
                    "recognition": "auto",
                    "name": video.name,
                },
                content=video.read_bytes(),
                headers={"Origin": "http://testserver", "Content-Type": "video/mp4"},
            )
            if response.status_code != 200:
                raise RuntimeError(f"{label} preview failed: {response.status_code} {response.text[:400]}")
            preview = response.json()
            identifier = preview["preview_id"]
            stored = output / "projects" / ".recording-previews" / identifier / "preview.json"
            data = json.loads(stored.read_text(encoding="utf8"))
            phrase = data["phrase"]
            if phrase.get("recognition") != "polyphonic" or phrase["models"]["audio"]["status"] != "ready":
                raise RuntimeError("Model did not produce a polyphonic recording")
            rendered = base64.b64decode(preview["gp_base64"], validate=True)
            (output / f"{label}-recognized.gp").write_bytes(rendered)
            score = import_gp(rendered)
            # Evaluate only after recognition and GP export.
            truth = reference_groups(import_gp(gp.read_bytes()))
            actual = predicted_groups(phrase)
            if len(reference_groups(score)) != len(actual) or sum(
                sum(g.values()) for g in reference_groups(score)
            ) != len(phrase["notes"]):
                raise RuntimeError("Reimported GP lost an attack or chord note")
            classic, _ = extract_video_phrase(video, "half-step")
            row = {
                "id": label,
                "video_sha256": digest(video),
                "reference_gp_sha256": digest(gp),
                "classical": group_metrics(truth, predicted_groups(classic)),
                "local_model": group_metrics(truth, actual),
                "review_points": len(preview["review_points"]),
                "gp_roundtrip": True,
                "predicted_group_onsets_us": sorted({note["onset_us"] for note in phrase["notes"]}),
            }
            if label == "six":
                commit = client.post(
                    f"/api/v1/recording-preview/{identifier}/commit",
                    headers={"Origin": "http://testserver"},
                    json={"version": preview["version"]},
                )
                if commit.status_code != 200:
                    raise RuntimeError(f"Commit failed: {commit.status_code} {commit.text[:400]}")
                row["published_project_id"] = commit.json()["project_id"]
            reports.append(row)
            print(label, row["local_model"], "review", row["review_points"], flush=True)
    write(
        output / "report.json",
        {
            "scope": "Reference chords compared in chronological order; no independently labelled onset times. Correct GP is scored after inference.",
            "recordings": reports,
        },
    )


if __name__ == "__main__":
    main()
