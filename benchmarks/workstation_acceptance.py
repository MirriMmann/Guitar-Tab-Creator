"""Exercise the shipping API against private frozen recordings in an isolated library."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from fastapi.testclient import TestClient

from benchmarks.chord_search_comparison import group_metrics, predicted_groups, reference_groups
from benchmarks.librosa_comparison import digest, read
from benchmarks.multimodal_evaluation import Dataset, evaluate_clip
from benchmarks.multimodal_search_comparison import (
    conditional_fingering,
    fingering_review_diagnostics,
    prediction,
    unreviewed_diagnostics,
)
from benchmarks.recording_evaluation import Inputs, partial_diagnostics, slice_prediction, validate_inputs
from tab_refiner.api import create_app
from tab_refiner.audio_draft import TUNINGS
from tab_refiner.gp import import_gp
from tab_refiner.model_runtime import model_availability

API = "/api/v1"
ORIGIN = "http://testserver"


def connect(root):
    app = create_app(root, origin=ORIGIN)
    return TestClient(app, headers={"Origin": ORIGIN, "Authorization": f"Bearer {app.state.token}"})


def checked(response):
    if not response.is_success:
        raise RuntimeError(f"{response.status_code}: {response.text[:350]}")
    return response


def command(client, project, kind, **payload):
    body = {
        "expected_revision": project["revision"],
        "idempotency_key": str(uuid4()),
        "kind": kind,
        "payload": payload,
    }
    route = f"{API}/projects/{project['id']}"
    return checked(client.post(route + "/commands", json=body)).json()


def wait_job(client, route, job, ready):
    deadline = monotonic() + 360
    while monotonic() < deadline:
        job = next(item for item in checked(client.get(route + "/jobs")).json() if item["id"] == job["id"])
        if ready(job):
            return job
        if job["status"] in ("failed", "completed", "cancelled"):
            raise RuntimeError(f"{job['status']} at {job['stage']}: {job['message']}")
        sleep(0.25)
    raise TimeoutError(f"Job did not finish at {job['stage']}")


def metrics(case, clips, phrase, points):
    result = []
    full = prediction(case, clips[0], phrase)
    queued = {point["observation_id"] for point in points}
    for clip in clips:
        stream = slice_prediction(clip, full)
        if clip.annotation == "complete":
            row = evaluate_clip(clip, stream)
            row["conditional_fingering"] = conditional_fingering(clip, stream)
            row["outside_review"] = unreviewed_diagnostics(clip, stream, queued)
            row["fingering_review"] = fingering_review_diagnostics(clip, stream, phrase, points)
            result.append(row)
        else:
            result.append({"partial": partial_diagnostics(clip, stream)})
    return result


def note_tuple(note):
    return note["midi"], note["string"], note["fret"]


def attacks(events):
    return Counter((e["track"], e["base_midi"], e["string"], e["fret"]) for e in events if not e["tie"])


def exports(client, project, output):
    route = f"{API}/projects/{project['id']}/export"
    params = {"revision": project["revision"]}
    gp = checked(client.post(route + "/gp", params=params)).content
    score = import_gp(gp)
    assert not score["diagnostics"]
    assert attacks(score["events"]) == attacks(project["events"])
    assert [(t["tuning"], t["capo"]) for t in score["tracks"]] == [
        (t["tuning"], t["capo"]) for t in project["score"]["tracks"]
    ]
    assert checked(client.post(route + "/midi", params=params)).content.startswith(b"MThd")
    checked(client.post(route + "/json", params=params))
    output.write_bytes(gp)
    return {"gp_reimport": True, "gp_bytes": len(gp), "midi": True, "json": True}


def recording_only(client, projects, label, video, tuning, output, local_models):
    start = monotonic()
    response = client.post(
        f"{API}/recording-preview",
        params={"tuning": tuning, "local_models": local_models, "name": video.name},
        content=video.read_bytes(),
        headers={"Content-Type": "video/mp4"},
    )
    preview = checked(response).json()
    elapsed = monotonic() - start
    print(label, "recording preview ready", round(elapsed, 3), flush=True)
    identifier = preview["preview_id"]
    route = f"{API}/recording-preview/{identifier}"
    phrase = read(projects / ".recording-previews" / identifier / "preview.json")["phrase"]
    assert digest(video) == source_hash(client, route + "/source")
    receipt = checked(client.post(route + "/commit", json={"version": preview["version"]})).json()
    assert receipt["project_id"] == identifier
    assert receipt == checked(client.get(route)).json()
    project = checked(client.get(f"{API}/projects/{identifier}")).json()
    assert project["score"]["tracks"][0]["tuning"] == TUNINGS[tuning]
    assert project["anchors"] == preview["anchors"]
    verify_video(client, project, project["assets"][0]["id"], video)
    row = {
        "seconds": round(elapsed, 3),
        "phase": "audio_from_mp4",
        "recognition": phrase["recognition"],
        "model": ((phrase.get("models") or {}).get("audio") or {}).get("status", "disabled"),
        "notes": len(phrase["notes"]),
        "review_points": len(preview["review_points"]),
        "exports": exports(client, project, output / f"{label}-video.gp"),
    }
    return project, row, phrase, preview["review_points"]


def source_hash(client, url):
    with client.stream("GET", url) as response:
        if not response.is_success:
            raise RuntimeError(f"Source unavailable: HTTP {response.status_code}")
        result = sha256()
        for block in response.iter_bytes(1024 * 1024):
            result.update(block)
    return result.hexdigest()


def verify_video(client, project, asset, video):
    assert digest(video) == source_hash(client, f"{API}/projects/{project['id']}/assets/{asset}/file/source")


def start_analysis(client, project, asset):
    route = f"{API}/projects/{project['id']}"
    body = {
        "asset_id": asset,
        "config": {"local_models": True, "fusion": "auto", "video_asset_id": asset},
        "expected_revision": project["revision"],
        "idempotency_key": str(uuid4()),
    }
    return checked(client.post(route + "/analyze", json=body)).json()


def analyze(client, route, project, asset):
    start = monotonic()
    job = wait_job(
        client, route, start_analysis(client, project, asset), lambda item: item["status"] == "completed"
    )
    seconds = round(monotonic() - start, 3)
    result = checked(client.get(f"{route}/analyses/{job['analysis_id']}")).json()
    assert not result["stale"]
    assert checked(client.get(route)).json()["events"] == project["events"]
    stats = {"seconds": seconds, "tracking": result["video_status"]["status"]}
    for kind in ("audio", "hand"):
        model = (result.get("models") or {}).get(kind) or {}
        stats[kind] = {k: model.get(k) for k in ("status", "cache_hit", "model_sha256")}
    tracking = result["video_status"].get("tracking_id")
    if tracking:
        report = checked(client.get(f"{route}/vision/tracks/{tracking}")).json()
        assert all(
            frame["valid"] or (frame["matrix"] is None and frame["visual_weight"] == 0)
            for frame in report["frames"]
        )
        stats["geometry"] = report["summary"]
    return result, stats


def choose_review(client, route, project, preview, phrase, clips):
    notes = {note["observation_id"]: note_tuple(note) for note in phrase["notes"]}
    known = [n for clip in clips for n in clip.notes if n.kind == "attack" and n.string is not None]
    for point in preview["review_points"]:
        identity = point["observation_id"]
        close = [n for n in known if n.onset_us is not None and abs(n.onset_us - point["onset_us"]) <= 50_000]
        if len(close) != 1:
            continue
        truth = (close[0].midi, close[0].string, close[0].fret)
        if notes.get(identity) == truth or not any(note_tuple(p) == truth for p in point["alternatives"]):
            continue
        change = {
            "observation_id": identity,
            "choice": dict(zip(("midi", "string", "fret"), truth, strict=True)),
            "expected_revision": project["revision"],
            "idempotency_key": str(uuid4()),
        }
        reviewed = checked(client.post(route, json=change)).json()
        assert identity in reviewed["reviewed"]
        return reviewed, reviewed["project"]
    return preview, project


def refine(client, label, source, case, clips, video, project, output):
    start = monotonic()
    if source:
        with source.open("rb") as gp:
            project = checked(client.post(f"{API}/projects", files={"file": (source.name, gp)})).json()
        route = f"{API}/projects/{project['id']}"
        with video.open("rb") as file:
            job = checked(client.post(route + "/media", files={"file": (video.name, file)})).json()
        wait_job(client, route, job, lambda item: item["status"] == "completed")
        project = checked(client.get(route)).json()
    route = f"{API}/projects/{project['id']}"
    asset = project["assets"][0]["id"]
    media_seconds = round(monotonic() - start, 3)
    verify_video(client, project, asset, video)
    if project["selected_track"] != case.draft_track:
        project = command(client, project, "track", track=case.draft_track)
    for calibration in case.calibrations:
        project = command(client, project, "calibration", **{**calibration.model_dump(), "asset_id": asset})
    cancellation = None
    if label == "second":
        job = start_analysis(client, project, asset)
        job = wait_job(
            client, route, job, lambda item: item["stage"] in {"decode", "features", "model_audio"}
        )
        start = monotonic()
        checked(client.post(f"{route}/jobs/{job['id']}/cancel"))
        cancelled = wait_job(client, route, job, lambda item: item["status"] == "cancelled")
        cancellation = {"seconds": round(monotonic() - start, 3), "stage": cancelled["stage"]}
        assert not checked(client.get(route + "/analyses")).json()
        assert checked(client.get(route)).json() == project
    result, cold = analyze(client, route, project, asset)
    print(label, "video refinement ready", cold["seconds"], flush=True)
    phrase = result["transcription"]
    warm = None
    if label in ("second", "bass-pick"):
        again, warm = analyze(client, route, project, asset)
        assert [(note_tuple(n), n["onset_us"], n["offset_us"]) for n in again["transcription"]["notes"]] == [
            (note_tuple(n), n["onset_us"], n["offset_us"]) for n in phrase["notes"]
        ]
    preview_url = f"{route}/analyses/{result['id']}/phrase-preview"
    preview = checked(client.get(preview_url)).json()
    row = {
        "input": "approximate_gp" if source else "own_video_draft",
        "media_seconds": media_seconds,
        "cold": cold,
        "warm": warm,
        "cancel": cancellation,
        "recognition": phrase.get("recognition"),
        "notes": len(phrase["notes"]),
        "review_points": len(preview["review_points"]),
        "fragments": metrics(case, clips, phrase, preview["review_points"]),
        "apply": preview.get("can_apply"),
    }
    if not preview["can_apply"]:
        row["apply_error"] = preview["apply_error"]
        return project, row
    prior = project
    preview, project = choose_review(client, preview_url, project, preview, phrase, clips)
    row["reference_corrected_in_review"] = project["revision"] != prior["revision"]
    applied = command(client, project, "phrase_apply", analysis_id=result["id"], version=preview["version"])
    undone = command(client, applied, "undo")
    assert undone["events"] == project["events"] and undone["score"] == project["score"]
    restored = command(client, undone, "redo")
    assert restored["events"] == applied["events"] and restored["score"] == applied["score"]
    assert [e for e in restored["events"] if e["track"] != project["selected_track"]] == [
        e for e in project["events"] if e["track"] != project["selected_track"]
    ]
    if source:
        directory = client.app.state.projects.directory(project["id"])
        assert digest(directory / "original.gp") == digest(source)
    row["exports"] = exports(client, restored, output / f"{label}-refined.gp")
    row["undo_redo"] = True
    return restored, row


def main():
    import sys

    if sys.argv[1:2] == ["--matrix"]:
        from benchmarks.transcription_matrix import main as matrix

        return matrix(sys.argv[2:])

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "inputs", "media-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--video-only", action="store_true")
    parser.add_argument("--own-draft", action="store_true", help="Refine the draft created from MP4")
    parser.add_argument("--classic", action="store_true", help="Use classic recording-only analysis")
    args = parser.parse_args()
    media, output = args.media_root.resolve(strict=True), args.output.resolve()
    inputs = Inputs.model_validate(read(args.inputs))
    groups = validate_inputs(Dataset.model_validate(read(args.dataset)), inputs, media, digest(args.dataset))
    models = model_availability()
    if not args.classic and not all(models.values()):
        raise RuntimeError(f"Install the optional audio and hand models first ({models})")
    output.mkdir(parents=True, exist_ok=False)
    projects = output / "projects"
    results = {"dataset_sha256": digest(args.dataset), "inputs_sha256": digest(args.inputs), "cases": {}}
    case_map = {c.id: c for c in inputs.cases}
    for label in args.cases or [*case_map, "five", "six"]:
        row = results["cases"][label] = {}
        case = case_map.get(label)
        try:
            if case:
                clips = groups[case.source_sha256]
                video = media / clips[0].source.relative_path
                tuning = next(name for name, strings in TUNINGS.items() if strings == clips[0].tuning)
            else:
                (video,) = (media / "video-test").glob(label + "*.mp4")
                tuning = "half-step"
            with connect(projects) as client:
                project, video_only, phrase, points = recording_only(
                    client, projects, label, video, tuning, output, not args.classic
                )
                row.update(video_only=video_only, video_project=project["id"])
                if case:
                    video_only["fragments"] = metrics(case, clips, phrase, points)
                    if not (args.video_only or args.classic) and case.calibrations:
                        source = (
                            case.draft_gp.checked_path(media)
                            if case.draft_gp and not args.own_draft
                            else None
                        )
                        project, row["refinement"] = refine(
                            client, label, source, case, clips, video, project, output
                        )
                else:
                    (reference,) = (media / "tab-test" / "try-version").glob(label + "*.gp")
                    video_only["chords"] = group_metrics(
                        reference_groups(import_gp(reference.read_bytes())), predicted_groups(phrase)
                    )
            with connect(projects) as client:
                reopened = checked(client.get(f"{API}/projects/{project['id']}")).json()
                assert all(reopened[key] == project[key] for key in ("events", "anchors", "score"))
            row["reopened"] = True
            print(label, "complete", flush=True)
        except Exception as error:  # noqa: BLE001 -- retain per-recording failures and continue the run.
            row["error"] = str(error) or type(error).__name__
            print(label, "failed", row["error"], flush=True)
        report = output / "report.tmp"
        report.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        report.replace(output / "report.json")
    if any("error" in row for row in results["cases"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
