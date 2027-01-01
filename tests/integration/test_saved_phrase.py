"""Saved phrase versions, explicit publication, full-score export and retry recovery."""

import base64
import hashlib
import json
import subprocess
import wave
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tab_refiner import analysis as analysis_module
from tab_refiner import api as api_module
from tab_refiner import phrase_preview as phrase_preview_module
from tab_refiner import recording_preview as recording_module
from tab_refiner.analysis import analysis_path, fingerprint
from tab_refiner.api import create_app
from tab_refiner.fusion import TRANSCRIPTION_VERSION
from tab_refiner.gp import NODE, ROOT, call_worker, import_gp
from tab_refiner.media import binaries, run_process
from tab_refiner.notation_grid import uniform_score_meter
from tab_refiner.phrase_preview import phrase_preview

ORIGIN = "http://127.0.0.1:8765"


def connect(root):
    app = create_app(root)
    return TestClient(
        app, base_url=ORIGIN, headers={"Authorization": f"Bearer {app.state.token}", "Origin": ORIGIN}
    )


def ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def command(client, state, kind, payload=None, key=None):
    return client.post(
        f"/api/v1/projects/{state['id']}/commands",
        json={
            "kind": kind,
            "payload": payload or {},
            "expected_revision": state["revision"],
            "idempotency_key": key or str(uuid4()),
        },
    )


@pytest.fixture
def project_gp(tmp_path):
    path = tmp_path / "two-tracks.gp"
    subprocess.run([NODE, str(ROOT / "scripts/create-audio-fixture.mjs"), str(path)], check=True)
    return path.read_bytes()


def create(client, gp):
    return ok(client.post("/api/v1/projects", files={"file": ("source.gp", gp)}))


def note(identity, midi, string, fret, start, end, source=None, alternatives=None):
    value = {
        "observation_id": identity,
        "source_event_id": source,
        "onset_us": start,
        "offset_us": end,
        "midi": midi,
        "string": string,
        "fret": fret,
    }
    if alternatives is not None:
        value["review"] = {"reasons": ["pitch"], "alternatives": alternatives}
    return value


def save_analysis(client, project, notes, excluded=()):
    store = client.app.state.projects
    state = store.get(project["id"])
    analysis_id = str(uuid4())
    result = {
        "id": analysis_id,
        "project_id": state["id"],
        "input_revision": state["revision"],
        "input_fingerprint": fingerprint(state),
        "proposals": [],
        "range": {"start_us": 0, "end_us": 3_000_000},
        "transcription": {
            "algorithm": TRANSCRIPTION_VERSION,
            "status": "provisional",
            "notes": notes,
            "excluded": list(excluded),
        },
    }
    path = analysis_path(store.directory(state["id"]), analysis_id)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf8")
    return f"/api/v1/projects/{state['id']}/analyses/{analysis_id}/phrase-preview", analysis_id


def decision(client, route, state, identity, choice, key=None):
    return client.post(
        route,
        json={
            "expected_revision": state["revision"],
            "idempotency_key": key or str(uuid4()),
            "observation_id": identity,
            "choice": choice,
        },
    )


def attacks(score, track):
    return [
        (e["base_midi"], e["string"], e["fret"])
        for e in score["events"]
        if e["track"] == track and not e["tie"]
    ]


def test_review_reopens_and_applies_exact_version_to_selected_track(tmp_path, project_gp):
    root = tmp_path / "projects"
    with connect(root) as client:
        project = create(client, project_gp)
        # Exercise nonzero track mapping and preserving the other track's IDs and timing.
        project = ok(command(client, project, "track", {"track": 1}))
        selected = [e for e in project["events"] if e["track"] == 1]
        other = [e for e in project["events"] if e["track"] == 0]
        chosen = {"midi": 65, "string": 1, "fret": 1}
        route, analysis_id = save_analysis(
            client,
            project,
            [
                note("obs-0", 64, 1, 0, 200_000, 400_000, selected[0]["id"], [chosen]),
                note("obs-1", 67, 1, 3, 700_000, 950_000, selected[1]["id"]),
            ],
            [{"observation_id": "obs-2", "onset_us": 1_100_000, "offset_us": 1_200_000, "reason": "unknown"}],
        )
        first = ok(client.get(route))
        assert first["can_apply"], first["apply_error"]
        assert first["track_index"] == 1
        assert not first["rhythm_editable"]
        assert (
            client.post(
                route + "/rhythm",
                json={
                    "bpm": 96,
                    "meter": "3/4",
                    "expected_revision": project["revision"],
                    "idempotency_key": str(uuid4()),
                },
            ).status_code
            == 422
        )
        key = str(uuid4())
        revised = ok(decision(client, route, project, "obs-0", chosen, key))
        assert revised["reviewed"] == ["obs-0"]
        saved = revised["project"]
        assert saved["revision"] == project["revision"] + 1
        repeated = ok(decision(client, route, project, "obs-0", chosen, key))
        assert repeated["version"] == revised["version"] and repeated["project_revision"] == saved["revision"]
        assert decision(client, route, project, "obs-2", None).status_code == 409
        assert (
            decision(client, route, saved, "obs-0", {"midi": 80, "string": 1, "fret": 16}).status_code == 422
        )
        reviewed = ok(decision(client, route, saved, "obs-2", None))
        saved = reviewed["project"]
        assert reviewed["reviewed"] == ["obs-0", "obs-2"]
        assert saved["score"] == project["score"]

    with connect(root) as client:
        reopened = ok(client.get(route))
        assert reopened["version"] == reviewed["version"]
        assert reopened["score_json"] == reviewed["score_json"]
        assert reopened["choices"] == [{"observation_id": "obs-0", **chosen}]
        assert reopened["reviewed"] == reviewed["reviewed"]
        assert (
            command(
                client, saved, "phrase_apply", {"analysis_id": analysis_id, "version": first["version"]}
            ).status_code
            == 409
        )
        key = str(uuid4())
        payload = {"analysis_id": analysis_id, "version": reopened["version"]}
        applied = ok(command(client, saved, "phrase_apply", payload, key))
        assert applied["score"]["score_json"] == reopened["score_json"]
        assert [
            (e["base_midi"], e["string"], e["fret"])
            for e in applied["events"]
            if e["track"] == 1 and not e["tie"]
        ] == [
            (65, 1, 1),
            (67, 1, 3),
        ]
        assert [e for e in applied["events"] if e["track"] == 0] == other
        assert next(e for e in applied["events"] if e["track"] == 1)["id"] == selected[0]["id"]
        assert applied["score"]["tempo"] == project["score"]["tempo"]
        assert ok(command(client, saved, "phrase_apply", payload, key))["revision"] == applied["revision"]
        directory = client.app.state.projects.directory(project["id"])
        assert (directory / "original.gp").read_bytes() == project_gp
        export = f"/api/v1/projects/{project['id']}/export"
        gp = client.post(f"{export}/gp?revision={applied['revision']}")
        assert gp.status_code == 200, gp.text
        assert attacks(import_gp(gp.content), 1) == [(65, 1, 1), (67, 1, 3)]
        midi = client.post(f"{export}/midi?revision={applied['revision']}")
        expected_midi = call_worker("midi", score_json=reopened["score_json"])["data"]
        assert midi.content == base64.b64decode(expected_midi)
        assert client.get(route).status_code == 409
        undone = ok(command(client, applied, "undo"))
        assert undone["score"] == project["score"]
        assert ok(client.get(route))["choices"] == reopened["choices"]
        redone = ok(command(client, undone, "redo"))
        assert redone["score"] == applied["score"] and redone["events"] == applied["events"]


def test_locked_fields_survive_and_conflicting_version_cannot_be_applied(tmp_path, project_gp):
    with connect(tmp_path / "projects") as client:
        project = create(client, project_gp)
        old = project["events"][0]
        project = ok(
            command(client, project, "note", {"id": old["id"], "patch": {"locked_fields": ["fret", "pitch"]}})
        )
        route, analysis_id = save_analysis(
            client,
            project,
            [
                note(
                    "obs-0",
                    old["base_midi"],
                    old["string"],
                    old["fret"],
                    0,
                    450_000,
                    old["id"],
                    [{"midi": 64, "string": 1, "fret": 0}],
                ),
            ],
        )
        correct = ok(client.get(route))
        assert correct["can_apply"], correct["apply_error"]
        conflict = ok(decision(client, route, project, "obs-0", {"midi": 64, "string": 1, "fret": 0}))
        assert not conflict["can_apply"] and "Закреплённая" in conflict["apply_error"]
        rejected = command(
            client,
            conflict["project"],
            "phrase_apply",
            {"analysis_id": analysis_id, "version": conflict["version"]},
        )
        assert rejected.status_code == 422
        restored = ok(decision(client, route, conflict["project"], "obs-0", None))
        assert restored["can_apply"]
        applied = ok(
            command(
                client,
                restored["project"],
                "phrase_apply",
                {"analysis_id": analysis_id, "version": restored["version"]},
            )
        )
        event = next(e for e in applied["events"] if e["track"] == 0)
        assert event["id"] == old["id"]
        assert event["fret"] == old["fret"] and set(event["locked_fields"]) == {"fret", "pitch"}


def test_transcription_version_invalidates_saved_analysis(tmp_path, project_gp, monkeypatch):
    with connect(tmp_path / "projects") as client:
        project = create(client, project_gp)
        route, analysis_id = save_analysis(client, project, [note("obs-0", 64, 1, 0, 0, 300_000)])
        monkeypatch.setattr(analysis_module, "TRANSCRIPTION_VERSION", "future-version")
        assert ok(client.get(f"/api/v1/projects/{project['id']}/analyses/{analysis_id}"))["stale"]
        assert client.get(route).status_code == 409


@pytest.fixture
def video_data(tmp_path):
    ffmpeg, _ = binaries()
    path = tmp_path / "synthetic.mp4"
    run_process(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:r=15:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        Event(),
    )
    return path.read_bytes()


def test_video_draft_preserves_bass_tuning_and_program(tmp_path, video_data, monkeypatch):
    tuning = [43, 38, 33, 28]

    def recognize(_samples, track, _fret_count, _duration, _cancel, **_options):
        assert track["tuning"] == tuning
        return {
            "status": "provisional",
            "notes": [note("bass", 28, 4, 0, 250_000, 750_000)],
            "excluded": [],
        }, {}

    monkeypatch.setattr(phrase_preview_module, "recognize_recording", recognize)
    with connect(tmp_path / "projects") as client:
        preview = ok(
            client.post(
                "/api/v1/recording-preview?tuning=bass-standard&bpm=120&name=bass.mp4",
                content=video_data,
                headers={"Content-Type": "video/mp4"},
            )
        )
        score = import_gp(base64.b64decode(preview["gp_base64"]))
        assert score["tracks"][0]["tuning"] == tuning
        assert attacks(score, 0) == [(28, 4, 0)]
        assert json.loads(score["score_json"])["tracks"][0]["playbackinfo"]["program"] == 33


def test_video_review_restart_atomic_sync_and_idempotent_publication(tmp_path, video_data, monkeypatch):
    root = tmp_path / "projects"
    alternative = {"midi": 64, "string": 1, "fret": 0}
    phrase = {
        "algorithm": TRANSCRIPTION_VERSION,
        "status": "provisional",
        "excluded": [],
        "notes": [
            note("obs-0", 76, 1, 12, 250_000, 750_000, alternatives=[alternative]),
            note("obs-1", 67, 1, 3, 1_000_000, 1_500_000),
        ],
    }
    monkeypatch.setattr(
        api_module,
        "extract_video_phrase",
        lambda *_: (phrase, {"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": 0}),
    )
    with connect(root) as client:
        preview = ok(
            client.post(
                "/api/v1/recording-preview?tuning=standard&bpm=120&name=take.mp4",
                content=video_data,
                headers={"Content-Type": "video/mp4"},
            )
        )
        identifier = preview["preview_id"]
        route = f"/api/v1/recording-preview/{identifier}"
        assert client.get(route + "/source").content == video_data
        body = {
            "observation_id": "obs-0",
            "choice": alternative,
            "expected_version": preview["version"],
            "idempotency_key": str(uuid4()),
        }
        reviewed = ok(client.post(route, json=body))
        assert reviewed["reviewed"] == ["obs-0"]
        assert ok(client.post(route, json=body))["version"] == reviewed["version"]
        rhythm = {
            "bpm": 96,
            "meter": "3/4",
            "pickup_eighths": 1,
            "expected_version": reviewed["version"],
            "idempotency_key": str(uuid4()),
        }
        previous = reviewed
        reviewed = ok(client.post(route + "/rhythm", json=rhythm))
        assert reviewed["choices"] == previous["choices"] and reviewed["reviewed"] == previous["reviewed"]
        assert reviewed["bpm"] == 96 and reviewed["meter"] == "3/4" and reviewed["pickup_eighths"] == 1
        assert list(reviewed["addresses"].values()) == list(previous["addresses"].values())
        assert ok(client.post(route + "/rhythm", json=rhythm)) == reviewed
        assert (
            client.post(route + "/rhythm", json={**rhythm, "idempotency_key": str(uuid4())}).status_code
            == 409
        )
        assert client.post(route + "/commit", json={"version": previous["version"]}).status_code == 409
        assert ok(client.get("/api/v1/projects")) == []
    with connect(root) as client:
        loaded = ok(client.get(route))
        assert loaded == reviewed
        # A failed synchronization must not publish a partially created project.
        original = recording_module.limited_anchors
        monkeypatch.setattr(
            recording_module, "limited_anchors", lambda *_: (_ for _ in ()).throw(ValueError("sync failure"))
        )
        assert client.post(route + "/commit", json={"version": loaded["version"]}).status_code == 422
        assert ok(client.get("/api/v1/projects")) == []
        assert ok(client.get(route)) == reviewed
        monkeypatch.setattr(recording_module, "limited_anchors", original)
        receipt = ok(client.post(route + "/commit", json={"version": loaded["version"]}))
        assert receipt["project_id"] == identifier
        assert ok(client.post(route + "/commit", json={"version": loaded["version"]})) == receipt
        assert ok(client.get(route)) == receipt
        assert len(ok(client.get("/api/v1/projects"))) == 1
        project = ok(client.get(f"/api/v1/projects/{identifier}"))
        assert project["score"]["score_json"] == reviewed["score_json"]
        assert project["anchors"] == reviewed["anchors"]
        assert attacks({"events": project["events"]}, 0) == [(64, 1, 0), (67, 1, 3)]
        assert project["recording_publication"]["review"]["choices"] == reviewed["choices"]
        assert project["assets"][0]["source_sha256"] == hashlib.sha256(video_data).hexdigest()
        source = client.get(f"/api/v1/projects/{identifier}/assets/{project['assets'][0]['id']}/file/source")
        assert source.content == video_data
    with connect(root) as client:
        assert ok(client.get(route))["project_id"] == identifier
        assert len(ok(client.get("/api/v1/projects"))) == 1


def test_single_track_replacement_saves_recording_clock_and_original_score(tmp_path):
    initial = phrase_preview(
        {"status": "provisional", "notes": [note("obs-0", 64, 1, 0, 0, 500_000)], "excluded": []},
        {"tuning": [64, 59, 55, 50, 45, 40], "capo": 0},
        24,
        120,
    )
    gp = base64.b64decode(initial["gp_base64"])
    with connect(tmp_path / "projects") as client:
        project = create(client, gp)
        route, analysis_id = save_analysis(
            client,
            project,
            [
                note("obs-0", 76, 1, 12, 1_200_000, 1_950_000),
                note("obs-1", 64, 1, 0, 2_000_000, 2_800_000),
            ],
        )
        preview = ok(client.get(route))
        assert preview["can_apply"], preview["apply_error"]
        assert preview["anchors"][0]["time_us"] == 1_200_000
        assert preview["rhythm_editable"]
        selection = {
            "bpm": 90,
            "meter": "6/8",
            "pickup_eighths": 2,
            "expected_revision": project["revision"],
            "idempotency_key": str(uuid4()),
        }
        original = preview
        preview = ok(client.post(route + "/rhythm", json=selection))
        project = preview["project"]
        assert preview["version"] != original["version"] and preview["can_apply"]
        assert preview["meter"] == "6/8" and preview["bpm"] == 90
        assert ok(client.post(route + "/rhythm", json=selection))["version"] == preview["version"]
        assert (
            command(
                client, project, "phrase_apply", {"analysis_id": analysis_id, "version": original["version"]}
            ).status_code
            == 409
        )
        applied = ok(
            command(
                client, project, "phrase_apply", {"analysis_id": analysis_id, "version": preview["version"]}
            )
        )
        assert applied["score"]["score_json"] == preview["score_json"]
        assert applied["anchors"] == preview["anchors"]
        assert uniform_score_meter(json.loads(applied["score"]["score_json"])) == ("6/8", 2)
        assert applied["automatic_anchors"] == applied["anchors"]
        assert [(e["onset_us"], e["base_midi"]) for e in applied["events"] if not e["tie"]] == [
            (1_200_000, 76),
            (2_000_000, 64),
        ]
        assert (client.app.state.projects.directory(project["id"]) / "original.gp").read_bytes() == gp


def test_legacy_wav_publication_retry_has_one_receipt_and_preserves_origin(tmp_path, project_gp, monkeypatch):
    path = tmp_path / "recording.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        output.writeframes(b"\x00\x00" * 44100)
    data = path.read_bytes()
    identity = str(uuid4())
    root = tmp_path / "projects"
    route = f"/api/v1/recording-project?operation_id={identity}&origin_us=150000"

    def files():
        return {"gp": ("draft.gp", project_gp), "recording": ("recording.wav", data, "audio/wav")}

    with connect(root) as client:
        original = recording_module.limited_anchors

        def failed_sync(_):
            raise ValueError("sync unavailable")

        monkeypatch.setattr(recording_module, "limited_anchors", failed_sync)
        assert client.post(route, files=files()).status_code == 422
        assert ok(client.get("/api/v1/projects")) == []
        monkeypatch.setattr(recording_module, "limited_anchors", original)
        project = ok(client.post(route, files=files()))
        assert project["id"] == identity
        assert project["anchors"] == [{"beat": {"num": 0, "den": 1}, "time_us": 150_000}]
        assert project["assets"][0]["source_sha256"] == hashlib.sha256(data).hexdigest()
        assert ok(client.post(route, files=files())) == project
        assert client.post(route.replace("150000", "250000"), files=files()).status_code == 409
        assert len(ok(client.get("/api/v1/projects"))) == 1


@pytest.mark.parametrize("meter,pickup,bars", [("4/4", 0, 2), ("3/4", 1, 3)])
def test_recognized_track_can_extend_shared_grid_without_changing_other_notes(
    tmp_path, project_gp, meter, pickup, bars
):
    if pickup:
        raw = json.loads(import_gp(project_gp)["score_json"])
        raw["masterbars"][0].update(timesignaturenumerator=3, timesignaturedenominator=4, isanacrusis=True)
        for track in raw["tracks"]:
            voice = track["staves"][0]["bars"][0]["voices"][0]
            voice["beats"] = voice["beats"][:1]
            voice["beats"][0]["duration"] = 8
        project_gp = base64.b64decode(call_worker("export", score_json=json.dumps(raw))["data"])
    with connect(tmp_path / "projects") as client:
        project = create(client, project_gp)
        anchors = [
            {"beat": {"num": 0, "den": 1}, "time_us": 100_000},
            {"beat": {"num": 4, "den": 1}, "time_us": 2_100_000},
        ]
        project = ok(command(client, project, "sync", {"anchors": anchors}))
        other = [event for event in project["events"] if event["track"] == 1]
        route, analysis_id = save_analysis(
            client,
            project,
            [
                note("obs-0", 64, 1, 0, 250_000, 550_000),
                note("obs-1", 67, 1, 3, 2_600_000, 2_900_000),
            ],
        )
        preview = ok(client.get(route))
        assert preview["can_apply"], preview["apply_error"]
        assert preview["bar_count"] == bars and preview["anchors"] == anchors
        assert (preview["meter"], preview["pickup_eighths"]) == (meter, pickup)
        applied = ok(
            command(
                client, project, "phrase_apply", {"analysis_id": analysis_id, "version": preview["version"]}
            )
        )
        assert applied["anchors"] == anchors and applied["score"]["tempo"] == project["score"]["tempo"]
        assert [event for event in applied["events"] if event["track"] == 1] == other
        assert applied["score"]["bar_count"] == bars
        assert not applied["score"]["diagnostics"]


def test_camera_falls_back_on_black_frames_and_rejects_stale_revision(tmp_path, video_data):
    with connect(tmp_path / "projects") as client:
        initial = ok(
            client.post(
                "/api/v1/recording-preview?tuning=standard&camera=true&capo=2&bpm=120",
                content=video_data,
                headers={"Content-Type": "video/mp4"},
            )
        )
        assert initial["vision"]["status"] == "pending"
        path = f"/api/v1/recording-preview/{initial['preview_id']}"
        body = {"expected_version": initial["version"]}
        assert client.post(path + "/camera", json={**body, "number": 3}).status_code == 409
        result = ok(client.post(path + "/camera", json=body))
        assert result["vision"]["status"] == "audio"
        assert result["vision"]["reason"]
        assert result["gp_base64"] == initial["gp_base64"]
        assert ok(client.get(path))["vision"] == result["vision"]
        assert client.post(path + "/camera", json=body).status_code == 409
        score = import_gp(base64.b64decode(result["gp_base64"]))
        assert score["tracks"][0]["capo"] == 2


def test_camera_single_anchor_survives_reload_and_opens_as_editable_key(tmp_path, video_data, monkeypatch):
    from tab_refiner import preview_vision
    from tab_refiner.neck_detection import calibration_for
    from tab_refiner.vision import Calibration

    numbers = list(range(10))
    points = [[[x, 0.7], [x, 0.3]] for x in (0.1 + 1.6 * (1 - 2 ** (-n / 12)) for n in numbers)]
    proposal = {
        "numbers": numbers,
        "points": points,
        "number": None,
        "anchor": 5,
        "mirrored": False,
        "pts_us": 0,
        "width": 160,
        "height": 90,
    }
    monkeypatch.setattr(preview_vision, "detect", lambda *_: proposal)
    root = tmp_path / "projects"
    with connect(root) as client:
        initial = ok(
            client.post(
                "/api/v1/recording-preview?tuning=standard&camera=true&bpm=120",
                content=video_data,
                headers={"Content-Type": "video/mp4"},
            )
        )
        path = f"/api/v1/recording-preview/{initial['preview_id']}"
        anchor = ok(client.post(path + "/camera", json={"expected_version": initial["version"]}))
        assert anchor["vision"]["status"] == "anchor"
        assert client.get(path + "/neck.jpg").content.startswith(b"\xff\xd8")
    with connect(root) as client:
        assert ok(client.get(path))["vision"]["proposal"] == proposal
        body = {"expected_version": anchor["version"], "number": 2}
        assert client.post(path + "/camera", json=body).status_code == 422
        result = ok(client.post(path + "/camera", json={**body, "number": 8}))
        assert result["vision"]["manual"]
        assert result["vision"]["status"] == "audio"
        assert result["vision"]["supported"] == 0
        published = ok(client.post(path + "/commit", json={"version": result["version"]}))
        state = ok(client.get("/api/v1/projects/" + published["project_id"]))
        from tab_refiner.vision import load_tracking

        tracking = load_tracking(root / state["id"], state["id"])
        assert tracking["asset_id"] == state["assets"][0]["id"]
        assert any((root / state["id"] / "assets" / tracking["asset_id"] / "auto-hand-cache").glob("*.json"))
        saved = Calibration.model_validate(state["vision"]["calibrations"][0])
        assert saved.asset_id == state["assets"][0]["id"]
        assert saved.frets == calibration_for(proposal, 8, saved.asset_id, 6)[0].frets


def fragment_fixture():
    from tab_refiner.phrase_paths import fragment_plans

    notes = [note(f"obs-{i}", 64 + i, 1, i, 250000 + i * 500000, 600000 + i * 500000) for i in range(3)]
    for i, n in enumerate(notes):
        n.update(
            cost_components={"audio": 0.0},
            alternatives=[{"midi": 64 + i, "string": 2, "fret": 5 + i, "cost": 0.0}],
        )
    return {
        "status": "provisional",
        "notes": notes,
        "excluded": [],
        "fragments": fragment_plans(notes, Event()),
    }


def test_fragment_recording_decision_retry_export_and_undo(tmp_path, video_data, monkeypatch):
    root = tmp_path / "projects"
    monkeypatch.setattr(
        api_module,
        "extract_video_phrase",
        lambda *_: (fragment_fixture(), {"index": 0, "tuning": [64, 59, 55, 50, 45, 40], "capo": 0}),
    )
    with connect(root) as client:
        preview = ok(
            client.post(
                "/api/v1/recording-preview?tuning=standard&bpm=120&name=group.mp4",
                content=video_data,
                headers={"Content-Type": "video/mp4"},
            )
        )
        path = f"/api/v1/recording-preview/{preview['preview_id']}"
        assert preview["fragments"][0]["observation_id"] == "obs-0"
        body = {
            "expected_version": preview["version"],
            "idempotency_key": str(uuid4()),
            "fragment": 1,
            "observation_id": "obs-0",
            "fragment_indices": [0, 2],
        }
        revised = ok(client.post(path, json=body))
        assert ok(client.post(path, json=body))["version"] == revised["version"]
        assert client.post(path, json={**body, "fragment_indices": [1]}).status_code == 409
        assert revised["anchors"] == preview["anchors"]
        assert attacks(import_gp(base64.b64decode(revised["gp_base64"])), 0) == [
            (64, 2, 5),
            (65, 1, 1),
            (66, 2, 7),
        ]
    with connect(root) as client:
        saved = ok(client.get(path))
        assert saved["fragment_decisions"] == {"obs-0": 1}
        restored = ok(
            client.post(
                path,
                json={
                    "expected_version": saved["version"],
                    "idempotency_key": str(uuid4()),
                    "fragment": -1,
                    "observation_id": "obs-0",
                },
            )
        )
        assert restored["choices"] == [] and not restored.get("fragment_decisions")
        assert attacks(import_gp(base64.b64decode(restored["gp_base64"])), 0) == [
            (64, 1, 0),
            (65, 1, 1),
            (66, 1, 2),
        ]


def test_fragment_project_one_revision_and_undo(tmp_path, project_gp):
    with connect(tmp_path / "projects") as client:
        project = create(client, project_gp)
        fixture = fragment_fixture()
        route, analysis_id = save_analysis(client, project, fixture["notes"])
        store = client.app.state.projects
        path = analysis_path(store.directory(project["id"]), analysis_id)
        data = json.loads(path.read_text(encoding="utf8"))
        data["transcription"]["fragments"] = fixture["fragments"]
        path.write_text(json.dumps(data), encoding="utf8")
        before = ok(client.get(route))
        revised = ok(
            client.post(
                route,
                json={
                    "observation_id": "obs-0",
                    "fragment": 1,
                    "expected_revision": project["revision"],
                    "idempotency_key": str(uuid4()),
                },
            )
        )
        assert revised["project_revision"] == project["revision"] + 1 and len(revised["choices"]) == 3
        assert revised["can_apply"], revised["apply_error"]
        assert attacks(import_gp(base64.b64decode(revised["gp_base64"])), 0) == [
            (64, 2, 5),
            (65, 2, 6),
            (66, 2, 7),
        ]
        ok(command(client, revised["project"], "undo"))
        assert ok(client.get(route))["version"] == before["version"]
