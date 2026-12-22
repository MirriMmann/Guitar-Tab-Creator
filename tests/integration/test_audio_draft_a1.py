"""Audio-first preview must be bounded, local and not create a project."""

import base64
import hashlib
import io
import time
import wave
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tab_refiner.api import create_app
from tab_refiner.audio import ALGORITHM
from tab_refiner.fusion import TRANSCRIPTION_VERSION
from tab_refiner.gp import import_gp
from tab_refiner.research_partial_ledger import decode_ledger


def recording():
    rate = 44100
    samples = np.zeros(rate * 2, dtype=np.float32)
    for i, pitch in enumerate([64, 67, 69]):
        t = np.arange(round(rate * 0.35)) / rate
        start = round(rate * (0.125 + 0.5 * i))
        samples[start : start + len(t)] = 0.5 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes((samples * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def test_preview_and_explicit_import(tmp_path):
    app = create_app(tmp_path / "library")
    headers = {"Authorization": f"Bearer {app.state.token}"}
    with TestClient(app, base_url="http://127.0.0.1:8765", headers=headers) as client:
        before = client.get("/api/v1/projects").json()
        data = recording()
        response = client.post(
            "/api/v1/audio-draft?bpm=120&tuning=standard", content=data, headers={"Content-Type": "audio/wav"}
        )
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["provisional"] is True
        assert report["recognizer"] == TRANSCRIPTION_VERSION
        assert abs(report["origin_us"] - 125_000) <= 20_000
        assert report["gp_roundtrip_verified"] is True
        gp = base64.b64decode(report["gp_base64"], validate=True)
        score = import_gp(gp)
        assert [n["base_midi"] for n in score["events"] if not n["tie"]] == [64, 67, 69]
        assert client.get("/api/v1/projects").json() == before
        created = client.post("/api/v1/projects", files={"file": ("audio-draft.gp", gp)})
        assert created.status_code == 200
        assert len(client.get("/api/v1/projects").json()) == len(before) + 1


def test_invalid_and_unauthorized_request_does_not_create_project(tmp_path):
    app = create_app(tmp_path / "library")
    headers = {"Authorization": f"Bearer {app.state.token}", "Content-Type": "audio/wav"}
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        route = "/api/v1/audio-draft?bpm=120&tuning=standard"
        assert client.post(route, content=b"broken").status_code == 401
        assert client.post(route, content=b"broken", headers=headers).status_code == 422
        assert (
            client.post(
                route, content=b"broken", headers={**headers, "Origin": "https://example.com"}
            ).status_code
            == 403
        )
        assert (
            client.post(route.replace("120", "999"), content=recording(), headers=headers).status_code == 422
        )
        assert client.get("/api/v1/projects", headers=headers).json() == []


# A6b2b is deliberately a separate experimental API; the legacy path above
# remains unchanged. Real recognizer/GP/SQLite, no mock-generated preview.
RESEARCH = "/api/v1/research/audio-draft"


def test_research_preview_and_commit_bind_exact_recording_to_project(tmp_path):
    root = tmp_path / "library"
    app = create_app(root)
    headers = {"Authorization": f"Bearer {app.state.token}"}
    wav = recording()
    with TestClient(app, base_url="http://127.0.0.1:8765", headers=headers) as client:
        before = set(root.iterdir())
        response = client.post(
            RESEARCH + "/preview?bpm=120&tuning=standard", content=wav, headers={"Content-Type": "audio/wav"}
        )
        assert response.status_code == 200, response.text
        preview = response.json()
        identifier = preview["preview_id"]
        assert str(UUID(identifier)) == identifier
        assert preview == {
            "preview_id": identifier,
            "status": "prepared",
            "observations": 3,
            "retained": 3,
            "excluded": 0,
            "subdivision": 16,
            "recognizer": ALGORITHM,
            "provisional": True,
            "write_authority": False,
        }
        assert client.get(RESEARCH + "/" + identifier).json() == preview
        assert client.get("/api/v1/projects").json() == []
        assert set(root.iterdir()) == before

        url = RESEARCH + "/" + identifier + "/commit"
        expected = {"preview_id": identifier, "status": "committed", "project_id": identifier}
        response = client.post(url)
        assert response.status_code == 200, response.text
        assert response.json() == expected
        assert client.post(url).json() == expected
        assert client.get(RESEARCH + "/" + identifier).json() == expected
        assert [p["id"] for p in client.get("/api/v1/projects").json()] == [identifier]

        folder = root / identifier
        gp = (folder / "original.gp").read_bytes()
        saved_wav = (folder / "evidence/original.wav").read_bytes()
        ledger = (folder / "evidence/partial-draft-ledger.json").read_bytes()
        assert saved_wav == wav
        checked = decode_ledger(ledger, wav, gp)
        assert len(checked["report"]["all_observations"]) == 3
        score = import_gp(gp)
        assert [n["base_midi"] for n in score["events"] if not n["tie"]] == [64, 67, 69]
        state = client.get("/api/v1/projects/" + identifier).json()
        assert state["draft_evidence"]["provisional"] is True
        assert abs(state["anchors"][0]["time_us"] - 125_000) <= 20_000
        # Source is saved, but media preparation belongs to the following slice.
        assert state["assets"] == []
    restarted = create_app(root)
    with TestClient(
        restarted,
        base_url="http://127.0.0.1:8765",
        headers={"Authorization": f"Bearer {restarted.state.token}"},
    ) as client:
        assert client.get(RESEARCH + "/" + identifier).json() == expected
        assert client.post(RESEARCH + "/" + identifier + "/commit").json() == expected
        assert [p["id"] for p in client.get("/api/v1/projects").json()] == [identifier]


def test_research_preview_requires_session_and_rejects_client_package_substitution(tmp_path):
    app = create_app(tmp_path / "library")
    auth = {"Authorization": f"Bearer {app.state.token}"}
    headers = {**auth, "Content-Type": "audio/wav"}
    route = RESEARCH + "/preview?bpm=120&tuning=standard"
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        wav = recording()
        assert client.post(route, content=wav).status_code == 401
        assert (
            client.post(route, content=wav, headers={**headers, "Origin": "https://example.com"}).status_code
            == 403
        )
        assert client.post(route, content=b"broken", headers=headers).status_code == 422
        assert client.post(route, content=wav, headers=auth).status_code == 422
        assert client.post(route.replace("120", "999"), content=wav, headers=headers).status_code == 422
        assert client.post(route, content=b"x" * (11 * 1024 * 1024 + 1), headers=headers).status_code == 413
        response = client.post(route, content=wav, headers=headers)
        assert response.status_code == 200, response.text
        identifier = response.json()["preview_id"]
        status = RESEARCH + "/" + identifier
        commit = status + "/commit"
        assert client.get(status).status_code == 401
        assert client.post(commit).status_code == 401
        assert client.post(commit, headers={**auth, "Origin": "https://example.com"}).status_code == 403
        assert (
            client.post(commit, headers=auth, json={"gp_base64": "AAAA", "write_authority": True}).status_code
            == 422
        )
        assert client.get(status, headers=auth).json()["status"] == "prepared"
        assert client.get("/api/v1/projects", headers=auth).json() == []
        assert client.post(commit, headers=auth).json()["project_id"] == identifier


def test_research_unknown_preview_and_discard_have_no_publication_effect(tmp_path):
    app = create_app(tmp_path / "library")
    auth = {"Authorization": f"Bearer {app.state.token}"}
    with TestClient(app, base_url="http://127.0.0.1:8765", headers=auth) as client:
        wrong = str(uuid4())
        assert client.get(RESEARCH + "/" + wrong).json()["status"] == "unavailable"
        assert client.post(RESEARCH + "/" + wrong + "/commit").status_code == 422
        response = client.post(
            RESEARCH + "/preview?bpm=120&tuning=standard",
            content=recording(),
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200, response.text
        identifier = response.json()["preview_id"]
        url = RESEARCH + "/" + identifier
        assert client.delete(url).status_code == 204
        assert client.get(url).json()["status"] == "unavailable"
        assert client.post(url + "/commit").status_code == 422
        assert client.get("/api/v1/projects").json() == []


def commit_recording(client, wav):
    response = client.post(
        RESEARCH + "/preview?bpm=120&tuning=standard", content=wav, headers={"Content-Type": "audio/wav"}
    )
    assert response.status_code == 200, response.text
    identifier = response.json()["preview_id"]
    response = client.post(RESEARCH + "/" + identifier + "/commit")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "committed"
    return identifier


def original_media_url(identifier):
    return "/api/v1/projects/" + identifier + "/research/original-media"


def await_original_media(client, url, target):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get(url)
        assert response.status_code == 200, response.text
        state = response.json()
        if state["status"] == target:
            return state
        if state["status"] in ("unavailable", "ready"):
            pytest.fail(f"Unexpected terminal media status: {state}")
        time.sleep(0.05)
    pytest.fail(f"Original media did not reach {target}: {state}")


def test_original_media_is_exact_saved_wav_and_replay_is_idempotent(tmp_path):
    root = tmp_path / "library"
    app = create_app(root)
    wav = recording()
    with TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": f"Bearer {app.state.token}"}
    ) as client:
        identifier = commit_recording(client, wav)
        url = original_media_url(identifier)
        project_url = "/api/v1/projects/" + identifier
        original = client.get(project_url).json()
        assert client.get(url).json()["status"] == "not_prepared"
        assert client.get(project_url).json() == original
        response = client.post(url)
        assert response.status_code == 200, response.text
        asset_id = response.json()["asset_id"]
        assert str(UUID(asset_id)) == asset_id
        duplicate = client.post(url)
        assert duplicate.status_code == 200, duplicate.text
        assert duplicate.json()["asset_id"] == asset_id
        ready = await_original_media(client, url, "ready")
        assert ready["asset_id"] == asset_id
        assert client.post(url).json() == ready
        state = client.get(project_url).json()
        assert len(state["assets"]) == 1
        asset = state["assets"][0]
        assert asset["id"] == asset_id and asset["status"] == "ready"
        assert asset["source_sha256"] == hashlib.sha256(wav).hexdigest()
        assert asset["has_audio"] is True and asset["has_video"] is False
        assert client.get(project_url + "/assets/" + asset_id + "/file/source").content == wav
        assert client.get(project_url + "/assets/" + asset_id + "/file/audio").status_code == 200
        assert (root / identifier / "evidence/original.wav").read_bytes() == wav
        assert state["draft_evidence"] == original["draft_evidence"]
        assert state["score"] == original["score"]
        assert len(client.get(project_url + "/jobs").json()) == 1
    restarted = create_app(root)
    with TestClient(
        restarted,
        base_url="http://127.0.0.1:8765",
        headers={"Authorization": f"Bearer {restarted.state.token}"},
    ) as client:
        assert client.get(url).json() == ready
        assert client.post(url).json() == ready
        assert len(client.get(project_url + "/jobs").json()) == 1


def test_failed_media_processing_preserves_score_and_retry_reuses_asset(tmp_path, monkeypatch):
    from tab_refiner import api

    root = tmp_path / "library"
    app = create_app(root)
    wav = recording()
    actual = api.prepare_media

    def fail(*args, **kwargs):
        raise ValueError("injected media preparation failure")

    with TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": f"Bearer {app.state.token}"}
    ) as client:
        identifier = commit_recording(client, wav)
        url = original_media_url(identifier)
        project_url = "/api/v1/projects/" + identifier
        original = client.get(project_url).json()
        monkeypatch.setattr(api, "prepare_media", fail)
        response = client.post(url)
        assert response.status_code == 200, response.text
        asset_id = response.json()["asset_id"]
        failed = await_original_media(client, url, "unavailable")
        assert failed["asset_id"] == asset_id
        state = client.get(project_url).json()
        assert state["score"] == original["score"]
        assert state["draft_evidence"] == original["draft_evidence"]
        assert (root / identifier / "evidence/original.wav").read_bytes() == wav
        assert len(state["assets"]) == 1
        monkeypatch.setattr(api, "prepare_media", actual)
        response = client.post(url)
        assert response.status_code == 200, response.text
        assert response.json()["asset_id"] == asset_id
        assert await_original_media(client, url, "ready")["asset_id"] == asset_id
        assert len(client.get(project_url).json()["assets"]) == 1
        jobs = client.get(project_url + "/jobs").json()
        assert len(jobs) == 2
        assert {j["status"] for j in jobs} == {"failed", "completed"}


def test_registration_gap_after_restart_does_not_duplicate_original_asset(tmp_path, monkeypatch):
    root = tmp_path / "library"
    app = create_app(root)
    wav = recording()

    def fail_start(*args, **kwargs):
        raise OSError("injected job registration failure")

    with TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": f"Bearer {app.state.token}"}
    ) as client:
        identifier = commit_recording(client, wav)
        url = original_media_url(identifier)
        project_url = "/api/v1/projects/" + identifier
        monkeypatch.setattr(app.state.jobs, "start", fail_start)
        response = client.post(url)
        assert response.status_code in (200, 500), response.text
        assets = client.get(project_url).json()["assets"]
        assert len(assets) == 1
        asset_id = assets[0]["id"]
        assert client.get(project_url + "/jobs").json() == []
        assert (root / identifier / "evidence/original.wav").read_bytes() == wav
    restarted = create_app(root)
    with TestClient(
        restarted,
        base_url="http://127.0.0.1:8765",
        headers={"Authorization": f"Bearer {restarted.state.token}"},
    ) as client:
        assert client.get(url).json()["status"] == "unavailable"
        response = client.post(url)
        assert response.status_code == 200, response.text
        assert response.json()["asset_id"] == asset_id
        assert await_original_media(client, url, "ready")["asset_id"] == asset_id
        assert len(client.get(project_url).json()["assets"]) == 1
        assert len(client.get(project_url + "/jobs").json()) == 1


def test_original_media_refuses_damaged_evidence_and_client_substitution(tmp_path):
    root = tmp_path / "library"
    app = create_app(root)
    auth = {"Authorization": f"Bearer {app.state.token}"}
    wav = recording()
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        client.headers.update(auth)
        identifier = commit_recording(client, wav)
        url = original_media_url(identifier)
        project_url = "/api/v1/projects/" + identifier
        original = client.get(project_url).json()
        assert client.post(url, headers={"Origin": "https://example.com"}).status_code == 403
        assert client.post(url, content=wav, headers={"Content-Type": "audio/wav"}).status_code == 422
        client.headers.pop("Authorization")
        assert client.get(url).status_code == 401
        assert client.post(url).status_code == 401
        client.headers.update(auth)
        (root / identifier / "evidence/original.wav").write_bytes(b"damaged")
        assert client.get(url).json()["status"] == "unavailable"
        assert client.post(url).status_code == 422
        assert client.get(project_url).json() == original
        assert client.get(project_url + "/jobs").json() == []


def test_ordinary_project_cannot_use_original_media_route(tmp_path):
    app = create_app(tmp_path / "library")
    with TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": f"Bearer {app.state.token}"}
    ) as client:
        project = client.post("/api/v1/example").json()
        identifier = project["id"]
        url = original_media_url(identifier)
        assert client.get(url).json()["status"] == "not_applicable"
        assert client.post(url).status_code == 422
        assert client.get("/api/v1/projects/" + identifier).json()["assets"] == []


def test_wav_mp4_and_project_share_attacks_and_recording_origin(tmp_path):
    from threading import Event

    from tab_refiner.audio import AudioConfig, analyze_asset, instrument_fmin
    from tab_refiner.audio_draft import audio_draft
    from tab_refiner.media import binaries, run_process
    from tab_refiner.phrase_preview import extract_video_phrase, phrase_preview

    wav = recording()
    audio = tmp_path / "performance.wav"
    audio.write_bytes(wav)
    video = tmp_path / "delayed.mp4"
    cancel = Event()
    ffmpeg, _ = binaries()
    # MP4 with a video clock that begins before its audio stream.
    run_process(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=64x64:r=20:d=2.5",
            "-itsoffset",
            "0.35",
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(video),
        ],
        cancel,
    )
    manual = audio_draft(wav, 120, "standard")
    alternate_tempo = audio_draft(wav, 80, "standard")
    phrase, track = extract_video_phrase(video, "standard")
    preview = phrase_preview(phrase, track, 24, 120)
    assert manual["origin_us"] == alternate_tempo["origin_us"]
    assert abs(manual["origin_us"] - 125_000) <= 20_000
    assert abs(preview["start_us"] - manual["origin_us"] - 350_000) <= 10_000

    def attacks(gp):
        return [
            (n["base_midi"], n["string"], n["fret"])
            for n in import_gp(base64.b64decode(gp))["events"]
            if not n["tie"]
        ]

    assert attacks(manual["gp_base64"]) == attacks(preview["gp_base64"])
    assert attacks(manual["gp_base64"]) == attacks(alternate_tempo["gp_base64"])
    asset = {
        "channels": 1,
        "scale": 1,
        "offset_us": 0,
        "duration_us": 2_500_000,
        "source_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
    }
    config = AudioConfig(fmin=instrument_fmin(track["tuning"]))
    project = analyze_asset(video, asset, config, 0, asset["duration_us"], cancel, lambda *_: None)
    assert [round(o["midi"]) for o in project["observations"]] == [n["midi"] for n in phrase["notes"]]
    assert [o["onset_us"] for o in project["observations"]] == [n["onset_us"] for n in phrase["notes"]]


def test_historical_research_short_window_remains_replayable():
    from tab_refiner.audio_draft import TUNINGS, read_draft_items, render_gp
    from tab_refiner.research_partial_grid import partial_grid
    from tab_refiner.research_partial_ledger import encode_ledger

    wav = recording()
    items = read_draft_items(wav, 120, "standard", legacy=True)
    assert [item["midi"] for item in items] == [64, 67, 69]
    report = partial_grid(items, TUNINGS["standard"], 24, 0, 120, 0)
    gp = base64.b64decode(render_gp(report["grid"])["data"], validate=True)
    ledger = decode_ledger(encode_ledger(report, wav, gp), wav, gp)
    assert ledger["recognizer"] == "short-window-yin-r1"
    assert ledger["report"] == report
