"""Audio-first preview must be bounded, local and not create a project."""

import base64
import io
import wave
from uuid import UUID, uuid4

import numpy as np
from fastapi.testclient import TestClient

from tab_refiner.api import create_app
from tab_refiner.gp import import_gp
from tab_refiner.research_partial_ledger import decode_ledger


def recording():
    rate = 44100
    samples = np.zeros(rate * 2, dtype=np.float32)
    for i, pitch in enumerate([64, 67, 69]):
        t = np.arange(round(rate * .35)) / rate
        start = round(rate * (.125 + .5 * i))
        samples[start:start + len(t)] = .5 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t)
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
        response = client.post("/api/v1/audio-draft?bpm=120&tuning=standard", content=data,
                               headers={"Content-Type": "audio/wav"})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["provisional"] is True
        assert report["recognizer"] == "short-window-yin-r1"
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
        assert client.post(route, content=b"broken", headers={**headers, "Origin": "https://example.com"}).status_code == 403
        assert client.post(route.replace("120", "999"), content=recording(), headers=headers).status_code == 422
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
        response = client.post(RESEARCH + "/preview?bpm=120&tuning=standard",
                               content=wav, headers={"Content-Type": "audio/wav"})
        assert response.status_code == 200, response.text
        preview = response.json()
        identifier = preview["preview_id"]
        assert str(UUID(identifier)) == identifier
        assert preview == {
            "preview_id": identifier, "status": "prepared", "observations": 3,
            "retained": 3, "excluded": 0, "subdivision": 16,
            "recognizer": "short-window-yin-r1", "provisional": True, "write_authority": False,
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
        # Source is saved, but media preparation belongs to the following slice.
        assert state["assets"] == []
    restarted = create_app(root)
    with TestClient(restarted, base_url="http://127.0.0.1:8765",
                    headers={"Authorization": f"Bearer {restarted.state.token}"}) as client:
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
        assert client.post(route, content=wav, headers={**headers, "Origin": "https://example.com"}).status_code == 403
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
        assert client.post(commit, headers=auth, json={"gp_base64": "AAAA", "write_authority": True}).status_code == 422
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
        response = client.post(RESEARCH + "/preview?bpm=120&tuning=standard",
                               content=recording(), headers={"Content-Type": "audio/wav"})
        assert response.status_code == 200, response.text
        identifier = response.json()["preview_id"]
        url = RESEARCH + "/" + identifier
        assert client.delete(url).status_code == 204
        assert client.get(url).json()["status"] == "unavailable"
        assert client.post(url + "/commit").status_code == 422
        assert client.get("/api/v1/projects").json() == []
