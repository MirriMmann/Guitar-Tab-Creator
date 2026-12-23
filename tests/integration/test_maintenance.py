import os
import subprocess
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tab_refiner.api import create_app
from tab_refiner.gp import ROOT, import_gp
from tab_refiner.maintenance import CleanupRequest, clean_storage, storage_usage
from tab_refiner.project import Conflict, Projects


@pytest.fixture
def library(tmp_path):
    gp = (ROOT / "tests/fixtures/stage0/reference.gp").read_bytes()
    score = import_gp(gp)
    store = Projects(tmp_path / "projects")
    states = [store.create(score, gp, name, "draft.gp") for name in ("Remove", "Keep")]
    return store, states


def selection(state):
    return {"id": state["id"], "revision": state["revision"]}


def cached_asset(store, state):
    asset = store.directory(state["id"]) / "assets" / str(uuid4())
    asset.mkdir()
    (asset / "source.wav").write_bytes(b"original media")
    for name in ("analysis-cache", "vision-cache", "auto-hand-cache", "model-evidence-cache"):
        (asset / name).mkdir()
        (asset / name / "cached.json").write_bytes(b"cached features")
    return asset


def test_cache_cleanup_preserves_sources_history_exports_and_saved_analyses(library):
    store, (state, _) = library
    asset = cached_asset(store, state)
    folder = store.directory(state["id"])
    (folder / "analyses").mkdir()
    saved = folder / "analyses/saved.json"
    saved.write_bytes(b"finished report")
    exported = folder / "exports/kept.gp"
    exported.write_bytes(b"user export")
    original = (folder / "original.gp").read_bytes()
    assert storage_usage(store)["cache_bytes"] == len(b"cached features") * 4
    result = clean_storage(store, CleanupRequest(action="cache"))
    assert result["removed_bytes"] == len(b"cached features") * 4
    assert not result["deleted_project_ids"]
    assert (asset / "source.wav").read_bytes() == b"original media"
    assert (folder / "original.gp").read_bytes() == original
    assert saved.exists() and exported.exists() and store.get(state["id"]) == state
    assert storage_usage(store)["cache_bytes"] == 0


def test_only_explicitly_selected_project_is_deleted(library, tmp_path):
    store, (state, keep) = library
    outside = tmp_path / "original.gp"
    outside.write_bytes(b"external original")
    cached_asset(store, state)
    folder = store.directory(state["id"])
    result = clean_storage(store, CleanupRequest(action="projects", projects=[selection(state)]))
    assert result["deleted_project_ids"] == [state["id"]]
    assert result["removed_bytes"] > 0 and not folder.exists()
    assert store.get(keep["id"]) == keep and outside.read_bytes() == b"external original"


@pytest.mark.parametrize("action", ["cache", "projects"])
def test_cleanup_refuses_active_jobs(library, action):
    store, (state, _) = library
    asset = cached_asset(store, state)
    store.put_job(state["id"], {"id": str(uuid4()), "status": "queued"})
    with pytest.raises(Conflict):
        clean_storage(
            store, CleanupRequest(action=action, projects=[selection(state)] if action == "projects" else [])
        )
    assert (asset / "analysis-cache/cached.json").exists()
    assert store.get(state["id"]) == state


def test_all_revisions_are_checked_before_any_deletion(library):
    store, (state, other) = library
    changed = store.change(
        other["id"], 0, str(uuid4()), {"kind": "rename"}, lambda s: {**s, "name": "Changed"}, "Rename"
    )
    with pytest.raises(Conflict):
        clean_storage(store, CleanupRequest(action="projects", projects=[selection(state), selection(other)]))
    assert store.get(state["id"]) == state and store.get(other["id"]) == changed


def test_paths_and_duplicate_canonical_ids_are_rejected(library):
    store, (state, _) = library
    with pytest.raises(ValidationError):
        CleanupRequest(action="projects", projects=[{"id": "../outside", "revision": 0}])
    with pytest.raises(ValueError):
        clean_storage(
            store,
            CleanupRequest(
                action="projects",
                projects=[selection(state), {**selection(state), "id": state["id"].upper()}],
            ),
        )
    with pytest.raises(ValueError):
        clean_storage(store, CleanupRequest(action="projects"))
    assert store.get(state["id"]) == state


def test_real_directory_link_never_traverses_outside_storage(library, tmp_path):
    store, (state, _) = library
    asset = cached_asset(store, state)
    outside = tmp_path / "external"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("keep", encoding="utf8")
    link = asset / "analysis-cache" / "outside"
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True, capture_output=True
        )
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        for action in ("cache", "projects"):
            with pytest.raises(ValueError):
                clean_storage(
                    store,
                    CleanupRequest(
                        action=action, projects=[selection(state)] if action == "projects" else []
                    ),
                )
        assert sentinel.read_text(encoding="utf8") == "keep"
        assert (asset / "analysis-cache/cached.json").exists()
        item = next(p for p in storage_usage(store)["projects"] if p["id"] == state["id"])
        assert not item["cleanable"]
    finally:
        if link.is_symlink():
            link.unlink()
        else:
            link.rmdir()  # Remove the checked test junction itself, never its target.


def test_storage_api_requires_session_and_keeps_other_projects(library):
    store, (state, keep) = library
    app = create_app(store.root)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        body = {"action": "projects", "projects": [selection(state)]}
        assert client.post("/api/v1/storage/cleanup", json=body).status_code == 401
        client.headers.update(
            {"Authorization": f"Bearer {app.state.token}", "Origin": "http://127.0.0.1:8765"}
        )
        assert len(client.get("/api/v1/storage/usage").json()["projects"]) == 2
        assert client.post("/api/v1/storage/cleanup", json=body).status_code == 200
        assert [p["id"] for p in client.get("/api/v1/projects").json()] == [keep["id"]]
