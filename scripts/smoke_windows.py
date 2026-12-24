"""Exercise the actual installed offline runtime, never the workspace backend."""

import argparse
import http.cookiejar
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from uuid import uuid4

from tab_refiner.session import read_session, request_ticket

ROOT = Path(__file__).resolve().parents[1]


def run(args, **kwargs):
    result = subprocess.run(
        list(map(str, args)),
        capture_output=True,
        timeout=900,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW,
        **kwargs,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace") + result.stdout.decode(errors="replace"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", type=Path)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--uninstall", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/reports/stage6-package-smoke.json")
    args = parser.parse_args()
    latest = json.loads((ROOT / "artifacts/stage6/latest.json").read_text(encoding="utf8"))
    installed = (args.installed or ROOT / ".local/stage6-smoke-install").resolve()
    if args.install:
        run([ROOT / latest["installer"], "--quiet", "--no-shortcuts", "--dir=" + str(installed)])
    bundle = installed / (installed / "current.txt").read_text().strip()
    if not bundle.resolve().is_relative_to(installed):
        raise ValueError("Неверная папка установленной версии")
    (ROOT / ".local").mkdir(exist_ok=True)
    data = Path(tempfile.mkdtemp(prefix="stage6-package-", dir=ROOT / ".local"))
    env = {
        **os.environ,
        "PATH": str(Path(os.environ["SystemRoot"]) / "System32"),
        "TAB_REFINER_DATA": str(data / "projects"),
        "PYTHONPATH": "Z:/must-not-be-imported",
        "HTTP_PROXY": "http://127.0.0.1:1",
        "HTTPS_PROXY": "http://127.0.0.1:1",
        "PYTHONUTF8": "1",
    }
    descriptor = data / "smoke-session.json"

    def launch():
        descriptor.unlink(missing_ok=True)
        process = subprocess.Popen(
            [
                str(bundle / "runtime/python/pythonw.exe"),
                "-I",
                "-B",
                str(bundle / "launcher.py"),
                "--headless",
                "--no-browser",
            ],
            cwd=installed,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if descriptor.exists():
                return process, json.loads(descriptor.read_text())
            if process.poll() is not None:
                raise ValueError(
                    "Bundled launcher failed: " + (data / "launcher-error.txt").read_text(encoding="utf8")
                )
            time.sleep(0.1)
        raise TimeoutError("Bundled application did not become ready")

    control, session = launch()
    url = session["url"]
    cookies = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor(cookies)
    )

    def pair_browser():
        owner = read_session(data / "projects")
        if not owner or owner["url"] != url:
            raise ValueError("Missing local launcher session")
        req = urllib.request.Request(
            url + "/api/v1/session",
            data=b"",
            method="POST",
            headers={"Origin": url, "X-Tab-Refiner-Ticket": request_ticket(url, owner["token"])},
        )
        with opener.open(req, timeout=10) as response:
            if response.status != 204:
                raise ValueError("Browser pairing failed")
        return owner["token"]

    owner_token = pair_browser()

    def request(path, body=None, raw=None, content_type=None, method=None):
        payload = raw if raw is not None else json.dumps(body).encode() if body is not None else None
        headers = {"Origin": url, "Content-Type": content_type or "application/json"}
        if path == "/api/v1/shutdown":
            headers["Authorization"] = "Bearer " + owner_token
        req = urllib.request.Request(
            url + path,
            data=payload,
            method=method,
            headers=headers,
        )
        with opener.open(req, timeout=180) as response:
            data = response.read()
            return (
                json.loads(data) if "application/json" in response.headers.get("Content-Type", "") else data
            )

    def upload(path, file):
        boundary = uuid4().hex
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{file.name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
            + file.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        return request(path, raw=body, content_type="multipart/form-data; boundary=" + boundary)

    def command(state, kind, payload):
        return request(
            f"/api/v1/projects/{state['id']}/commands",
            {
                "kind": kind,
                "payload": payload,
                "expected_revision": state["revision"],
                "idempotency_key": str(uuid4()),
            },
        )

    def wait_job(project_id, identifier):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            job = next(j for j in request(f"/api/v1/projects/{project_id}/jobs") if j["id"] == identifier)
            if job["status"] not in ("queued", "running"):
                assert job["status"] == "completed", job
                return job
            time.sleep(0.15)
        raise TimeoutError("Package background job did not complete")

    try:
        request("/")  # Verify the packaged frontend is present.
        health = request("/health")
        assert health["version"] == "0.6.0-preview.1"
        gp = data / "draft.gp"
        run([shutil.which("node"), ROOT / "scripts/create-audio-fixture.mjs", gp])
        pcm = data / "tone.wav"
        rate = 44100
        samples = [0.0] * (rate * 3)
        for i, midi in enumerate((64, 67, 69, 71)):
            for j in range(round(rate * 0.42)):
                t = j / rate
                samples[round(rate * (0.3 + i * 0.5)) + j] = (
                    math.sin(2 * math.pi * 440 * 2 ** ((midi - 69) / 12) * t)
                    * min(t / 0.005, 1, (0.42 - t) / 0.02)
                    * 0.5
                )
        with wave.open(str(pcm), "wb") as sound:
            sound.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            sound.writeframes(struct.pack(f"<{len(samples)}h", *(round(v * 32767) for v in samples)))
        state = upload("/api/v1/projects", gp)
        pid = state["id"]
        job = upload(f"/api/v1/projects/{pid}/media", pcm)
        wait_job(pid, job["id"])
        state = request(f"/api/v1/projects/{pid}")
        job = request(
            f"/api/v1/projects/{pid}/analyze",
            {
                "asset_id": state["assets"][0]["id"],
                "expected_revision": state["revision"],
                "idempotency_key": str(uuid4()),
                "config": {},
            },
        )
        finished = wait_job(pid, job["id"])
        result = request(f"/api/v1/projects/{pid}/analyses/{finished['analysis_id']}")
        view = request(f"/api/v1/projects/{pid}/analyses/{result['id']}?performance=true")["performance_view"]
        assert view["status"] == "available" and view["model"]["write_authority"] is False
        assert view["model"]["asset_id"] == state["assets"][0]["id"]
        assert request(f"/api/v1/projects/{pid}") == state
        proposal = next(p for p in result["proposals"] if p["kind"] == "pitch" and p["actionable"])
        choice = next(c for c in proposal["alternatives"] if c["string"] == 1 and c["fret"] == 0)
        state = command(
            state,
            "review",
            {
                "analysis_id": result["id"],
                "proposal_id": proposal["id"],
                "decision": "accept",
                "choice": choice,
            },
        )
        updated_analysis = request(f"/api/v1/projects/{pid}/analyses/{result['id']}?performance=true")
        assert updated_analysis["stale"] is False
        assert updated_analysis["performance_view"] == {"status": "revision_changed", "model": None}
        first = next(e for e in state["events"] if e["id"] == proposal["event_id"])
        assert first["fret"] == 0
        state = command(state, "note", {"id": first["id"], "patch": {"fret": 1}})
        state = command(state, "undo", {})
        assert next(e for e in state["events"] if e["id"] == first["id"])["fret"] == 0
        for kind, magic in (("gp", b"PK"), ("midi", b"MThd")):
            output = request(
                f"/api/v1/projects/{pid}/export/{kind}?revision={state['revision']}", method="POST"
            )
            assert output.startswith(magic)
            (
                ROOT / "artifacts/stage6" / ("installed-export." + ("gp" if kind == "gp" else "mid"))
            ).write_bytes(output)
        summary = request(f"/api/v1/projects/{pid}/export/json?revision={state['revision']}", method="POST")
        # JSON is returned as a download/octet-stream by some FileResponse versions.
        if isinstance(summary, bytes):
            summary = json.loads(summary)
        assert summary["reviews"]
        backup_id = request(f"/api/v1/projects/{pid}/backup", method="POST")["backup_id"]
        archive = data / "project.gtrproject"
        archive.write_bytes(request(f"/api/v1/projects/{pid}/backup/{backup_id}"))
        restored = upload("/api/v1/projects/restore", archive)
        assert restored["id"] != pid and restored["score"] == state["score"]
        usage = request("/api/v1/storage/usage")
        assert len(usage["projects"]) == 2
        request("/api/v1/storage/cleanup", {"action": "cache"})
        assert request(f"/api/v1/projects/{pid}")["score"] == state["score"]
        removed = request(
            "/api/v1/storage/cleanup",
            {"action": "projects", "projects": [{"id": restored["id"], "revision": restored["revision"]}]},
        )
        assert removed["deleted_project_ids"] == [restored["id"]]
        assert [p["id"] for p in request("/api/v1/projects")] == [pid]
        # Real abrupt exit while a fresh child analysis is queued/running.
        job = request(
            f"/api/v1/projects/{pid}/analyze",
            {
                "asset_id": state["assets"][0]["id"],
                "expected_revision": state["revision"],
                "idempotency_key": str(uuid4()),
                "config": {"channel": "sum", "a4": 441.0},
            },
        )
        run([Path(os.environ["SystemRoot"]) / "System32/taskkill.exe", "/PID", session["pid"], "/T", "/F"])
        control.wait(timeout=15)
        control, session = launch()
        url = session["url"]
        owner_token = pair_browser()
        request("/")
        recovered = request(f"/api/v1/projects/{pid}")
        assert recovered["score"] == state["score"] and recovered["can_undo"]
        interrupted = next(j for j in request(f"/api/v1/projects/{pid}/jobs") if j["id"] == job["id"])
        assert interrupted["status"] == "interrupted", interrupted
        report = {
            "release_id": latest["release_id"],
            "runtime_path": "installed runtime, not workspace .venv",
            "path_contains_dev_tools": False,
            "proxy": "unreachable; loopback explicitly bypassed",
            "python": request("/api/v1/diagnostics")["python"],
            "media_preparation": "passed",
            "audio_child_process": "passed",
            "manual_review_and_undo": "passed",
            "performance_view_snapshot_and_review": "passed",
            "export_gp_midi_json": "passed",
            "backup_restore": "passed",
            "cache_cleanup_preserves_project": "passed",
            "selected_project_deletion_preserves_other_projects": "passed",
            "hard_crash_recovery": "passed",
            "network_scope": "no installer download at runtime; browser outbound blocking tested separately; OS NIC not disabled",
        }
        request("/api/v1/shutdown", method="POST")
        control.wait(timeout=15)
        if args.uninstall:
            sentinel = installed / "keep-user-note.txt"
            sentinel.write_text("User-added file must survive uninstall", encoding="utf8")
            run([installed / "Uninstall.exe", "--quiet"])
            assert not (installed / "current.txt").exists()
            assert sentinel.exists() and (data / "projects" / pid / "project.sqlite").exists()
            report["uninstall_preserves_data"] = "passed"
        target = args.report
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print(json.dumps(report), flush=True)
    finally:
        if control.poll() is None:
            try:
                request("/api/v1/shutdown", method="POST")
                control.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                run(
                    [
                        Path(os.environ["SystemRoot"]) / "System32/taskkill.exe",
                        "/PID",
                        session["pid"],
                        "/T",
                        "/F",
                    ]
                )


if __name__ == "__main__":
    main()
