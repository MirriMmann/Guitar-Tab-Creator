"""Private prediction capture for issue 16. The worker never receives the reference manifest."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from time import monotonic


def rss():
    """Resident bytes for this process. Subprocesses are excluded."""
    if sys.platform == "win32":
        import ctypes as ct

        # PROCESS_MEMORY_COUNTERS contains two DWORDs followed by eight SIZE_Ts.
        class Counters(ct.Structure):
            _fields_ = [("cb", ct.c_ulong), ("faults", ct.c_ulong), ("sizes", ct.c_size_t * 8)]

        info = Counters()
        info.cb = ct.sizeof(info)
        if ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(info), info.cb):
            return info.sizes[1]
    if sys.platform.startswith("linux"):
        import os

        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return None


class Measure:
    def __enter__(self):
        from threading import Event, Thread

        self.done = Event()
        self.peak = rss()

        def sample():
            while not self.done.wait(0.1):
                self.peak = max(self.peak or 0, rss() or 0) or None

        self.worker = Thread(target=sample, daemon=True)
        self.worker.start()
        self.start = monotonic()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.worker.join()
        self.seconds = round(monotonic() - self.start, 3)
        self.peak = max(self.peak or 0, rss() or 0) or None


def snapshot(phrase, preview, interval, **more):
    from tab_refiner import audio, fusion

    models = more.pop("models", phrase.get("models") or {})
    return dict(
        seconds=interval.seconds,
        peak_process_rss=interval.peak,
        algorithms={
            "audio": getattr(audio, "ALGORITHM", None),
            "fusion": fusion.ALGORITHM,
            "phrase": phrase.get("algorithm"),
        },
        recognition=phrase.get("recognition"),
        models={
            k: {
                field: (models.get(k) or {}).get(field)
                for field in ("status", "algorithm", "model_sha256", "cache_hit")
            }
            for k in ("audio", "hand")
        },
        notes=phrase["notes"],
        queue=preview["review_points"],
        rhythm={k: preview.get(k) for k in ("bpm", "subdivision", "anchors", "timing_metrics")},
        **more,
    )


@contextmanager
def trace_candidates():
    """Observe the full search input before the UI limits the list of alternatives."""
    from unittest.mock import patch

    from tab_refiner import fusion

    candidates = {}
    search = fusion.search_paths

    def observe(segments, *args, **kwargs):
        for seg in segments:
            if "observation_id" not in seg:
                continue
            candidates[seg["observation_id"]] = [
                {key: v[key] for key in ("midi", "string", "fret")}
                for v in seg["candidates"]
                if v["kind"] == "note"
            ]
        return search(segments, *args, **kwargs)

    with patch.object(fusion, "search_paths", observe):
        yield candidates


def attach_candidates(phrase, candidates):
    for note in phrase["notes"]:
        note["search_candidates"] = candidates[note["observation_id"]]


def capture(spec, directory, own, gp, repeat):
    from benchmarks.librosa_comparison import read
    from benchmarks.workstation_acceptance import API, analyze, checked, command, connect, wait_job

    video = Path(spec["video"])
    library = directory / "library"
    with connect(library) as client:
        with Measure() as clock, trace_candidates() as candidates:
            preview = checked(
                client.post(
                    API + "/recording-preview",
                    params={"tuning": spec["tuning"], "local_models": True, "name": video.name},
                    content=video.read_bytes(),
                    headers={"Content-Type": "video/mp4"},
                )
            ).json()
        pid = preview["preview_id"]
        phrase = read(library / ".recording-previews" / pid / "preview.json")["phrase"]
        attach_candidates(phrase, candidates)
        yield "mp4", snapshot(phrase, preview, clock, cache="fresh_library")
        if own:
            checked(
                client.post(f"{API}/recording-preview/{pid}/commit", json={"version": preview["version"]})
            )
            project = checked(client.get(f"{API}/projects/{pid}")).json()
            yield from refined(client, project, spec, "video", repeat, command, analyze, checked)
        if gp:
            with Path(spec["draft"]).open("rb") as stream:
                project = checked(
                    client.post(API + "/projects", files={"file": (stream.name, stream)})
                ).json()
            route = f"{API}/projects/{project['id']}"
            with video.open("rb") as stream:
                job = checked(client.post(route + "/media", files={"file": (video.name, stream)})).json()
            wait_job(client, route, job, lambda item: item["status"] == "completed")
            project = checked(client.get(route)).json()
            yield from refined(client, project, spec, "draft", repeat, command, analyze, checked)


def refined(client, project, spec, mode, repeat, command, analyze, checked):
    from benchmarks.workstation_acceptance import API

    route = f"{API}/projects/{project['id']}"
    asset = project["assets"][0]["id"]
    if project["selected_track"] != spec["track"]:
        project = command(client, project, "track", track=spec["track"])
    for line in spec["calibrations"]:
        project = command(client, project, "calibration", **{**line, "asset_id": asset})
    for suffix in ["", "_repeat"] if repeat else [""]:
        with Measure() as clock, trace_candidates() as candidates:
            result, stats = analyze(client, route, project, asset)
            preview = checked(client.get(f"{route}/analyses/{result['id']}/phrase-preview")).json()
        frames = ((result.get("fusion") or {}).get("automatic_hand") or {}).get("frames", [])
        if not suffix:
            state = client.app.state.projects.get(project["id"])
            yield mode + "_no_video", replay(state, result, False)
        if candidates:
            attach_candidates(result["transcription"], candidates)
        yield (
            mode + suffix,
            snapshot(
                result["transcription"],
                preview,
                clock,
                models=result.get("models"),
                tracking=stats["tracking"],
                geometry=stats.get("geometry"),
                hand_samples=len(frames),
                hand_weighted_samples=sum(bool(f.get("weight")) for f in frames),
                cache="repeat" if suffix else "fresh_project",
            ),
        )


def replay(state, analysis, visual):
    """Re-run only position selection, holding the audio, prior and synchronization fixed."""
    from threading import Event

    from tab_refiner import fusion
    from tab_refiner.phrase_preview import phrase_preview

    models = dict(analysis.get("models") or {})
    evidence = analysis.get("fusion") if visual else None
    if not visual:
        models.pop("hand", None)
    with Measure() as timer, trace_candidates() as candidates:
        phrase = fusion.recording_phrase(
            state,
            analysis["features"],
            analysis,
            fusion.AnalysisConfig.model_validate(analysis["config"]),
            Event(),
            analysis["range"]["start_us"],
            analysis["range"]["end_us"],
            evidence,
            models.get("audio"),
        )
        track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
        preview = phrase_preview(phrase, track, state["fret_count"])
    for note in phrase["notes"]:
        note["search_candidates"] = candidates[note["observation_id"]]
    frames = ((evidence or {}).get("automatic_hand") or {}).get("frames", [])
    return snapshot(
        phrase,
        preview,
        timer,
        models=models,
        hand_samples=len(frames),
        cache="selection_replay",
        hand_weighted_samples=sum(bool(f.get("weight")) for f in frames),
    )


def cached(spec, case, archive):
    from benchmarks.librosa_comparison import read
    from benchmarks.recording_evaluation import BoundFile

    state = spec["state"]
    analysis = read(BoundFile.model_validate(spec["analysis"]).checked_path(archive))
    asset = next(a for a in state["assets"] if a["id"] == analysis["asset_id"])
    if asset["source_sha256"] != case["video"]["sha256"] or state["id"] != analysis["project_id"]:
        raise ValueError("Wrong archived input or project revision")
    yield "replay_no_video", replay(state, analysis, False)
    yield "replay_video", replay(state, analysis, True)


def windows(spec, release):
    import subprocess

    runner = release / "runtime" / "python" / "python.exe"
    run = subprocess.run(
        [
            str(runner),
            "-I",
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).resolve()),
            str(release),
            spec["video"],
            spec["tuning"],
        ],
        cwd=release,
        capture_output=True,
        encoding="utf8",
        timeout=360,
        check=False,
    )
    if run.returncode:
        raise RuntimeError(run.stderr[-1200:])
    result = json.loads(run.stdout)
    result["release"] = release.name
    return result


if __name__ == "__main__":
    # Leave the development tree off the embedded interpreter's import path.
    release_path = Path(sys.argv[1]).resolve(strict=True)
    import os

    # Same trusted runtime and AppContainer settings as packaging/windows/entry.py.
    os.environ.update(
        TAB_REFINER_APP_ROOT=str(release_path),
        TAB_REFINER_NODE=str(release_path / "runtime/node/node.exe"),
        TAB_REFINER_FFMPEG=str(release_path / "runtime/media/ffmpeg.exe"),
        TAB_REFINER_FFPROBE=str(release_path / "runtime/media/ffprobe.exe"),
        TAB_REFINER_DECODER_APPCONTAINER="1",
    )
    sys.path.insert(0, str(release_path / "src"))
    from tab_refiner import phrase_preview

    if not Path(phrase_preview.__file__).resolve().is_relative_to(release_path):
        raise RuntimeError("Expected installed engine")
    with Measure() as timer, trace_candidates() as candidates:
        detected, track = phrase_preview.extract_video_phrase(
            Path(sys.argv[2]), sys.argv[3], local_models=True
        )
        rendered = phrase_preview.phrase_preview(detected, track, 24)
    attach_candidates(detected, candidates)
    print(json.dumps(snapshot(detected, rendered, timer, cache="fresh_process")))
