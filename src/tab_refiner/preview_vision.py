"""Camera evidence for the recording preview, with no reference score or project edits."""

import hashlib
import json
import shutil
from bisect import bisect_left
from contextlib import closing
from threading import Event
from types import SimpleNamespace
from uuid import UUID, uuid5

import cv2

from .automatic_hand import analyze_hand
from .fusion import assemble_recording
from .media import probe_media, video_timestamps
from .model_runtime import hand_model
from .neck_detection import calibration_for, propose
from .video_frames import iter_indexed_frames
from .vision import TrackingConfig, run_tracking, save_calibration


def silent(*args):
    pass


def detect(source, asset, strings, onset, cancel):
    times = [t for t in asset["frames_us"] if t >= 0]
    # Seek short pairs both in the lead-in and around the first phrase.
    targets = set()
    duration = asset["duration_us"]
    for t in (0, 200000, 400000, onset - 180000, onset + 200000, duration // 3, 2 * duration // 3):
        i = bisect_left(times, max(0, t))
        if i + 1 < len(times):
            targets.update(times[i : i + 4])
            targets.update(times[i + 5 : i + 8])
    if not targets:
        return
    with closing(
        iter_indexed_frames(
            source,
            asset["source_start_us"],
            min(targets),
            max(targets),
            targets,
            cancel,
            max_width=min(960, max(2, round(1280 * asset["width"] / asset["height"]))),
            pixel_format="gray",
        )
    ) as frames:
        return propose(frames, strings)


def lost_before_music(tracking, first_attack):
    frames = tracking["frames"]
    return bool(
        frames
        and not frames[-1]["valid"]
        and any(f["valid"] for f in frames)
        and not any(f["valid"] and f["time_us"] >= first_attack for f in frames)
    )


def inset_proposal(proposal):
    """A wire about to leave the frame can invalidate the full tracking rectangle."""
    keep = [
        i for i, line in enumerate(proposal["points"]) if all(0.03 <= p <= 0.97 for end in line for p in end)
    ]
    if not 7 <= len(keep) < len(proposal["numbers"]):
        return None
    # Retain original indices and anchor offset for absolute numbering.
    return {**proposal, **{field: [proposal[field][i] for i in keep] for field in ("numbers", "points")}}


def visual_pass(folder, data, number=None):
    """Reuse the exact audio observations from the fast pass, even after restart."""
    source = folder / "source.mp4"
    cancel = Event()
    asset = probe_media(source, cancel)
    if asset["source_sha256"] != data["source_sha256"]:
        raise ValueError("Видео предпросмотра изменилось")
    if not asset["has_video"]:
        raise ValueError("Нет видеодорожки")
    aid = str(uuid5(UUID(data["id"]), "original-recording"))
    asset.update(id=aid, source_file="source.mp4", status="ready")
    asset["frames_us"] = video_timestamps(source, asset["source_start_us"] / 1e6, cancel)
    track = data["track"]
    count = len(track["tuning"])
    proposal = data["vision"].get("proposal")
    if proposal is None:
        proposal = detect(source, asset, count, data["phrase"]["notes"][0]["onset_us"], cancel)
    if proposal is None:
        return {
            "status": "audio",
            "reason": "Гриф или контрольные лады не видны устойчиво на соседних кадрах.",
        }, None
    if number is None and proposal["number"] is None:
        pts = proposal["pts_us"]
        with closing(
            iter_indexed_frames(
                source,
                asset["source_start_us"],
                pts,
                pts,
                [pts],
                cancel,
                max_width=proposal["width"],
                pixel_format="gray",
            )
        ) as images:
            frame = next(images, None)
            if frame is None:
                raise ValueError("Не удалось сохранить кадр")
            ok, encoded = cv2.imencode(".jpg", frame[1])
            if not ok:
                raise ValueError("Нет кадра для привязки")
            (folder / "neck.jpg").write_bytes(encoded.tobytes())
        return {
            "status": "anchor",
            "proposal": proposal,
            "reason": "Нужен номер выделенной перегородки.",
        }, None
    cal, quality = calibration_for(
        proposal,
        proposal["number"] if number is None else number,
        aid,
        count,
        data["vision"].get("reverse", False),
    )
    state = {
        "id": data["id"],
        "revision": 0,
        "assets": [asset],
        "selected_track": track["index"],
        "fret_count": 24,
        "score": {"tracks": [track]},
    }
    save_calibration(state, cal.model_dump())
    root = folder / "camera"
    directory = root / "assets" / aid
    directory.mkdir(parents=True, exist_ok=True)
    audio = json.loads((folder / "acoustics.json").read_text(encoding="utf8"))
    staged = directory / "source.mp4"
    try:
        shutil.copyfile(source, staged)

        def track_keys():
            return run_tracking(
                SimpleNamespace(directory=lambda _: root),
                state,
                aid,
                TrackingConfig(keyframe_relative=proposal.get("oblique", False)),
                0,
                asset["duration_us"],
                data["id"],
                cancel,
                silent,
            )

        tracking = track_keys()
        # A move during the count-in can invalidate the very first key.
        # Allow one fresh, independently numbered key, never bridge lost frames.
        first_attack = data["phrase"]["notes"][0]["onset_us"]
        if number is None and lost_before_music(tracking, first_attack):
            inset = inset_proposal(proposal)
            if inset is not None:
                try:
                    candidate, metrics = calibration_for(
                        inset, proposal["number"], aid, count, data["vision"].get("reverse", False)
                    )
                except ValueError:
                    pass
                else:
                    candidate.id = cal.id
                    save_calibration(state, candidate.model_dump())
                    retry = track_keys()
                    if retry["summary"]["coverage"] > tracking["summary"]["coverage"]:
                        cal, quality, tracking = candidate, metrics, retry
                    else:
                        save_calibration(state, cal.model_dump())
        if number is None and lost_before_music(tracking, first_attack):
            later = {**asset, "frames_us": [t for t in asset["frames_us"] if t >= first_attack]}
            recovery = detect(source, later, count, first_attack, cancel)
            if recovery and recovery["number"] is not None and recovery["mirrored"] == cal.mirrored:
                extra, _ = calibration_for(
                    recovery, recovery["number"], aid, count, data["vision"].get("reverse", False)
                )
                save_calibration(state, extra.model_dump())
                tracking = track_keys()
        automatic = analyze_hand(root, state, tracking, cancel, silent)
        fusion = {"segments": [], "automatic_hand": automatic}
        warning = None
        if data["vision"].get("models"):
            model = hand_model(
                root,
                state,
                tracking,
                cancel,
                silent,
                observations=audio["features"]["observations"]
                if data["phrase"]["recognition"] == "monophonic"
                else (),
                fallback=automatic,
            )
            if model["status"] == "ready":
                fusion.update(automatic_hand=model, classical_hand=automatic)
            else:
                warning = model["reason"]
    finally:
        staged.unlink(missing_ok=True)
    report = fusion["automatic_hand"]
    phrase = assemble_recording(track, 24, asset["duration_us"], cancel, **audio, fusion=fusion)
    onsets = {n["onset_us"] for n in phrase["notes"]}
    supported = {
        n["onset_us"]
        for n in phrase["notes"]
        if n["cost_components"].get("motion")
        or n["visual"]["weight"]
        or n["visual"].get("fret_proximity", {}).get("physical_frets")
    }
    outside = []
    for frame in report["frames"]:
        if frame.get("raw", {}).get("outside_neck") and (
            not outside or frame["time_us"] - outside[-1] > 500000
        ):
            outside.append(frame["time_us"])
    status = "applied" if supported else "audio"
    if lost_before_music(tracking, first_attack):
        warning = "Трекер потерял гриф до начала игры. Добавьте ключевой кадр в проекте."
    elif not supported and not warning:
        warning = "Не удалось надёжно связать руку с атаками на размеченных ладах."
    # Only anonymous local observations and PTS go into the project cache.
    # Bind the snapshot to this preview before the atomic project publication.
    observations = {"tracking": tracking, "classical": automatic}
    if report is not automatic:
        observations["model"] = report
    snapshot = json.dumps(observations, allow_nan=False).encode()
    (folder / "observations.json").write_bytes(snapshot)
    summary = {
        "observations_sha256": hashlib.sha256(snapshot).hexdigest(),
        "status": status,
        "proposal": proposal,
        "calibration": cal.model_dump(),
        "extra_keys": state["vision"]["calibrations"][1:],
        "manual": number is not None,
        "reason": warning,
        "check_errors_px": quality["check_errors_px"],
        "coverage": tracking["summary"]["coverage"],
        "supported": len(supported),
        "attacks": len(onsets),
        "outside_us": outside,
        "detector": report.get("detector", "classical"),
        "model_sha256": report.get("model_sha256"),
    }
    return summary, phrase if supported else None
