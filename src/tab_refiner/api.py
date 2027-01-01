"""Loopback-only API and bundled frontend for the manual review workstation."""

import asyncio
import base64
import errno
import hashlib
import json
import logging
import os
import secrets
import shutil
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.concurrency import run_in_threadpool

from .analysis import AnalysisJobs, export_analysis_reports, load_analysis, review_proposal
from .audio_draft import MAX_AUDIO_BYTES, audio_draft
from .backup import MAX_BYTES as MAX_BACKUP_BYTES
from .backup import export_backup, restore_backup
from .domain import NotePatch, StrictModel, events_with_time, validate_anchors
from .fusion import AnalysisConfig, save_hand_range
from .gp import ROOT, call_worker, import_gp
from .maintenance import CleanupRequest, clean_storage, storage_usage
from .media import Cancelled, prepare_media, source_frame
from .media_input import MEDIA_TYPES, media_type, validate_source_name
from .performance_model import build_performance_model
from .phrase_preview import MAX_VIDEO_BYTES, extract_video_phrase, phrase_preview
from .phrase_project import apply_saved_phrase, project_phrase_plan, save_phrase_decision, save_phrase_rhythm
from .phrase_review import PhraseDecision
from .project import Conflict, Projects, public_project, utc_now
from .recording_preview import (
    RecordingCommit,
    RecordingDecision,
    RecordingPreviews,
    RecordingRhythm,
    RecordingVision,
    canonical_id,
    file_digest,
    json_digest,
    publish_recording,
)
from .recording_tempo import RhythmSelection
from .research_partial_input import prepare_partial_audio
from .research_partial_media import original_media_status, prepare_original_media
from .research_partial_preview import DraftPreviews
from .research_partial_review import apply_initial_review_decision, initial_review
from .rhythm import RhythmRequest, apply_plan, export_rhythm_plans, load_plan, make_plan, save_grid
from .runtime import VERSION, data_key, diagnostics
from .session import BrowserSession, matches_secret
from .uploads import MAX_GP_BYTES, MAX_MEDIA_BYTES, upload_files
from .vision import (
    Calibration,
    TrackingConfig,
    VisionJobs,
    export_vision_reports,
    fit_geometry,
    load_tracking,
    save_calibration,
    video_asset,
)

MEDIA_SUFFIXES = set(MEDIA_TYPES)


class Command(StrictModel):
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=8, max_length=128)
    kind: str
    payload: dict = Field(default_factory=dict)


class ProjectPhraseDecision(PhraseDecision):
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=8, max_length=128)


class ProjectPhraseRhythm(RhythmSelection):
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=8, max_length=128)


class LocalMedia(StrictModel):
    relative_path: str = Field(max_length=512)


class AnalysisRequest(StrictModel):
    asset_id: str
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=8, max_length=128)
    config: AnalysisConfig = Field(default_factory=AnalysisConfig)
    start_us: int | None = Field(default=None, ge=0)
    end_us: int | None = Field(default=None, ge=0)


class TrackingRequest(StrictModel):
    asset_id: str
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=8, max_length=128)
    config: TrackingConfig = Field(default_factory=TrackingConfig)
    start_us: int | None = Field(default=None, ge=0)
    end_us: int | None = Field(default=None, ge=0)


def apply_command(state: dict, command: Command) -> dict:
    payload = command.payload
    if command.kind == "note":
        event_id = payload.get("id")
        address = next((address for address, value in state["event_ids"].items() if value == event_id), None)
        event = next((e for e in state["score"]["events"] if e["address"] == address), None)
        if event is None or event["track"] != state["selected_track"]:
            raise ValueError("Выберите ноту текущей дорожки")
        patch = NotePatch.model_validate(payload.get("patch", {})).model_dump(exclude_none=True)
        track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
        if patch.get("string", event["string"]) > len(track["tuning"]):
            raise ValueError("В выбранном инструменте нет такой струны")
        if patch.get("fret", event["fret"]) > state["fret_count"]:
            raise ValueError("Номер лада превышает число ладов инструмента")
        timing = state["timing"].setdefault(event_id, {})
        for key in ("onset_us", "offset_us"):
            if key in patch:
                timing[key] = patch.pop(key)
        if "locked_fields" in patch:
            state["locks"][event_id] = patch.pop("locked_fields")
        if patch:
            state["score"] = call_worker(
                "patch", score_json=state["score"]["score_json"], address=address, patch=patch
            )
        updated = next(e for e in events_with_time(state) if e["id"] == event_id)
        if updated["offset_us"] <= updated["onset_us"]:
            raise ValueError("Конец ноты должен быть позже начала")
    elif command.kind == "sync":
        if not isinstance(payload.get("anchors"), list) or len(payload["anchors"]) > 128:
            raise ValueError("Нужно от 0 до 128 точек синхронизации")
        state["anchors"] = validate_anchors(payload["anchors"])
        state["manual_sync_override"] = True
    elif command.kind == "range":
        start, end = payload.get("start_us"), payload.get("end_us")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= 600_000_000:
            raise ValueError("Неверный диапазон времени")
        state["range"] = {"start_us": start, "end_us": end}
        state["range_auto"] = False
    elif command.kind == "track":
        track = next((t for t in state["score"]["tracks"] if t["index"] == payload.get("track")), None)
        if track is None or not track["editable"]:
            raise ValueError("Для правок выберите гитарную или басовую дорожку с 4–6 струнами")
        state["selected_track"] = track["index"]
    elif command.kind == "instrument":
        capo, tuning, frets = payload.get("capo"), payload.get("tuning"), payload.get("fret_count")
        track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
        if type(capo) is not int or not 0 <= capo <= 24 or type(frets) is not int or not 12 <= frets <= 36:
            raise ValueError("Каподастр: 0–24; число ладов: 12–36")
        if (
            not isinstance(tuning, list)
            or len(tuning) != len(track["tuning"])
            or any(type(t) is not int or not 20 <= t <= 100 for t in tuning)
        ):
            raise ValueError(
                "Задайте MIDI-высоты открытых струн от тонкой к толстой; число струн берётся из партии"
            )
        if any(e["fret"] > frets for e in state["score"]["events"] if e["track"] == state["selected_track"]):
            raise ValueError("В партии есть ноты выше выбранного числа ладов")
        state["score"] = call_worker(
            "instrument",
            score_json=state["score"]["score_json"],
            track=state["selected_track"],
            capo=capo,
            tuning=tuning,
        )
        state["fret_count"] = frets
    elif command.kind == "asset_alignment":
        asset = next((a for a in state["assets"] if a["id"] == payload.get("id")), None)
        offset, scale = payload.get("offset_us"), payload.get("scale")
        if (
            not asset
            or type(offset) is not int
            or not isinstance(scale, (int, float))
            or not 0.1 <= scale <= 10
        ):
            raise ValueError("Неверное преобразование времени ресурса")
        asset.update(offset_us=offset, scale=float(scale))
    elif command.kind == "calibration":
        return save_calibration(state, payload)
    elif command.kind == "hand_range":
        return save_hand_range(state, payload)
    elif command.kind == "rhythm_grid":
        return save_grid(state, payload)
    elif command.kind == "name":
        name = payload.get("name", "").strip()
        if not name or len(name) > 120:
            raise ValueError("Имя проекта должно содержать 1–120 символов")
        state["name"] = name
    elif command.kind not in ("undo", "redo"):
        raise ValueError("Неизвестная команда")
    if command.kind in ("note", "instrument") and any(
        not 0 <= event["base_midi"] <= 127 for event in state["score"]["events"]
    ):
        raise ValueError("Высота ноты выходит за диапазон MIDI 0–127")
    return state


class MediaJobs:
    def __init__(self, projects: Projects):
        self.projects = projects
        self.executor = ThreadPoolExecutor(
            max_workers=max(1, min(2, int(os.environ.get("TAB_REFINER_WORKERS", "1")))),
            thread_name_prefix="media",
        )
        self.cancels: dict[str, threading.Event] = {}
        self.projects.recover_jobs()

    def start(self, project_id: str, asset_id: str, source: Path) -> dict:
        job = {
            "id": str(uuid4()),
            "project_id": project_id,
            "asset_id": asset_id,
            "status": "queued",
            "stage": "queued",
            "message": "Ожидание подготовки",
            "created_at": utc_now(),
            "project_revision": self.projects.get(project_id)["revision"],
            "completed_units": 0,
            "total_units": None,
        }
        cancel = threading.Event()
        self.cancels[job["id"]] = cancel
        self.projects.put_job(project_id, job)
        self.executor.submit(self.run, job, source, cancel)
        return job

    def run(self, job: dict, source: Path, cancel: threading.Event):
        project_id, asset_id = job["project_id"], job["asset_id"]

        def progress(stage, message):
            job.update(stage=stage, status="running", message=message)
            self.projects.put_job(project_id, job)

        try:
            metadata = prepare_media(source, source.parent, cancel, progress)
            if cancel.is_set():
                raise Cancelled()

            def attach(state):
                asset = next((a for a in state["assets"] if a["id"] == asset_id), None)
                if asset is None:
                    raise Conflict("Импорт отменён через историю; результат не применён")
                asset.update(
                    {k: v for k, v in metadata.items() if k not in ("offset_us", "scale")}, status="ready"
                )
                if len(state["assets"]) == 1 and state.get("range_auto", False):
                    state["range"] = {"start_us": 0, "end_us": metadata["duration_us"]}
                return state

            result = self.projects.change(
                project_id,
                None,
                job["id"],
                {"kind": "media_ready", "id": asset_id},
                attach,
                "Медиа подготовлены",
            )
            job.update(
                status="completed", stage="done", message="Медиа готовы", project_revision=result["revision"]
            )
        except Exception as error:  # noqa: BLE001 -- persist all background job failures for recovery/UI
            job.update(
                status="cancelled" if isinstance(error, Cancelled) else "failed",
                message=str(error) or "Подготовка отменена",
            )
        finally:
            self.projects.put_job(project_id, job)
            self.cancels.pop(job["id"], None)


def create_app(data_root: Path | None = None, origin: str | None = None) -> FastAPI:
    origin = origin or os.environ.get("TAB_REFINER_ORIGIN", "http://127.0.0.1:8765")
    projects = Projects(data_root or Path(os.environ.get("TAB_REFINER_DATA", ROOT / ".local/projects")))
    token = os.environ.get("TAB_REFINER_SESSION") or secrets.token_urlsafe(32)
    if not token.isascii():
        raise ValueError("TAB_REFINER_SESSION должен состоять из ASCII-символов")
    browser_session = BrowserSession()
    cookie_name = "tab_refiner_session_" + origin.rsplit(":", 1)[-1]
    jobs = MediaJobs(projects)
    analysis_jobs = AnalysisJobs(projects, jobs.executor, jobs.cancels)
    vision_jobs = VisionJobs(projects, jobs.executor, jobs.cancels, analysis_jobs.start_lock)

    @asynccontextmanager
    async def lifespan(app):
        yield
        for event in list(jobs.cancels.values()):
            event.set()
        jobs.executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(
        title="Guitar Tab Refiner", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.projects, app.state.jobs, app.state.token = projects, jobs, token
    app.state.analysis_jobs = analysis_jobs
    app.state.vision_jobs = vision_jobs
    app.state.issue_browser_ticket = browser_session.issue

    @app.get("/api/v1/session")
    def session_status():
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/session-ticket")
    def issue_session_ticket():
        return JSONResponse({"ticket": browser_session.issue()}, headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/session")
    def redeem_session_ticket(request: Request):
        if not browser_session.redeem(request.headers.get("x-tab-refiner-ticket", "")):
            return JSONResponse(
                {"detail": "Ссылка использована или истекла. Откройте приложение через запуск"},
                401,
                headers={"Cache-Control": "no-store"},
            )
        response = Response(status_code=204, headers={"Cache-Control": "no-store"})
        response.set_cookie(
            cookie_name, browser_session.secret, httponly=True, samesite="strict", path="/api/"
        )
        return response

    @app.get("/health")
    def health():
        return {"application": "Guitar Tab Refiner", "version": VERSION, "data_key": data_key(projects.root)}

    @app.get("/api/v1/diagnostics")
    def diagnostic_report():
        return diagnostics(projects)

    @app.get("/api/v1/storage/issues")
    def storage_issues():
        return projects.issues()

    @app.get("/api/v1/storage/usage")
    def storage_overview():
        return storage_usage(projects)

    @app.post("/api/v1/storage/cleanup")
    def cleanup_storage(body: CleanupRequest):
        return clean_storage(projects, body)

    @app.post("/api/v1/shutdown")
    def shutdown():
        for event in list(jobs.cancels.values()):
            event.set()
        stop = getattr(app.state, "shutdown", None)
        if stop is None:
            raise ValueError("Завершите этот экземпляр его командой запуска")
        stop()
        return {"stopping": True}

    @app.post("/api/v1/projects/restore")
    async def restore_project(request: Request):
        async with upload_files(request, file=MAX_BACKUP_BYTES) as (file,):
            return public_project(await run_in_threadpool(restore_backup, projects, file.file))

    @app.post("/api/v1/projects/{project_id}/backup")
    async def backup_project(project_id: str, revision: int | None = None):
        destination = projects.directory(project_id) / "exports" / f"backup-{uuid4()}.gtrproject"
        await run_in_threadpool(export_backup, projects, project_id, destination, revision)
        return {"backup_id": destination.stem.removeprefix("backup-")}

    @app.get("/api/v1/projects/{project_id}/backup/{backup_id}")
    def download_backup(project_id: str, backup_id: str):
        from uuid import UUID

        canonical = str(UUID(backup_id))
        destination = projects.directory(project_id) / "exports" / f"backup-{canonical}.gtrproject"
        return FileResponse(destination, filename="project.gtrproject")

    @app.middleware("http")
    async def local_access(request: Request, call_next):
        if request.headers.get("host") != origin.split("://")[1]:
            return JSONResponse({"detail": "Недопустимый Host"}, 403)
        request_origin = request.headers.get("origin")
        if request_origin and request_origin != origin:
            return JSONResponse({"detail": "Недопустимый Origin"}, 403)
        if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
            return JSONResponse({"detail": "Межсайтовый запрос запрещён"}, 403)
        path = request.url.path
        if path.startswith("/api/"):
            bearer = request.headers.get("authorization", "")
            owner = bearer.startswith("Bearer ") and matches_secret(bearer[7:], token)
            if path == "/api/v1/session" and request.method == "POST":
                if request_origin != origin:
                    return JSONResponse({"detail": "Для входа нужен Origin"}, 403)
            elif not owner:
                owner_only = path in ("/api/v1/session-ticket", "/api/v1/shutdown")
                cookie = request.cookies.get(cookie_name, "")
                if owner_only or not matches_secret(cookie, browser_session.secret):
                    return JSONResponse({"detail": "Откройте рабочее место через запуск приложения"}, 401)
                if request.method not in ("GET", "HEAD", "OPTIONS") and request_origin != origin:
                    return JSONResponse({"detail": "Для изменения проекта нужен Origin"}, 403)
        response = await call_next(request)
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if path.startswith("/api/"):
            response.headers["Content-Security-Policy"] = "sandbox"
        return response

    @app.exception_handler(Conflict)
    async def conflict_handler(request, error):
        return JSONResponse({"detail": str(error)}, 409)

    @app.exception_handler(ValueError)
    async def value_handler(request, error):
        return JSONResponse({"detail": str(error)}, 422)

    @app.exception_handler(FileNotFoundError)
    async def missing_handler(request, error):
        return JSONResponse({"detail": "Файл или проект не найден"}, 404)

    @app.exception_handler(OSError)
    async def storage_error(request, error):
        logging.getLogger(__name__).warning("Local filesystem operation failed (errno=%s)", error.errno)
        detail = (
            "Недостаточно места на диске. Освободите место и повторите"
            if error.errno == errno.ENOSPC
            else "Ошибка доступа к файлу. Проверьте папку проекта и журнал приложения"
        )
        return JSONResponse({"detail": detail}, 507 if error.errno == errno.ENOSPC else 500)

    @app.exception_handler(sqlite3.DatabaseError)
    async def database_error(request, error):
        logging.getLogger(__name__).warning(
            "Local project database could not be read (code=%s)", getattr(error, "sqlite_errorcode", None)
        )
        return JSONResponse(
            {
                "detail": "База проекта недоступна. Исходные файлы сохранены. Восстановите резервную копию отдельным проектом"
            },
            503,
        )

    draft_lock = threading.Lock()
    recording_previews = RecordingPreviews(projects)
    draft_previews = DraftPreviews(projects)

    def preview_audio_draft(data, bpm, tuning):
        if not draft_lock.acquire(blocking=False):
            raise Conflict("Дождитесь завершения текущего создания черновика")
        try:
            return audio_draft(data, bpm, tuning, adaptive_grid=True)
        finally:
            draft_lock.release()

    @app.post("/api/v1/audio-draft")
    async def create_audio_draft(request: Request, tuning: str, bpm: int | None = None):
        if request.headers.get("content-type", "").split(";")[0].strip() != "audio/wav":
            raise ValueError("Отправьте WAV-запись")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_AUDIO_BYTES:
                return JSONResponse({"detail": "WAV больше 11 МиБ"}, 413)
            data.extend(chunk)
        return await run_in_threadpool(preview_audio_draft, bytes(data), bpm, tuning)

    @app.post("/api/v1/recording-preview")
    async def prepare_video_preview(
        request: Request,
        tuning: str,
        bpm: Annotated[int | None, Query(ge=40, le=240)] = None,
        name: Annotated[str, Query(max_length=255)] = "recording.mp4",
        camera: bool = False,
        reverse_strings: bool = False,
        capo: Annotated[int, Query(ge=0, le=12)] = 0,
        local_models: bool = False,
        recognition: Literal["auto", "mono", "chords"] = "auto",
    ):
        if request.headers.get("content-type", "").split(";")[0].strip() != "video/mp4":
            raise ValueError("Отправьте запись в формате MP4")
        if not draft_lock.acquire(blocking=False):
            raise Conflict("Дождитесь завершения текущего предпросмотра")
        path = None
        try:
            with NamedTemporaryFile(suffix=".mp4", dir=recording_previews.root, delete=False) as fp:
                path = Path(fp.name)
                size = 0
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_VIDEO_BYTES:
                        return JSONResponse({"detail": "MP4 больше 128 МиБ"}, 413)
                    fp.write(chunk)
            capture = {} if camera else None
            if camera or capo or local_models or recognition != "auto":
                phrase, track = await run_in_threadpool(
                    extract_video_phrase,
                    path,
                    tuning,
                    local_models=local_models,
                    recognition=recognition,
                    capture=capture,
                    capo=capo,
                )
            else:
                phrase, track = await run_in_threadpool(extract_video_phrase, path, tuning)
            if phrase["status"] == "needs_polyphonic_model":
                reason = phrase.get("models", {}).get("audio", {}).get("reason")
                message = "Для аккордов нужна работающая локальная модель Basic Pitch. Повторите анализ."
                raise ValueError(f"{message} {reason}" if reason else message)
            rendered = await run_in_threadpool(phrase_preview, phrase, track, 24, bpm)
            return await run_in_threadpool(
                recording_previews.prepare,
                path,
                name,
                tuning,
                bpm,
                phrase,
                track,
                rendered,
                capture,
                local_models,
                reverse_strings,
            )
        finally:
            try:
                if path is not None:
                    path.unlink(missing_ok=True)
            finally:
                draft_lock.release()

    def recording_operation(method, *args):
        if not draft_lock.acquire(blocking=False):
            raise Conflict("Дождитесь завершения текущего предпросмотра")
        try:
            return method(*args)
        finally:
            draft_lock.release()

    @app.get("/api/v1/recording-preview/{preview_id}")
    def video_preview_status(preview_id: str):
        return recording_previews.status(preview_id)

    @app.get("/api/v1/recording-preview/{preview_id}/source")
    def video_preview_source(preview_id: str):
        return FileResponse(recording_previews.folder(preview_id) / "source.mp4", media_type="video/mp4")

    @app.post("/api/v1/recording-preview/{preview_id}")
    def change_video_preview(preview_id: str, body: RecordingDecision):
        return recording_operation(recording_previews.change, preview_id, body)

    @app.post("/api/v1/recording-preview/{preview_id}/camera")
    def refine_video(preview_id: str, body: RecordingVision):
        return recording_operation(recording_previews.camera, preview_id, body)

    @app.get("/api/v1/recording-preview/{preview_id}/neck.jpg")
    def neck_frame(preview_id: str):
        path = recording_previews.folder(preview_id) / "neck.jpg"
        if not path.is_file():
            raise FileNotFoundError("Нет кадра привязки")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/v1/recording-preview/{preview_id}/rhythm")
    def change_video_rhythm(preview_id: str, body: RecordingRhythm):
        return recording_operation(recording_previews.change_rhythm, preview_id, body)

    @app.post("/api/v1/recording-preview/{preview_id}/commit")
    def commit_video_preview(preview_id: str, body: RecordingCommit):
        return recording_operation(recording_previews.commit, preview_id, body.version)

    @app.delete("/api/v1/recording-preview/{preview_id}", status_code=204)
    def discard_video_preview(preview_id: str):
        recording_operation(recording_previews.discard, preview_id)
        return Response(status_code=204)

    @app.post("/api/v1/recording-project")
    async def open_audio_recording(
        request: Request,
        operation_id: str,
        origin_us: Annotated[int, Query(ge=0, le=120_000_000)] = 0,
    ):
        identifier = canonical_id(operation_id)
        if not draft_lock.acquire(blocking=False):
            raise Conflict("Дождитесь завершения текущего сохранения")
        path = None
        try:
            async with upload_files(request, gp=MAX_GP_BYTES, recording=MAX_AUDIO_BYTES) as (gp, recording):
                data = await gp.read()
                filename = recording.filename or "recording.wav"
                with NamedTemporaryFile(suffix=".wav", dir=recording_previews.root, delete=False) as fp:
                    path = Path(fp.name)
                    while chunk := await recording.read(1024 * 1024):
                        fp.write(chunk)
            anchors = [{"beat": {"num": 0, "den": 1}, "time_us": origin_us}] if origin_us else []
            receipt = {
                "id": identifier,
                "version": "audio-draft",
                "source_sha256": file_digest(path),
                "gp_sha256": hashlib.sha256(data).hexdigest(),
                "clock_sha256": json_digest([anchors, {}]),
                "review": {"choices": [], "reviewed": []},
            }
            state = await run_in_threadpool(
                publish_recording,
                projects,
                identifier,
                data,
                path,
                filename,
                anchors,
                {},
                receipt,
            )
            return public_project(state)
        finally:
            try:
                if path is not None:
                    path.unlink(missing_ok=True)
            finally:
                draft_lock.release()

    # Experimental audio-first path. The existing strict draft route is unchanged.
    @app.post("/api/v1/research/audio-draft/preview")
    async def prepare_research_draft(request: Request, tuning: str, bpm: int | None = None):
        if request.headers.get("content-type", "").split(";")[0].strip() != "audio/wav":
            raise ValueError("Отправьте WAV-запись")
        # Admit at most one research upload/recognition operation, not just one
        # expensive recognizer call. Share the existing legacy processing gate.
        if not draft_lock.acquire(blocking=False):
            raise Conflict("Дождитесь завершения текущего создания черновика")
        try:
            data = bytearray()
            async for chunk in request.stream():
                if len(data) + len(chunk) > MAX_AUDIO_BYTES:
                    return JSONResponse({"detail": "WAV больше 11 МиБ"}, 413)
                data.extend(chunk)
            return await run_in_threadpool(prepare_partial_audio, draft_previews, bytes(data), bpm, tuning)
        finally:
            draft_lock.release()

    @app.get("/api/v1/research/audio-draft/{preview_id}")
    def research_draft_status(preview_id: str):
        return draft_previews.status(preview_id)

    async def require_empty_draft_request(request: Request):
        if request.query_params:
            raise ValueError("Операция принимает только идентификатор черновика")
        async for chunk in request.stream():
            if chunk:
                raise ValueError("Пакет черновика формируется только на сервере")

    @app.post("/api/v1/research/audio-draft/{preview_id}/commit")
    async def commit_research_draft(preview_id: str, request: Request):
        await require_empty_draft_request(request)
        if not draft_lock.acquire(blocking=False):
            raise Conflict("Дождитесь завершения текущего создания черновика")
        try:
            return await run_in_threadpool(draft_previews.commit, preview_id)
        finally:
            draft_lock.release()

    @app.delete("/api/v1/research/audio-draft/{preview_id}", status_code=204)
    async def discard_research_draft(preview_id: str, request: Request):
        await require_empty_draft_request(request)
        if not draft_lock.acquire(blocking=False):
            raise Conflict("Дождитесь завершения текущего создания черновика")
        try:
            await run_in_threadpool(draft_previews.discard, preview_id)
            return Response(status_code=204)
        finally:
            draft_lock.release()

    @app.get("/api/v1/projects")
    def list_projects():
        return projects.list()

    async def new_project(data: bytes, filename: str, name: str):
        score = await run_in_threadpool(import_gp, data)
        state = await run_in_threadpool(projects.create, score, data, name, filename)
        return public_project(state)

    @app.post("/api/v1/projects")
    async def create_project(request: Request):
        async with upload_files(request, file=MAX_GP_BYTES) as (file,):
            return await new_project(
                await file.read(), file.filename or "draft.gp", request.query_params.get("name", "")
            )

    @app.post("/api/v1/example")
    async def example():
        return await new_project(
            (ROOT / "tests/fixtures/stage0/reference.gp").read_bytes(), "reference.gp", "Учебный проект"
        )

    @app.get("/api/v1/projects/{project_id}")
    def get_project(project_id: str):
        return public_project(projects.get(project_id))

    @app.get("/api/v1/projects/{project_id}/original-score")
    async def original_score(project_id: str):
        return await run_in_threadpool(
            import_gp, (projects.directory(project_id) / "original.gp").read_bytes()
        )

    @app.post("/api/v1/projects/{project_id}/commands")
    async def command(project_id: str, body: Command):
        state = await run_in_threadpool(
            projects.change,
            project_id,
            body.expected_revision,
            body.idempotency_key,
            body.model_dump(exclude={"expected_revision", "idempotency_key"}),
            lambda state: (
                review_proposal(state, projects.directory(project_id), body.payload)
                if body.kind == "review"
                else apply_plan(state, projects.directory(project_id), body.payload)
                if body.kind == "rhythm_apply"
                else apply_initial_review_decision(state, projects.directory(project_id), body.payload)
                if body.kind == "initial_review_decision"
                else apply_saved_phrase(state, projects.directory(project_id), body.payload)
                if body.kind == "phrase_apply"
                else apply_command(state, body)
            ),
            body.kind,
        )
        return public_project(state)

    @app.post("/api/v1/projects/{project_id}/analyze")
    async def analyze(project_id: str, body: AnalysisRequest):
        return await run_in_threadpool(
            analysis_jobs.start,
            project_id,
            body.asset_id,
            body.config,
            body.expected_revision,
            body.idempotency_key,
            body.start_us,
            body.end_us,
        )

    @app.get("/api/v1/projects/{project_id}/analyses")
    def list_analyses(project_id: str):
        return [
            {"id": j["analysis_id"], "created_at": j["created_at"], "input_revision": j["project_revision"]}
            for j in projects.jobs(project_id)
            if j.get("analysis_id") and j["status"] == "completed"
        ]

    @app.get("/api/v1/projects/{project_id}/analyses/{analysis_id}/phrase-preview")
    def get_phrase_preview(project_id: str, analysis_id: str):
        with projects.lock:
            state = projects.get(project_id)
            plan = project_phrase_plan(state, projects.directory(project_id), analysis_id)
            return {**plan["preview"], "project_revision": state["revision"]}

    @app.post("/api/v1/projects/{project_id}/analyses/{analysis_id}/phrase-preview")
    def change_phrase_preview(project_id: str, analysis_id: str, body: ProjectPhraseDecision):
        decision = PhraseDecision(
            observation_id=body.observation_id,
            choice=body.choice,
            omit=body.omit,
            fragment=body.fragment,
            fragment_indices=body.fragment_indices,
        )
        with projects.lock:
            directory = projects.directory(project_id)
            state = projects.change(
                project_id,
                body.expected_revision,
                body.idempotency_key,
                {
                    "kind": "phrase_review",
                    "analysis_id": analysis_id,
                    "decision": decision.model_dump(
                        exclude=(set() if decision.omit else {"omit"})
                        | ({"fragment"} if decision.fragment is None else set())
                        | ({"fragment_indices"} if decision.fragment_indices is None else set())
                    ),
                },
                lambda state: save_phrase_decision(state, directory, analysis_id, decision),
                "Проверка распознанной партии",
            )
            plan = project_phrase_plan(state, directory, analysis_id)
            return {
                **plan["preview"],
                "project_revision": state["revision"],
                "project": public_project(state),
            }

    @app.post("/api/v1/projects/{project_id}/analyses/{analysis_id}/phrase-preview/rhythm")
    def change_phrase_rhythm(project_id: str, analysis_id: str, body: ProjectPhraseRhythm):
        selection = RhythmSelection.model_validate(body.model_dump(include=set(RhythmSelection.model_fields)))
        with projects.lock:
            directory = projects.directory(project_id)
            state = projects.change(
                project_id,
                body.expected_revision,
                body.idempotency_key,
                {"kind": "phrase_rhythm", "analysis_id": analysis_id, "selection": selection.model_dump()},
                lambda state: save_phrase_rhythm(state, directory, analysis_id, selection),
                "Ритм распознанной партии",
            )
            plan = project_phrase_plan(state, directory, analysis_id)
            return {
                **plan["preview"],
                "project_revision": state["revision"],
                "project": public_project(state),
            }

    @app.get("/api/v1/projects/{project_id}/analyses/{analysis_id}")
    def get_analysis(project_id: str, analysis_id: str, performance: bool = False):
        state = projects.get(project_id)
        result = load_analysis(projects.directory(project_id), analysis_id, state)
        if performance:
            model = None
            if result["stale"]:
                status = "stale"
            elif state["revision"] != result["input_revision"]:
                status = "revision_changed"
            else:
                try:
                    model = build_performance_model(public_project(state), result)
                except (KeyError, TypeError, ValueError):
                    # Optional read-only projection must not disable ordinary review.
                    status = "incompatible"
                else:
                    status = "available"
            result["performance_view"] = {"status": status, "model": model}
        return result

    @app.post("/api/v1/projects/{project_id}/rhythm/preview")
    async def rhythm_preview(project_id: str, body: RhythmRequest):
        state = projects.get(project_id)
        result = await run_in_threadpool(make_plan, state, projects.directory(project_id), body)
        return load_plan(projects.directory(project_id), result["id"], projects.get(project_id))

    @app.get("/api/v1/projects/{project_id}/rhythm/plans")
    def rhythm_plans(project_id: str):
        return [
            {"id": p.stem}
            for p in sorted(
                (projects.directory(project_id) / "rhythm-plans").glob("*.json"),
                key=lambda p: p.stat().st_mtime_ns,
            )
        ]

    @app.get("/api/v1/projects/{project_id}/rhythm/plans/{plan_id}")
    def rhythm_plan(project_id: str, plan_id: str):
        return load_plan(projects.directory(project_id), plan_id, projects.get(project_id))

    @app.post("/api/v1/projects/{project_id}/vision/preview")
    def preview_geometry(project_id: str, body: Calibration):
        state = projects.get(project_id)
        asset = video_asset(state, body.asset_id)
        if body.track != state["selected_track"]:
            raise ValueError("Выберите текущую дорожку")
        return fit_geometry(body, asset["width"], asset["height"], state["fret_count"])

    @app.post("/api/v1/projects/{project_id}/vision/track")
    async def track_video(project_id: str, body: TrackingRequest):
        return await run_in_threadpool(
            vision_jobs.start,
            project_id,
            body.asset_id,
            body.config,
            body.expected_revision,
            body.idempotency_key,
            body.start_us,
            body.end_us,
        )

    @app.get("/api/v1/projects/{project_id}/vision/tracks")
    def list_tracks(project_id: str):
        tracks = {}
        for job in projects.jobs(project_id):
            if job.get("tracking_id") and job["status"] == "completed":
                tracks.setdefault(
                    job["tracking_id"],
                    {
                        "id": job["tracking_id"],
                        "asset_id": job.get("tracking_asset_id", job["asset_id"]),
                        "created_at": job["created_at"],
                    },
                )
        return list(tracks.values())

    @app.get("/api/v1/local-models")
    def local_models():
        from .model_runtime import model_availability

        return model_availability()

    @app.get("/api/v1/projects/{project_id}/vision/tracks/{tracking_id}")
    def get_tracking(project_id: str, tracking_id: str):
        return load_tracking(projects.directory(project_id), tracking_id, projects.get(project_id))

    @app.get("/api/v1/local-tests")
    def local_tests():
        folder = ROOT / "real-test"
        if not folder.exists():
            return []
        return [
            {
                "relative_path": str(path.relative_to(folder)).replace("\\", "/"),
                "name": path.name,
                "bytes": path.stat().st_size,
                "type": "media" if path.suffix.lower() in MEDIA_SUFFIXES else "gp",
            }
            for path in sorted(folder.rglob("*"))
            if path.is_file()
            and path.suffix.lower() in MEDIA_SUFFIXES | {".gp", ".gp3", ".gp4", ".gp5", ".gpx"}
        ]

    def local_file(relative_path: str) -> Path:
        folder = (ROOT / "real-test").resolve()
        path = (folder / relative_path).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise FileNotFoundError()
        return path

    @app.post("/api/v1/projects/local")
    async def local_project(body: LocalMedia):
        path = local_file(body.relative_path)
        if path.suffix.lower() not in {".gp", ".gp3", ".gp4", ".gp5", ".gpx"}:
            raise ValueError("Выберите GP-файл")
        if path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("GP-файл слишком большой")
        return await new_project(path.read_bytes(), path.name, path.stem)

    def start_asset(project_id: str, source_name: str, copy_source) -> dict:
        with projects.lock:
            projects.directory(project_id)
            if any(j["status"] in ("queued", "running") for j in projects.jobs(project_id)):
                raise Conflict("Дождитесь подготовки предыдущего файла или отмените её")
            suffix = Path(source_name).suffix.lower()
            media_type(source_name)
            asset_id = str(uuid4())
            directory = projects.directory(project_id) / "assets" / asset_id
            directory.mkdir()
            destination = directory / ("source" + suffix)
            try:
                copy_source(destination)
            except BaseException:
                destination.unlink(missing_ok=True)
                directory.rmdir()
                raise
            asset = {
                "id": asset_id,
                "name": Path(source_name).name,
                "source_file": destination.name,
                "status": "preparing",
                "offset_us": 0,
                "scale": 1.0,
            }
            projects.change(
                project_id,
                None,
                str(uuid4()),
                {"kind": "media_import", "id": asset_id},
                lambda state: {**state, "assets": [*state["assets"], asset]},
                "Импорт медиа",
            )
            return jobs.start(project_id, asset_id, destination)

    @app.get("/api/v1/projects/{project_id}/research/initial-review")
    def research_initial_review(
        project_id: str,
        offset: Annotated[int, Query(ge=0, le=2400)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ):
        return initial_review(projects, project_id, offset, limit)

    @app.get("/api/v1/projects/{project_id}/research/original-media")
    def research_original_media_status(project_id: str):
        return original_media_status(projects, jobs, project_id)

    @app.post("/api/v1/projects/{project_id}/research/original-media")
    async def research_original_media_prepare(project_id: str, request: Request):
        await require_empty_draft_request(request)
        return await run_in_threadpool(prepare_original_media, projects, jobs, project_id)

    @app.post("/api/v1/projects/{project_id}/media/local")
    async def add_local_media(project_id: str, body: LocalMedia):
        path = local_file(body.relative_path)

        def copy(destination):
            with path.open("rb") as source, destination.open("xb") as output:
                copy_asset(source, output)

        return await run_in_threadpool(start_asset, project_id, path.name, copy)

    def copy_asset(source, output):
        size = 0
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_MEDIA_BYTES:
                raise ValueError("Лимит файла — 2 ГБ")
            output.write(chunk)
        if size == 0:
            raise ValueError("Пустой медиафайл")

    @app.post("/api/v1/projects/{project_id}/media")
    async def upload_media(project_id: str, request: Request):
        projects.directory(project_id)
        async with upload_files(request, file=MAX_MEDIA_BYTES) as (file,):

            def copy(destination):
                with destination.open("xb") as output:
                    shutil.copyfileobj(file.file, output, 1024 * 1024)

            return await run_in_threadpool(start_asset, project_id, file.filename or "media.mp4", copy)

    @app.get("/api/v1/projects/{project_id}/jobs")
    def list_jobs(project_id: str):
        return projects.jobs(project_id)

    @app.get("/api/v1/projects/{project_id}/jobs/{job_id}/events")
    async def job_events(project_id: str, job_id: str):
        async def generate():
            while True:
                job = next((j for j in projects.jobs(project_id) if j["id"] == job_id), None)
                if job is None:
                    break
                yield f"data: {json.dumps(job, ensure_ascii=False)}\n\n"
                if job["status"] not in ("queued", "running"):
                    break
                await asyncio.sleep(0.3)

        return StreamingResponse(
            generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.post("/api/v1/projects/{project_id}/jobs/{job_id}/cancel")
    def cancel_job(project_id: str, job_id: str):
        if not any(j["id"] == job_id for j in projects.jobs(project_id)):
            raise FileNotFoundError()
        event = jobs.cancels.get(job_id)
        if event:
            event.set()
        job = next(j for j in projects.jobs(project_id) if j["id"] == job_id)
        if job["status"] == "queued":
            job.update(status="cancelled", message="Задача отменена до запуска")
            projects.put_job(project_id, job)
        return {"requested": True}

    def asset_info(project_id: str, asset_id: str):
        state = projects.get(project_id)
        asset = next((a for a in state["assets"] if a["id"] == asset_id), None)
        if not asset or asset["status"] != "ready":
            raise FileNotFoundError()
        canonical_id(asset_id)
        validate_source_name(asset["source_file"])
        return asset, projects.directory(project_id) / "assets" / asset_id

    @app.get("/api/v1/projects/{project_id}/assets/{asset_id}/file/{kind}")
    def media_file(project_id: str, asset_id: str, kind: str):
        asset, folder = asset_info(project_id, asset_id)
        mapping = {"video": "preview.mp4", "audio": "audio.wav", "source": asset["source_file"]}
        if kind not in mapping:
            raise FileNotFoundError()
        path = folder / mapping[kind]
        if not path.is_file():
            raise FileNotFoundError()
        if kind == "source":
            return FileResponse(path, media_type="application/octet-stream", filename=path.name)
        return FileResponse(path, media_type=media_type(path)[1])

    @app.get("/api/v1/projects/{project_id}/assets/{asset_id}/frame")
    async def frame(project_id: str, asset_id: str, time_us: int):
        asset, folder = asset_info(project_id, asset_id)
        if not asset["has_video"] or not 0 <= time_us <= asset["duration_us"]:
            raise ValueError("Кадр вне диапазона видео")
        data, pts = await run_in_threadpool(
            source_frame, str(folder / asset["source_file"]), time_us, asset["source_start_us"]
        )
        return Response(
            data,
            media_type="image/png",
            headers={"X-Frame-PTS-US": str(pts), "Cache-Control": "private, max-age=3600"},
        )

    @app.post("/api/v1/projects/{project_id}/export/{kind}")
    async def export_project(project_id: str, kind: str, request: Request):
        state = projects.get(project_id)
        expected = request.query_params.get("revision")
        if expected is None or int(expected) != state["revision"]:
            raise Conflict("Перед экспортом обновите ревизию проекта")
        if kind == "json":
            data = json.dumps(
                {
                    "schema_version": 1,
                    "project_id": project_id,
                    "revision": state["revision"],
                    "original": state["original"],
                    "original_events": state["original_events"],
                    "anchors": state["anchors"],
                    "events": events_with_time(state),
                    "diagnostics": state["score"]["diagnostics"],
                    "reviews": state.get("reviews", {}),
                    "technique_measurements": state.get("technique_measurements", {}),
                    "rhythm_grids": state.get("rhythm_grids", {}),
                    "rhythm_edits": state.get("rhythm_edits", []),
                    "rhythm_plans": export_rhythm_plans(projects.directory(project_id), state),
                    "analysis_sessions": state.get("analysis_sessions", {}),
                    "phrase_reviews": state.get("phrase_reviews", {}),
                    "phrase_rhythms": state.get("phrase_rhythms", {}),
                    "phrase_applications": state.get("phrase_applications", []),
                    "recording_publication": state.get("recording_publication"),
                    "vision": state.get("vision", {"calibrations": []}),
                    "tracking_reports": export_vision_reports(projects.directory(project_id), state),
                    "analyses": export_analysis_reports(projects.directory(project_id), state),
                    "history": "Manual edits, explicitly accepted audio proposals and applied recognized versions",
                },
                ensure_ascii=False,
                indent=2,
            ).encode()
        elif kind in ("gp", "midi"):
            if any(d["track"] == state["selected_track"] for d in state["score"]["diagnostics"]):
                raise ValueError("Исправьте длительности в отмеченных тактах перед экспортом")
            response = await run_in_threadpool(
                call_worker, "export" if kind == "gp" else "midi", score_json=state["score"]["score_json"]
            )
            data = base64.b64decode(response["data"])
        else:
            raise FileNotFoundError()
        destination = (
            projects.directory(project_id)
            / "exports"
            / f"revision-{state['revision']}.{kind if kind != 'midi' else 'mid'}"
        )
        if projects.get(project_id)["revision"] != state["revision"]:
            raise Conflict("Проект изменился во время экспорта. Повторите экспорт текущей ревизии")
        temporary = destination.with_suffix(destination.suffix + f".{uuid4()}.tmp")
        temporary.write_bytes(data)
        temporary.replace(destination)
        return FileResponse(destination, filename=f"corrected.{kind if kind != 'midi' else 'mid'}")

    frontend = ROOT / "apps/web/dist"
    font = ROOT / "node_modules/@coderline/alphatab/dist/font"
    soundfont = ROOT / "node_modules/@coderline/alphatab/dist/soundfont"
    if font.exists():
        app.mount("/alphatab/font", StaticFiles(directory=font), name="fonts")
    if soundfont.exists():
        app.mount("/alphatab/soundfont", StaticFiles(directory=soundfont), name="soundfont")
    if font.parent.exists():
        app.mount("/alphatab", StaticFiles(directory=font.parent), name="alphatab-modules")
    if (frontend / "assets").exists():
        app.mount("/assets", StaticFiles(directory=frontend / "assets"), name="frontend-assets")

    @app.get("/")
    def home():
        if (frontend / "index.html").is_file():
            return FileResponse(frontend / "index.html")
        return Response("Сначала выполните npm run build", status_code=503)

    return app
