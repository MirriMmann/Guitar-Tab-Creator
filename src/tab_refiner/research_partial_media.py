"""A6b2b2: attach the saved original recording without re-upload or duplicate assets."""

import json
import os
from uuid import UUID, uuid5

from .audio_draft import MAX_AUDIO_BYTES
from .project import Conflict
from .research_partial_storage import ORIGIN_SCHEMA, WAV, _linked, _read, _sha, validate_draft_bundle

MARKER = "draft_original_recording"
ACTIVE = ("queued", "running")


def _response(status, asset_id=None):
    result = {"status": status}
    if asset_id is not None:
        result["asset_id"] = asset_id
    return result


def _directory(path):
    if _linked(path) or not path.is_dir():
        raise ValueError("Недоступен каталог оригинальной записи")
    return path


def _source(folder, state):
    origin = state["draft_evidence"]
    if (type(origin) is not dict or origin.get("schema") != ORIGIN_SCHEMA
            or origin.get("provisional") is not True):
        raise ValueError("Недоступны сведения об исходной записи")
    wav = _read(folder, WAV, MAX_AUDIO_BYTES)
    if _sha(wav) != origin.get("audio_sha256"):
        raise ValueError("Исходная запись повреждена")
    return wav


def _asset_id(project_id):
    return str(uuid5(UUID(project_id), "partial-draft-original-media-v1"))


def _marked_asset(state):
    marked = [asset for asset in state["assets"] if MARKER in asset]
    if len(marked) > 1:
        raise ValueError("Неоднозначная исходная аудиодорожка")
    if not marked:
        return None
    asset = marked[0]
    identifier = asset["id"]
    if (asset[MARKER] is not True or type(identifier) is not str
            or str(UUID(identifier)) != identifier or asset["source_file"] != "source.wav"):
        raise ValueError("Некорректная исходная аудиодорожка")
    return asset


def _asset_source(folder, asset_id, wav):
    parent = _directory(folder / "assets")
    directory = _directory(parent / asset_id)
    if _read(directory, "source.wav", MAX_AUDIO_BYTES) != wav:
        raise ValueError("Копия исходной записи повреждена")
    return directory / "source.wav"


def _active(job, jobs):
    # A cancelled queued worker may still be unwinding; do not race that worker.
    return job["status"] in ACTIVE or (
        job["status"] == "cancelled" and job["id"] in jobs.cancels
    )


def _asset_status(asset, source, wav, records, jobs):
    identifier = asset["id"]
    related = [j for j in records if j.get("asset_id") == identifier
               and j.get("kind", "media") == "media"]
    if any(_active(j, jobs) for j in related):
        return _response("preparing", identifier)
    playback = source.parent / "audio.wav"
    if (asset["status"] == "ready" and asset.get("source_sha256") == _sha(wav)
            and asset.get("has_audio") is True and not _linked(playback)
            and playback.is_file() and playback.stat().st_size > 44
            and any(j["status"] == "completed" for j in related)):
        return _response("ready", identifier)
    return _response("unavailable", identifier)


def _prior_registration(store, project_id, asset_id):
    with store.connect(project_id) as db:
        if db.execute("SELECT 1 FROM requests WHERE key=?", ("original-media:" + asset_id,)).fetchone():
            return True
        # Covers restored copies whose original asset identity predates this project UUID.
        return any(_marked_asset(json.loads(row[0])) is not None
                   for row in db.execute("SELECT state FROM history"))


def original_media_status(store, jobs, project_id):
    """Read-only projection. Does not schedule jobs or attach undone media."""
    with store.lock:
        state = store.get(project_id)
        if "draft_evidence" not in state:
            return _response("not_applicable")
        identifier = None
        try:
            folder = _directory(store.directory(project_id))
            wav = _source(folder, state)
            asset = _marked_asset(state)
            if asset is None:
                candidate = _asset_id(state["id"])
                parent = _directory(folder / "assets")
                if (_prior_registration(store, project_id, candidate)
                        or os.path.lexists(parent / candidate)):
                    return _response("unavailable")
                return _response("not_prepared")
            identifier = asset["id"]
            source = _asset_source(folder, identifier, wav)
            return _asset_status(asset, source, wav, store.jobs(project_id), jobs)
        except (ValueError, OSError, KeyError, TypeError):
            return _response("unavailable", identifier)


def prepare_original_media(store, jobs, project_id):
    """Explicit attach/retry under the existing project and media job authority."""
    with store.lock:
        state = store.get(project_id)
        if "draft_evidence" not in state:
            raise ValueError("Проект не содержит исходной записи черновика")
        folder = _directory(store.directory(project_id))
        # Admission verifies the whole initial evidence bundle, not the edited score.
        validate_draft_bundle(folder, state)
        wav = _source(folder, state)
        asset = _marked_asset(state)
        records = store.jobs(project_id)
        if asset is not None:
            identifier = asset["id"]
            source = _asset_source(folder, identifier, wav)
            current = _asset_status(asset, source, wav, records, jobs)
            if current["status"] in ("ready", "preparing"):
                return current
        if any(_active(j, jobs) for j in records):
            raise Conflict("Дождитесь подготовки предыдущего файла или отмените её")
        if asset is None:
            identifier = _asset_id(state["id"])
            parent = _directory(folder / "assets")
            directory = parent / identifier
            if (_prior_registration(store, project_id, identifier)
                    or os.path.lexists(directory)
                    or any(a["id"] == identifier for a in state["assets"])):
                raise Conflict("Исходная дорожка требует восстановления; повторный импорт запрещён")
            # Exclusive directory/file creation. If registration is ambiguous, preserve
            # the orphan rather than overwrite or delete data on a subsequent request.
            directory.mkdir()
            source = directory / "source.wav"
            with source.open("xb") as stream:
                stream.write(wav)
                stream.flush()
                os.fsync(stream.fileno())
            asset = {
                "id": identifier, "name": "original.wav", "source_file": "source.wav",
                "status": "preparing", "offset_us": 0, "scale": 1.0,
                MARKER: True,
            }
            store.change(
                project_id, state["revision"], "original-media:" + identifier,
                {"kind": "media_import", "id": identifier},
                lambda previous: {**previous, "assets": [*previous["assets"], asset]},
                "Исходная запись черновика",
            )
        # Reuse the existing job pipeline. The persisted asset is the registration
        # receipt even when start() fails before the job record is created.
        # Refuse linked generated files before letting FFmpeg write into this folder.
        for name in ("audio.tmp.wav", "audio.wav"):
            if _linked(source.parent / name):
                raise ValueError("Небезопасный файл подготовки записи")
        jobs.start(project_id, identifier, source)
        return _response("preparing", identifier)
