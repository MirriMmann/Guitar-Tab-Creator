"""Durable MP4 review and idempotent publication of a complete local project."""

import base64
import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from threading import Event
from uuid import UUID, uuid4, uuid5

import cv2
from pydantic import Field

from .domain import StrictModel
from .gp import import_gp
from .maintenance import linked
from .media import prepare_media
from .phrase_preview import limited_anchors, phrase_preview
from .phrase_review import PhraseChoice, PhraseDecision, apply_decision, review_state
from .project import Conflict, Projects
from .recording_tempo import RhythmSelection


class RecordingDecision(PhraseDecision):
    expected_version: str = Field(min_length=1, max_length=128)
    idempotency_key: str = Field(min_length=8, max_length=128)


class RecordingRhythm(RhythmSelection):
    expected_version: str = Field(min_length=1, max_length=128)
    idempotency_key: str = Field(min_length=8, max_length=128)


class RecordingVision(StrictModel):
    expected_version: str = Field(min_length=1, max_length=128)
    number: int | None = Field(default=None, ge=0, le=24)


class RecordingCommit(StrictModel):
    version: str = Field(min_length=1, max_length=128)


def canonical_id(value):
    try:
        identifier = str(UUID(value))
    except (ValueError, TypeError, AttributeError) as error:
        raise FileNotFoundError("Предпросмотр не найден") from error
    if identifier != value:
        raise FileNotFoundError("Предпросмотр не найден")
    return identifier


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(f".{uuid4()}.tmp")
    try:
        with temporary.open("w", encoding="utf8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def remove_owned_folder(folder, parent):
    if folder.exists():
        if linked(folder) or folder.resolve().parent != parent.resolve():
            raise OSError("Папка операции вышла за пределы хранилища")
        shutil.rmtree(folder)


def publication_receipt(store, identifier):
    folder = store.root / identifier
    if not folder.exists():
        return None
    if linked(folder) or folder.resolve().parent != store.root:
        raise Conflict("Расположение сохранённой партии изменилось")
    state = store.get(identifier)
    receipt = state.get("recording_publication")
    if not receipt or receipt["id"] != identifier:
        raise Conflict("Идентификатор операции уже используется другим проектом")
    return receipt


def restore_camera_cache(source, directory, state, original, digest):
    """Copy only verified reports generated alongside this recording."""
    from .vision import tracking_path, vision_fingerprint

    snapshot = source.parent / "observations.json"
    if not digest or not snapshot.is_file() or linked(snapshot):
        return
    payload = snapshot.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        return
    evidence = json.loads(payload)
    tracking = evidence["tracking"]
    if tracking["input_fingerprint"] != vision_fingerprint(state, original.parent.name):
        return
    stat = original.stat()
    tracking["source_signature"] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    path = tracking_path(directory, state["id"])
    path.parent.mkdir(exist_ok=True)
    atomic_json(path, tracking)
    for kind, folder, prefix in (
        ("classical", "auto-hand-cache", ""),
        ("model", "model-evidence-cache", "hand-"),
    ):
        if kind not in evidence:
            continue
        report = evidence[kind]
        key = report["cache_key"]
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            continue
        cache = original.parent / folder
        cache.mkdir(exist_ok=True)
        atomic_json(cache / (prefix + key + ".json"), report)


def publish_recording(store, identifier, gp, source, name, anchors, event_timing, receipt):
    """Publish only after GP, original media and synchronization are ready."""
    identifier = canonical_id(identifier)
    with store.lock:
        previous = publication_receipt(store, identifier)
        if previous is not None:
            if previous != receipt:
                raise Conflict("Эта операция уже сохранила другую версию партии")
            return store.get(identifier)
    anchors = limited_anchors(anchors)
    if receipt["clock_sha256"] != json_digest([anchors, event_timing]):
        raise ValueError("Точки синхронизации не соответствуют сохранённой версии")
    gp_sha = hashlib.sha256(gp).hexdigest()
    if receipt["gp_sha256"] != gp_sha or receipt["source_sha256"] != file_digest(source):
        raise ValueError("Сохранённая партия или исходная запись изменились")
    score = import_gp(gp)
    stage = Path(tempfile.mkdtemp(prefix=".recording-stage-", dir=store.root))
    try:
        isolated = Projects(stage)

        def initialize(state, directory):
            asset_id = str(uuid5(UUID(identifier), "original-recording"))
            folder = directory / "assets" / asset_id
            folder.mkdir()
            original = folder / ("source" + source.suffix.lower())
            shutil.copyfile(source, original)
            metadata = prepare_media(original, folder, Event(), lambda *_: None)
            if metadata["source_sha256"] != receipt["source_sha256"]:
                raise ValueError("Исходная запись изменилась во время сохранения")
            state["assets"] = [
                {
                    **metadata,
                    "id": asset_id,
                    "name": name,
                    "source_file": original.name,
                    "status": "ready",
                }
            ]
            state["range"] = {"start_us": 0, "end_us": metadata["duration_us"]}
            state["anchors"] = anchors
            state["automatic_anchors"] = anchors
            if event_timing and set(event_timing) != set(state["event_ids"]):
                raise ValueError("Временные метки не покрывают сохранённую партитуру")
            for address, values in event_timing.items():
                event_id = state["event_ids"].get(address)
                if event_id is None:
                    raise ValueError("Синхронизация относится к другой версии табулатуры")
                onset, offset = values["onset_us"], values["offset_us"]
                if not 0 <= onset < offset:
                    raise ValueError("Некорректные времена распознанной ноты")
                state["timing"][event_id] = {"onset_us": onset, "offset_us": offset}
            if calibration := receipt.get("camera", {}).get("calibration"):
                from .vision import save_calibration

                save_calibration(state, calibration)
                for key in receipt["camera"].get("extra_keys", []):
                    save_calibration(state, key)
                restore_camera_cache(
                    source, directory, state, original, receipt["camera"].get("observations_sha256")
                )
            state["recording_publication"] = receipt
            return state

        state = isolated.create(
            score,
            gp,
            Path(name).stem,
            Path(name).stem + ".gp",
            _project_id=identifier,
            _initialize=initialize,
        )
        folder = isolated.directory(identifier)
        # These files become the project's only durable copy after publication.
        # Flush them before making the prepared directory visible.
        for path in (
            folder / "original.gp",
            folder / "project.sqlite",
            *[file for file in (folder / "assets").rglob("*") if file.is_file()],
        ):
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
        with store.lock:
            previous = publication_receipt(store, identifier)
            if previous is not None:
                if previous != receipt:
                    raise Conflict("Эта операция уже сохранила другую версию партии")
                return store.get(identifier)
            if linked(stage) or linked(folder) or folder.resolve().parent != stage.resolve():
                raise ValueError("Папка подготовки проекта повреждена")
            folder.rename(store.root / identifier)
        return state
    finally:
        try:
            remove_owned_folder(stage, store.root)
        except OSError as error:
            logging.getLogger(__name__).warning(
                "Could not remove recording staging directory (errno=%s)", error.errno
            )


class RecordingPreviews:
    """Prepared previews keep their original MP4 and the exact reviewed score on disk."""

    def __init__(self, store):
        self.store = store
        self.root = store.root / ".recording-previews"
        self.root.mkdir(exist_ok=True)
        if linked(self.root) or self.root.resolve().parent != store.root:
            raise ValueError("Папка предпросмотров должна находиться в локальном хранилище проектов")

    def folder(self, identifier):
        path = self.root / canonical_id(identifier)
        if linked(path) or not path.is_dir() or path.resolve().parent != self.root.resolve():
            raise FileNotFoundError("Предпросмотр не найден")
        return path

    def read(self, identifier):
        folder = self.folder(identifier)
        value = json.loads((folder / "preview.json").read_text(encoding="utf8"))
        if value["id"] != identifier:
            raise Conflict("Данные предпросмотра повреждены")
        return folder, value

    def response(self, data):
        return {
            **data["rendered"],
            **data["review"],
            "preview_id": data["id"],
            "version": str(data["revision"]),
            "status": "prepared",
            "name": data["name"],
            "tuning": data["tuning"],
            "requested_bpm": data["bpm"],
            "vision": data.get("vision"),
            "requested_rhythm": {
                "bpm": data["bpm"],
                "meter": data.get("meter", "auto"),
                "pickup_eighths": data.get("pickup_eighths"),
            },
        }

    def status(self, identifier):
        identifier = canonical_id(identifier)
        with self.store.lock:
            receipt = publication_receipt(self.store, identifier)
            if receipt is not None:
                return {
                    "preview_id": identifier,
                    "project_id": identifier,
                    "status": "committed",
                    "version": receipt["version"],
                }
            return self.response(self.read(identifier)[1])

    def prepare(
        self, source, name, tuning, bpm, phrase, track, rendered, capture=None, models=False, reverse=False
    ):
        identifier = str(uuid4())
        stage = Path(tempfile.mkdtemp(prefix=".preview-stage-", dir=self.root))
        try:
            stored = stage / "source.mp4"
            shutil.copyfile(source, stored)
            with stored.open("r+b") as stream:
                os.fsync(stream.fileno())
            data = {
                "id": identifier,
                "name": Path(name).name or "recording.mp4",
                "tuning": tuning,
                "bpm": bpm,
                "source_sha256": file_digest(stored),
                "phrase": phrase,
                "track": track,
                "rendered": rendered,
                "review": review_state(),
                "revision": 0,
                "requests": {},
            }
            if capture is not None:
                atomic_json(stage / "acoustics.json", capture)
                data["vision"] = {"status": "pending", "models": models, "reverse": reverse}
            atomic_json(stage / "preview.json", data)
            if stage.resolve().parent != self.root.resolve():
                raise OSError("Папка подготовки предпросмотра повреждена")
            stage.rename(self.root / identifier)
            return self.response(data)
        finally:
            remove_owned_folder(stage, self.root)

    def camera(self, identifier, request):
        from .preview_vision import visual_pass

        folder, data = self.read(identifier)
        current = data.get("vision") or {}
        required = "pending" if request.number is None else "anchor"
        if str(data["revision"]) != request.expected_version or current.get("status") != required:
            raise Conflict("Предпросмотр изменился. Откройте последнюю версию")
        if required == "anchor":
            proposal = current["proposal"]
            offset = request.number - proposal["anchor"]
            if offset < 0 or offset + proposal["numbers"][-1] > 24:
                raise ValueError("Номер не согласуется с видимыми ладами от 0 до 24")
        try:
            result, phrase = visual_pass(folder, data, request.number)
            if phrase is not None:
                rendered = phrase_preview(phrase, data["track"], 24, data["bpm"])
                data.update(phrase=phrase, rendered=rendered)
        except (ValueError, RuntimeError, OSError, cv2.error, IndexError, KeyError, TypeError):
            logging.getLogger(__name__).exception("Camera preview unavailable")
            result = {"status": "audio", "reason": "Не удалось проверить кадры. Сохранён звуковой вариант."}
        data.update(vision={**current, **result}, revision=data["revision"] + 1)
        atomic_json(folder / "preview.json", data)
        return self.response(data)

    def change(self, identifier, request):
        if publication_receipt(self.store, canonical_id(identifier)) is not None:
            raise Conflict("Партия уже открыта в проекте")
        folder, data = self.read(identifier)
        command = request.model_dump(
            exclude=({"idempotency_key"} if request.omit else {"idempotency_key", "omit"})
            | ({"fragment"} if request.fragment is None else set())
            | ({"fragment_indices"} if request.fragment_indices is None else set())
        )
        key = request.idempotency_key
        signature = json_digest(command)
        previous = data["requests"].get(key)
        if previous is not None:
            if previous != signature:
                raise Conflict("Ключ запроса уже использован для другого решения")
            return self.response(data)
        if str(data["revision"]) != request.expected_version:
            raise Conflict("Предпросмотр изменился. Откройте сохранённую версию")
        decision = PhraseDecision(
            observation_id=request.observation_id,
            choice=request.choice,
            omit=request.omit,
            fragment=request.fragment,
            fragment_indices=request.fragment_indices,
        )
        review = apply_decision(data["phrase"], data["review"], decision)
        rendered = data["rendered"]
        if review["choices"] != data["review"]["choices"] or review.get("omitted", []) != data["review"].get(
            "omitted", []
        ):
            choices = [PhraseChoice.model_validate(choice) for choice in review["choices"]]
            rendered = phrase_preview(
                data["phrase"],
                data["track"],
                24,
                data["bpm"],
                choices=choices,
                omitted=review.get("omitted", ()),
                meter=data.get("meter", "auto"),
                pickup_eighths=data.get("pickup_eighths"),
            )
        data.update(rendered=rendered, review=review, revision=data["revision"] + 1)
        if (data.get("vision") or {}).get("status") in ("pending", "anchor"):
            data["vision"] = {"status": "audio", "reason": "Сохранены ручные решения по звуку."}
        data["requests"][key] = signature
        atomic_json(folder / "preview.json", data)
        return self.response(data)

    def change_rhythm(self, identifier, request):
        if publication_receipt(self.store, canonical_id(identifier)) is not None:
            raise Conflict("Партия уже открыта в проекте")
        folder, data = self.read(identifier)
        signature = json_digest({"kind": "rhythm", **request.model_dump(exclude={"idempotency_key"})})
        key = request.idempotency_key
        previous = data["requests"].get(key)
        if previous is not None:
            if previous != signature:
                raise Conflict("Ключ запроса уже использован для другого решения")
            return self.response(data)
        if str(data["revision"]) != request.expected_version:
            raise Conflict("Предпросмотр изменился. Откройте сохранённую версию")
        selection = request.model_dump(include=set(RhythmSelection.model_fields))
        review = data["review"]
        rendered = phrase_preview(
            data["phrase"],
            data["track"],
            24,
            choices=[PhraseChoice.model_validate(choice) for choice in review["choices"]],
            omitted=review.get("omitted", ()),
            **selection,
        )
        data.update(**selection, rendered=rendered, revision=data["revision"] + 1)
        if (data.get("vision") or {}).get("status") in ("pending", "anchor"):
            data["vision"] = {"status": "audio", "reason": "Сохранены ручные решения по звуку."}
        data["requests"][key] = signature
        atomic_json(folder / "preview.json", data)
        return self.response(data)

    def commit(self, identifier, version):
        identifier = canonical_id(identifier)
        previous = publication_receipt(self.store, identifier)
        if previous is not None:
            if previous["version"] != version:
                raise Conflict("Проект уже сохранён из другой версии предпросмотра")
            self.remove_published_preview(identifier)
            return self.status(identifier)
        folder, data = self.read(identifier)
        if str(data["revision"]) != version:
            raise Conflict("Сохраните последнюю версию предпросмотра")
        preview = data["rendered"]
        gp = base64.b64decode(preview["gp_base64"], validate=True)
        receipt = {
            "id": identifier,
            "version": version,
            "source_sha256": data["source_sha256"],
            "gp_sha256": hashlib.sha256(gp).hexdigest(),
            "review": data["review"],
            "rhythm": {
                "bpm": preview["bpm"],
                "meter": preview.get("meter", "4/4"),
                "pickup_eighths": preview.get("pickup_eighths", 0),
                "subdivision": preview["subdivision"],
            },
            "clock_sha256": json_digest([preview["anchors"], preview["event_timing"]]),
            "algorithm": data["phrase"].get("algorithm"),
        }
        if data.get("vision"):
            receipt["camera"] = {k: v for k, v in data["vision"].items() if k != "proposal"}
        publish_recording(
            self.store,
            identifier,
            gp,
            folder / "source.mp4",
            data["name"],
            preview["anchors"],
            preview["event_timing"],
            receipt,
        )
        self.remove_published_preview(identifier)
        return self.status(identifier)

    def remove_published_preview(self, identifier):
        try:
            remove_owned_folder(self.root / identifier, self.root)
        except OSError as error:
            logging.getLogger(__name__).warning(
                "Published recording; preview cleanup failed (errno=%s)", error.errno
            )

    def discard(self, identifier):
        if publication_receipt(self.store, canonical_id(identifier)) is not None:
            raise Conflict("Партия уже сохранена в проекте")
        remove_owned_folder(self.folder(identifier), self.root)
