"""Explicit project deletion and disposal of reproducible caches only."""

import shutil
from typing import Literal
from uuid import UUID

from pydantic import Field, field_validator

from .domain import StrictModel
from .project import Conflict


class ProjectSelection(StrictModel):
    id: str
    revision: int = Field(ge=0)

    @field_validator("id")
    @classmethod
    def canonical_id(cls, value):
        return str(UUID(value))


class CleanupRequest(StrictModel):
    action: Literal["cache", "projects"]
    projects: list[ProjectSelection] = Field(default_factory=list, max_length=1000)


def linked(path):
    return path.is_symlink() or path.is_junction()


def safe_folder(store, project_id):
    folder = store.directory(project_id)
    if linked(folder) or folder.resolve().parent != store.root:
        raise ValueError("Папка проекта должна находиться непосредственно в хранилище приложения")
    return folder


def tree_files(folder):
    """Validate the entire tree before any removal, including Windows junctions."""
    pending, files = [folder], []
    while pending:
        current = pending.pop()
        for path in current.iterdir():
            if linked(path) or not path.resolve().is_relative_to(folder):
                raise ValueError("Проект содержит файловые ссылки; очистка такого проекта запрещена")
            if path.is_dir():
                pending.append(path)
            elif path.is_file():
                files.append(path)
            else:
                raise ValueError("В проекте найден неподдерживаемый тип файла")
    return files


def cache_folders(folder):
    assets = folder / "assets"
    if not assets.is_dir() or linked(assets):
        return []
    result = []
    for asset in assets.iterdir():
        try:
            if str(UUID(asset.name)) != asset.name:
                continue
        except ValueError:
            continue
        if linked(asset):
            raise ValueError("Очистка папки медиа со ссылкой запрещена")
        if not asset.is_dir():
            continue
        for name in ("analysis-cache", "vision-cache", "auto-hand-cache", "model-evidence-cache"):
            path = asset / name
            if linked(path):
                raise ValueError("Очистка кэша со ссылкой запрещена")
            if path.is_dir():
                result.append(path)
    return result


def storage_usage(store):
    with store.lock:
        projects = []
        for item in store.list():
            try:
                folder = safe_folder(store, item["id"])
                files = tree_files(folder)
                cache = [p for directory in cache_folders(folder) for p in tree_files(directory)]
                projects.append(
                    {
                        **item,
                        "bytes": sum(p.stat().st_size for p in files),
                        "cache_bytes": sum(p.stat().st_size for p in cache),
                        "cleanable": True,
                    }
                )
            except (OSError, ValueError):
                projects.append({**item, "bytes": 0, "cache_bytes": 0, "cleanable": False})
        return {
            "projects": projects,
            "cache_bytes": sum(p["cache_bytes"] for p in projects),
            "free_disk_bytes": shutil.disk_usage(store.root).free,
        }


def clean_storage(store, request):
    with store.lock:
        available = store.list()
        # Job registration and edits share this lock. A spawned worker is always
        # represented by a queued/running job before cleanup can acquire it.
        if any(j["status"] in ("queued", "running") for p in available for j in store.jobs(p["id"])):
            raise Conflict("Дождитесь завершения задач или отмените их перед очисткой")
        if request.action == "projects" and not request.projects:
            raise ValueError("Выберите хотя бы один проект")
        if request.action == "cache" and request.projects:
            raise ValueError("Очистка кэша не принимает список удаляемых проектов")
        ids = [p.id for p in request.projects]
        if len(set(ids)) != len(ids):
            raise ValueError("Проект выбран несколько раз")
        selections = request.projects if request.action == "projects" else available
        targets = []
        for selection in selections:
            identifier = selection.id if request.action == "projects" else selection["id"]
            folder = safe_folder(store, identifier)
            state = store.get(identifier)
            if request.action == "projects" and state["revision"] != selection.revision:
                raise Conflict("Проект изменился после выбора. Обновите список перед удалением")
            directories = [folder] if request.action == "projects" else cache_folders(folder)
            for directory in directories:
                files = tree_files(directory)
                targets.append((directory, sum(p.stat().st_size for p in files)))
        removed = 0
        for directory, size in targets:
            # Resolve and check absolute bounds immediately before recursive deletion.
            absolute = directory.resolve()
            if linked(directory) or not absolute.is_relative_to(store.root) or absolute == store.root:
                raise ValueError("Удаляемая папка находится вне хранилища проектов")
            shutil.rmtree(absolute)
            removed += size
        return {
            "removed_bytes": removed,
            "deleted_project_ids": ids,
            "free_disk_bytes": shutil.disk_usage(store.root).free,
        }
