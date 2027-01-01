"""Immutable analysis artifacts and transactional, explicit review of proposals."""

import hashlib
import json
import threading
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from uuid import UUID, uuid4

import cv2

from .alignment import ALIGNMENT_VERSION, chord_comparison, compare_draft, draft_groups
from .audio import ALGORITHM as AUDIO_ALGORITHM
from .audio import AudioConfig, analyze_asset, check_cancel, instrument_fmin
from .automatic_hand import analyze_hand
from .domain import events_with_time, rational_value, validate_anchors
from .fusion import (
    TRANSCRIPTION_VERSION,
    combine,
    fusion_stale,
    recording_phrase,
    unreviewed_recording_fingerings,
)
from .gp import call_worker
from .media import Cancelled
from .project import Conflict, Projects, utc_now
from .techniques import analyze_techniques
from .vision import automatic_tracking, load_tracking
from .worker import execute


def fingerprint(state):
    data = {
        "alignment_algorithm": ALIGNMENT_VERSION,
        "audio_algorithm": AUDIO_ALGORITHM,
        "transcription_algorithm": TRANSCRIPTION_VERSION,
        "unreviewed_recording_fingerings": sorted(unreviewed_recording_fingerings(state)),
        "score": state["score"]["score_json"],
        "track": state["selected_track"],
        "frets": state["fret_count"],
        "anchors": state["anchors"],
        "timing": state["timing"],
        "locks": state["locks"],
        "range": state["range"],
        "assets": [
            {k: a.get(k) for k in ("id", "source_sha256", "offset_us", "scale", "status")}
            for a in state["assets"]
        ],
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def analysis_path(directory: Path, analysis_id: str):
    if not isinstance(analysis_id, str):
        raise FileNotFoundError("Анализ не найден")
    try:
        canonical = str(UUID(analysis_id))
    except ValueError as error:
        raise FileNotFoundError("Анализ не найден") from error
    return directory / "analyses" / f"{canonical}.json"


def load_analysis(directory, analysis_id, state=None):
    result = json.loads(analysis_path(directory, analysis_id).read_text(encoding="utf8"))
    if state is not None:
        expected = state.get("analysis_sessions", {}).get(analysis_id, result["input_fingerprint"])
        result["stale"] = fingerprint(state) != expected or fusion_stale(
            directory, state, result.get("fusion")
        )
        for p in result["proposals"]:
            p.update(state.get("reviews", {}).get(p["id"], {}))
    return result


def export_analysis_reports(directory, state):
    reports = []
    for path in sorted((directory / "analyses").glob("*.json")):
        result = load_analysis(directory, path.stem, state)
        reports.append(
            {
                **{k: v for k, v in result.items() if k != "features"},
                "audio_evidence": {
                    **{
                        k: result["features"][k]
                        for k in ("algorithm", "cache_key", "channel", "preprocess", "tuning_cents")
                    },
                    "attack_candidates": result["features"].get("attack_candidates", []),
                },
            }
        )
    return reports


def run_analysis(store: Projects, state, asset_id, config, start_us, end_us, analysis_id, cancel, progress):
    if not 0 <= start_us < end_us <= 600_000_000:
        raise ValueError("Участок должен находиться в пределах 0–600 секунд")
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    if track["tuning"] and "fmin" not in config.model_fields_set:
        config = config.model_copy(update={"fmin": instrument_fmin(track["tuning"])})
    asset = next(
        (a for a in state["assets"] if a["id"] == asset_id and a.get("has_audio") and a["status"] == "ready"),
        None,
    )
    if asset is None:
        raise ValueError("Выберите подготовленный ресурс со звуком")
    directory = store.directory(state["id"])
    source = directory / "assets" / asset_id / asset["source_file"]
    pitch_pool = [
        event["base_midi"] for event in state["score"]["events"] if event["track"] == state["selected_track"]
    ]
    audio_config = AudioConfig.model_validate(
        {k: v for k, v in config.model_dump().items() if k in AudioConfig.model_fields}
    )
    tracking = None
    video_status = None
    mode = getattr(config, "fusion", "off")
    if mode == "manual":
        tracking = load_tracking(directory, config.tracking_id, state)
        if tracking["stale"]:
            raise ValueError("Трекинг устарел; повторите отслеживание грифа")
    features = analyze_asset(source, asset, audio_config, start_us, end_us, cancel, progress, pitch_pool)
    audio_model = None
    hand_report = None
    local_models = getattr(config, "local_models", False)
    if local_models and config.profile == "mono-clean":
        from .model_runtime import asset_audio_model

        audio_model = asset_audio_model(source, asset, features, config, start_us, end_us, cancel, progress)
    from .model_audio import model_polyphonic

    recognition = getattr(config, "recognition", "auto")
    draft = draft_groups(state, start_us, end_us, config.alignment, allow_polyphonic=True)
    chord_draft = any(a["beat_position"] == b["beat_position"] for a, b in pairwise(draft))
    ready_model = audio_model is not None and audio_model["status"] == "ready"
    polyphonic = ready_model and (
        recognition == "chords"
        or (
            recognition == "auto"
            and (chord_draft or model_polyphonic(audio_model, track, state["fret_count"]))
        )
    )
    requires_polyphonic = (
        recognition == "chords" or (recognition == "auto" and chord_draft)
    ) and not polyphonic
    progress("alignment", "Сопоставление последовательностей с черновиком", 0, None)
    from .bass_attacks import refine_bass

    features = refine_bass(features, audio_model, track, state["fret_count"], recognition)
    if polyphonic or chord_draft:
        comparison = chord_comparison(
            state, features, audio_model if polyphonic else None, config, start_us, end_us, cancel
        )
    else:
        comparison = compare_draft(state, features, audio_config, start_us, end_us, cancel)
    if mode == "auto":
        tracking, video_status = automatic_tracking(
            store, state, asset_id, config, start_us, end_us, cancel, progress
        )
        if video_status.get("reason"):
            comparison["warnings"].append(video_status["reason"])
    fusion = None
    baseline = None
    automatic = None
    if tracking is not None and mode == "auto":
        try:
            automatic = analyze_hand(directory, state, tracking, cancel, progress)
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
            reason = f"Не удалось оценить область руки: {error}"
            video_status = {**video_status, "status": "tracking_unavailable", "reason": reason}
            comparison["warnings"].append(reason)
            tracking = None
    if tracking is not None:
        fallback = None
        if automatic is not None and local_models:
            from .model_runtime import hand_model

            hand_report = hand_model(
                directory,
                state,
                tracking,
                cancel,
                progress,
                observations=() if polyphonic else features["observations"],
                fallback=automatic,
            )
            if hand_report["status"] == "ready":
                fallback, automatic = automatic, hand_report
            else:
                comparison["warnings"].append(hand_report["reason"])
        progress("fusion", "Поиск вариантов аппликатуры с областью руки", 0, None)
        baseline = deepcopy(comparison)
        fusion = combine(
            state, features, comparison, config, tracking, cancel, start_us, end_us, automatic, fallback
        )
        if automatic is not None:
            comparison["warnings"] += automatic["warnings"]
    if audio_model is not None and audio_model["status"] != "ready":
        comparison["warnings"].append(audio_model["reason"])
    if requires_polyphonic:
        comparison["warnings"].append(
            "Для нескольких одновременно звучащих нот включите подготовленную локальную модель."
        )
    technique_report = None
    if getattr(config, "techniques", False) and not (polyphonic or chord_draft):
        progress("techniques", "Измерение кривых высоты и кандидатов техник", 0, None)
        technique_report = analyze_techniques(
            state, features, comparison, audio_config, start_us, end_us, cancel
        )
        comparison["proposals"] += technique_report.pop("proposals")
        comparison["warnings"] += technique_report["warnings"]
    result = {
        "schema_version": 1,
        "id": analysis_id,
        "project_id": state["id"],
        "input_revision": state["revision"],
        "input_fingerprint": fingerprint(state),
        "asset_id": asset_id,
        "range": {"start_us": start_us, "end_us": end_us},
        "config": config.model_dump(),
        "created_at": utc_now(),
        "features": features,
        **comparison,
    }
    result["transcription"] = recording_phrase(
        state, features, comparison, config, cancel, start_us, end_us, fusion, audio_model
    )
    if requires_polyphonic:
        result["transcription"]["status"] = "needs_polyphonic_model"
    if automatic is not None and tracking["summary"]["coverage"] >= 0.75:
        notes = result["transcription"]["notes"]
        visible = sum(bool(n["visual"]["weight"] or n["visual"].get("fret_proximity")) for n in notes)
        if len(notes) >= 3 and visible * 2 <= len(notes):
            result["warnings"].append(
                f"Видео дало сведения о положении руки у {visible} из {len(notes)} нот. "
                "Проверьте, что крайние опорные лады охватывают всю область игры."
            )
    if video_status is not None:
        result["video_status"] = video_status
    if local_models:
        if audio_model is None:
            audio_model = {
                "status": "skipped",
                "reason": "Для модели звука нужен профиль чистого инструмента",
            }
        if hand_report is None:
            hand_report = {
                "status": "skipped",
                "reason": "Для модели руки нужна автоматическая область и отслеженный гриф",
            }
        result["models"] = {
            "audio": audio_model,
            "hand": ({k: v for k, v in hand_report.items() if k != "frames"} if hand_report else None),
        }
    if fusion is not None:
        result.update(fusion=fusion, audio_draft_baseline=baseline)
    if technique_report is not None:
        result["technique_report"] = technique_report
    result["warnings"] += features["warnings"]
    check_cancel(cancel)
    path = analysis_path(directory, analysis_id)
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(f".{uuid4()}.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temporary.replace(path)
    return result


def review_proposal(state, directory, payload):
    result = load_analysis(directory, payload.get("analysis_id", ""))
    proposal = next((p for p in result["proposals"] if p["id"] == payload.get("proposal_id")), None)
    if proposal is None or payload.get("decision") not in ("accept", "reject"):
        raise ValueError("Выберите предложение и действие")
    reviews = state.setdefault("reviews", {})
    if proposal["id"] in reviews:
        raise Conflict("Предложение уже рассмотрено; используйте undo для отмены решения")
    if payload["decision"] == "reject":
        reviews[proposal["id"]] = {"status": "rejected", "analysis_id": result["id"]}
        return state
    expected = state.get("analysis_sessions", {}).get(result["id"], result["input_fingerprint"])
    if fingerprint(state) != expected or fusion_stale(directory, state, result.get("fusion")):
        raise Conflict("Входные данные изменились после анализа. Повторите анализ; ручные правки сохранены")
    if not proposal["actionable"] and not proposal.get("manual_reviewable", False):
        raise ValueError("Недостаточно данных для этой правки; используйте ручной редактор")
    events = events_with_time(state)
    members = [e for e in events if e["id"] in proposal["member_ids"]]
    note = next(e for e in members if e["id"] == proposal["event_id"])
    before = proposal["before"]
    patch = {}
    if proposal["kind"] in ("pitch", "fingering"):
        choice = payload.get("choice")
        selected = next(
            (
                a
                for a in proposal["alternatives"]
                if isinstance(choice, dict) and all(choice.get(k) == a[k] for k in ("string", "fret"))
            ),
            None,
        )
        if selected is None:
            raise ValueError("Подтвердите конкретную струну и лад из вариантов")
        if "midi" in choice and choice["midi"] != selected["midi"]:
            raise ValueError("Высота не соответствует выбранной струне и ладу")
        if selected.get("requires_pitch_confirmation") and (
            choice.get("confirm_pitch") is not True or choice.get("midi") != selected["midi"]
        ):
            raise ValueError("Прослушайте запись и явно подтвердите выбранную неоднозначную высоту")
        for member in members:
            locks = member["locked_fields"]
            if (
                "pitch" in locks
                or ("string" in locks and choice["string"] != member["string"])
                or ("fret" in locks and choice["fret"] != member["fret"])
            ):
                raise Conflict("Поле ноты закреплено вручную")
        if any(note[k] != before[k] for k in ("base_midi", "string", "fret")):
            raise Conflict("Нота уже изменилась; повторите анализ")
        patch = {k: choice[k] for k in ("string", "fret")}
        state["score"] = call_worker(
            "patch", score_json=state["score"]["score_json"], address=note["address"], patch=patch
        )
    elif proposal["kind"] == "technique":
        if any("technique" in e["locked_fields"] for e in members):
            raise Conflict("Техника закреплена вручную")
        choice = next((c for c in proposal["technique_choices"] if c["id"] == payload.get("choice")), None)
        if choice is None:
            raise ValueError("Выберите измерение или представление техники вручную")
        patch = choice["patch"]
        if patch:
            state["score"] = call_worker(
                "patch", score_json=state["score"]["score_json"], address=note["address"], patch=patch
            )
        state.setdefault("technique_measurements", {})[note["id"]] = {
            "analysis_id": result["id"],
            "proposal_id": proposal["id"],
            "measurement": proposal["measurement"],
            "notation_choice": choice,
        }
    elif proposal["kind"] == "sync_map":
        if state["anchors"] or state["timing"] or any("time" in e["locked_fields"] for e in events):
            raise Conflict("В проекте уже есть ручная привязка. Повторите анализ")
        patch = {"anchors": validate_anchors(proposal["target_anchors"])}
        state["anchors"] = patch["anchors"]
        state["manual_sync_override"] = False
        state["automatic_anchors"] = patch["anchors"]
    elif proposal["kind"] == "sync_anchor":
        beat = proposal["target_beat"]
        if rational_value(note["beat_position"]) != rational_value(beat):
            raise Conflict("Положение ноты изменилось; повторите анализ")
        if any("time" in e["locked_fields"] for e in members):
            raise Conflict("Время ноты закреплено вручную")
        if any(rational_value(a["beat"]) == rational_value(beat) for a in state["anchors"]):
            raise Conflict("На этой доле уже есть ручной якорь; он не заменён")
        patch = {"beat": beat, "time_us": proposal["target_onset_us"]}
        state["anchors"] = validate_anchors([*state["anchors"], patch])
        state["manual_sync_override"] = True
    elif proposal["kind"] == "timing":
        if any("time" in e["locked_fields"] for e in members):
            raise Conflict("Время ноты закреплено вручную")
        patch = {"onset_us": proposal["target_onset_us"], "offset_us": proposal["target_offset_us"]}
        # Preserve the relative positions of written tied notes within the one
        # acoustic event; the group remains one pitch and the GP rhythm is intact.
        old_start = members[0]["onset_us"]
        old_end = max(e["offset_us"] for e in members)
        ratio = (patch["offset_us"] - patch["onset_us"]) / max(1, old_end - old_start)
        for member in members:
            state["timing"][member["id"]] = {
                "onset_us": round(patch["onset_us"] + (member["onset_us"] - old_start) * ratio),
                "offset_us": round(patch["onset_us"] + (member["offset_us"] - old_start) * ratio),
            }
    else:
        raise ValueError("Этот тип предложения требует ручного редактирования")
    reviews[proposal["id"]] = {
        "status": "accepted",
        "analysis_id": result["id"],
        "accepted_patch": patch,
        "event_id": note["id"],
        "before": before,
        "reason": proposal["reason"],
    }
    if proposal["kind"] in ("pitch", "fingering"):
        reviews[proposal["id"]].update(
            accepted_midi=selected["midi"],
            pitch_confirmed_manually=bool(selected.get("requires_pitch_confirmation")),
        )
    if proposal["kind"] in ("sync_anchor", "sync_map"):
        # A changed clock requires new correspondence, unlike a pitch-only review.
        state.setdefault("analysis_sessions", {}).pop(result["id"], None)
    else:
        state.setdefault("analysis_sessions", {})[result["id"]] = fingerprint(state)
    return state


class AnalysisJobs:
    def __init__(self, store, executor, cancels):
        self.store, self.executor, self.cancels = store, executor, cancels
        self.start_lock = store.lock

    def start(self, project_id, asset_id, config, expected_revision, key, start_us=None, end_us=None):
        with self.start_lock:
            state = self.store.get(project_id)
            request = {
                "asset_id": asset_id,
                "config": config.model_dump(),
                "revision": expected_revision,
                "range": [start_us, end_us],
            }
            digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            for existing in self.store.jobs(project_id):
                if existing.get("request_key") == key:
                    if existing.get("request_digest") != digest:
                        raise Conflict("Ключ запуска анализа уже использован для других параметров")
                    return existing
            if state["revision"] != expected_revision:
                raise Conflict("Перед анализом обновите ревизию проекта")
            if any(j["status"] in ("queued", "running") for j in self.store.jobs(project_id)):
                raise Conflict("Дождитесь текущей задачи или отмените её")
            start_us = state["range"]["start_us"] if start_us is None else start_us
            end_us = state["range"]["end_us"] if end_us is None else end_us
            if not 0 <= start_us < end_us <= 600000000:
                raise ValueError("Неверный диапазон анализа")
            job = {
                "id": str(uuid4()),
                "kind": "analysis",
                "project_id": project_id,
                "asset_id": asset_id,
                "status": "queued",
                "stage": "queued",
                "message": "Ожидание аудиоанализа",
                "project_revision": expected_revision,
                "request_key": key,
                "request_digest": digest,
                "created_at": utc_now(),
                "completed_units": 0,
                "total_units": None,
            }
            event = threading.Event()
            self.cancels[job["id"]] = event
            self.store.put_job(project_id, job)
            self.executor.submit(self.run, job, state, config, start_us, end_us, event)
            return job

    def run(self, job, state, config, start_us, end_us, cancel):
        def progress(stage, message, completed=0, total=None):
            job.update(
                status="running", stage=stage, message=message, completed_units=completed, total_units=total
            )
            self.store.put_job(state["id"], job)

        try:
            progress("starting", "Запуск отдельного процесса анализа", 0, None)
            result = execute(
                run_analysis,
                (self.store, state, job["asset_id"], config, start_us, end_us, job["id"]),
                cancel,
                progress,
            )
            stale = load_analysis(
                self.store.directory(state["id"]), result["id"], self.store.get(state["id"])
            )["stale"]
            job.update(
                status="completed",
                stage="done",
                analysis_id=result["id"],
                **(
                    {
                        "tracking_id": result["fusion"]["tracking_id"],
                        "tracking_asset_id": result["fusion"]["video_asset_id"],
                    }
                    if result.get("fusion")
                    else {}
                ),
                stale=stale,
                message="Анализ готов; входы изменились, требуется повтор" if stale else "Аудиосверка готова",
            )
        except Exception as error:  # noqa: BLE001 -- persist background failures for recovery and UI
            job.update(
                status="cancelled" if isinstance(error, Cancelled) else "failed",
                message=str(error) or "Анализ отменён",
            )
        finally:
            self.store.put_job(state["id"], job)
            self.cancels.pop(job["id"], None)
