"""Headless project commands using the same storage and edit/export contracts."""

import argparse
import base64
import json
import shutil
import sys
from pathlib import Path
from threading import Event
from uuid import uuid4

from .analysis import export_analysis_reports, load_analysis, review_proposal, run_analysis
from .api import Command, apply_command
from .backup import export_backup, restore_backup
from .domain import events_with_time
from .fusion import AnalysisConfig, motion_experiment
from .gp import call_worker, import_gp
from .media import prepare_media
from .project import Projects, public_project
from .rhythm import RhythmRequest, apply_plan, export_rhythm_plans, load_plan, make_plan
from .runtime import diagnostics
from .vision import TrackingConfig, export_vision_reports, load_tracking, run_tracking


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tab-refiner", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--tab", type=Path, required=True)
    create.add_argument("--media", type=Path)
    create.add_argument("--output", type=Path, required=True, help="Каталог для проектов")
    create.add_argument("--name", default="")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("project", type=Path)
    inspect.add_argument("--analysis")
    inspect.add_argument("--tracking")
    inspect.add_argument("--rhythm-plan")
    backup = sub.add_parser("backup")
    backup.add_argument("project", type=Path)
    backup.add_argument("--output", required=True, type=Path)
    restore = sub.add_parser("restore")
    restore.add_argument("--input", required=True, type=Path)
    restore.add_argument("--output", required=True, type=Path)
    doctor = sub.add_parser("diagnostics")
    doctor.add_argument("--data", required=True, type=Path)
    grid = sub.add_parser("rhythm-grid")
    grid.add_argument("project", type=Path)
    grid.add_argument("--input", type=Path, required=True)
    preview = sub.add_parser("rhythm-preview")
    preview.add_argument("project", type=Path)
    preview.add_argument("--analysis")
    preview.add_argument("--manual", action="store_true")
    preview.add_argument("--auto-grid", action="store_true", help="Оценить темп по атакам")
    preview.add_argument("--meter", choices=("auto", "4/4", "3/4", "6/8"), default="auto")
    preview.add_argument("--pickup-eighths", type=int, help="Затакт в восьмых")
    apply_rhythm = sub.add_parser("rhythm-apply")
    apply_rhythm.add_argument("project", type=Path)
    apply_rhythm.add_argument("--plan", required=True)
    apply_rhythm.add_argument("--variant", type=int, default=0)
    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("project", type=Path)
    calibrate.add_argument("--input", type=Path, required=True, help="JSON ключевого кадра с asset_id и PTS")
    hand = sub.add_parser("hand-range")
    hand.add_argument("project", type=Path)
    hand.add_argument("--input", type=Path, required=True, help="JSON ручной области ладов в исходных PTS")
    motion = sub.add_parser("hand-motion", help="Эксперимент движения, не влияет на предложения")
    motion.add_argument("project", type=Path)
    motion.add_argument("--tracking", required=True)
    motion.add_argument("--output", type=Path, required=True)
    track = sub.add_parser("track")
    track.add_argument("project", type=Path)
    track.add_argument("--asset", required=True)
    track.add_argument("--range", help="Начало:конец в секундах основной шкалы")
    track.add_argument("--sample-fps", type=int, default=15)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("project", type=Path)
    analyze.add_argument("--asset")
    analyze.add_argument("--profile", choices=("mono-clean", "mix"), default="mono-clean")
    analyze.add_argument("--alignment", choices=("order", "rhythm"), default="order")
    analyze.add_argument("--channel", choices=("auto", "left", "right", "sum"), default="auto")
    analyze.add_argument("--range", help="Начало:конец в секундах")
    analyze.add_argument("--speed-pitch", choices=("preserved", "changed", "unknown"), default="preserved")
    analyze.add_argument("--fusion", choices=("off", "manual", "auto"), default="off")
    analyze.add_argument("--tracking", help="UUID сохранённого трекинга для объединения")
    analyze.add_argument("--techniques", action="store_true")
    review = sub.add_parser("review")
    review.add_argument("project", type=Path)
    review.add_argument("--analysis", required=True)
    review.add_argument("--proposal", required=True)
    review.add_argument(
        "--choice", help='JSON: {"string":1,"fret":12} либо ID техники как JSON-строка "notation"'
    )
    review.add_argument("--reject", action="store_true")
    edit = sub.add_parser("edit")
    edit.add_argument("project", type=Path)
    edit.add_argument("--event", required=True)
    edit.add_argument("--patch", required=True, help='JSON, например {"fret":3}')
    for name in ("undo", "redo"):
        sub.add_parser(name).add_argument("project", type=Path)
    export = sub.add_parser("export")
    export.add_argument("project", type=Path)
    export.add_argument("--format", choices=("gp", "midi", "json"), default="gp")
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "restore":
            store = Projects(args.output)
            restored = restore_backup(store, args.input)
            print(store.directory(restored["id"]))
            return 0
        if args.command == "diagnostics":
            print(json.dumps(diagnostics(Projects(args.data)), ensure_ascii=False, indent=2))
            return 0
        if args.command == "create":
            data = args.tab.read_bytes()
            store = Projects(args.output)
            state = store.create(import_gp(data), data, args.name, args.tab.name)
            if args.media:
                asset_id = str(uuid4())
                folder = store.directory(state["id"]) / "assets" / asset_id
                folder.mkdir()
                source = folder / ("source" + args.media.suffix.lower())
                shutil.copyfile(args.media, source)
                metadata = prepare_media(source, folder, Event(), lambda a, b: print(b, file=sys.stderr))
                asset = {
                    **metadata,
                    "id": asset_id,
                    "name": args.media.name,
                    "source_file": source.name,
                    "status": "ready",
                }
                state = store.change(
                    state["id"],
                    state["revision"],
                    str(uuid4()),
                    {"kind": "media_import"},
                    lambda s: {
                        **s,
                        "assets": [asset],
                        "range": {"start_us": 0, "end_us": metadata["duration_us"]},
                    },
                    "Импорт медиа",
                )
            print(store.directory(state["id"]))
            return 0
        path = args.project.resolve()
        store = Projects(path.parent)
        state = store.get(path.name)
        if args.command == "backup":
            if args.output.exists():
                raise ValueError("Файл уже существует; выберите новое имя резервной копии")
            print(export_backup(store, state["id"], args.output))
        elif args.command == "rhythm-preview":
            plan = make_plan(
                state,
                path,
                RhythmRequest(
                    analysis_id=args.analysis,
                    source="manual" if args.manual else "analysis",
                    auto_grid=args.auto_grid,
                    meter=args.meter,
                    pickup_eighths=args.pickup_eighths,
                ),
            )
            print(json.dumps({"plan_id": plan["id"], "variants": len(plan["variants"])}))
        elif args.command == "rhythm-apply":
            payload = {"plan_id": args.plan, "variant": args.variant}
            state = store.change(
                state["id"],
                state["revision"],
                str(uuid4()),
                {"kind": "rhythm_apply", "payload": payload},
                lambda s: apply_plan(s, path, payload),
                "Восстановление ритма",
            )
            print(json.dumps({"revision": state["revision"]}))
        elif args.command == "inspect" and args.rhythm_plan:
            print(json.dumps(load_plan(path, args.rhythm_plan, state), ensure_ascii=False, indent=2))
        elif args.command == "hand-motion":
            result = motion_experiment(path, state, args.tracking, Event())
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
            print(args.output)
        elif args.command in ("calibrate", "hand-range", "rhythm-grid"):
            payload = json.loads(args.input.read_text(encoding="utf8"))
            command = Command(
                expected_revision=state["revision"],
                idempotency_key=str(uuid4()),
                kind={"calibrate": "calibration", "hand-range": "hand_range", "rhythm-grid": "rhythm_grid"}[
                    args.command
                ],
                payload=payload,
            )
            state = store.change(
                state["id"],
                state["revision"],
                command.idempotency_key,
                command.model_dump(),
                lambda s: apply_command(s, command),
                "Калибровка грифа",
            )
            print(json.dumps({"revision": state["revision"]}))
        elif args.command == "track":
            start, end = (
                [round(float(v) * 1e6) for v in args.range.split(":")]
                if args.range
                else (state["range"]["start_us"], state["range"]["end_us"])
            )
            result = run_tracking(
                store,
                state,
                args.asset,
                TrackingConfig(sample_fps=args.sample_fps),
                start,
                end,
                str(uuid4()),
                Event(),
                lambda stage, message, *rest: print(message, file=sys.stderr),
            )
            store.put_job(
                state["id"],
                {
                    "id": result["id"],
                    "tracking_id": result["id"],
                    "kind": "vision",
                    "asset_id": args.asset,
                    "status": "completed",
                    "created_at": result["created_at"],
                    "project_revision": state["revision"],
                },
            )
            print(json.dumps({"tracking_id": result["id"], "summary": result["summary"]}))
        elif args.command == "inspect" and args.tracking:
            print(json.dumps(load_tracking(path, args.tracking, state), ensure_ascii=False, indent=2))
        elif args.command == "analyze":
            asset = args.asset or next(
                (a["id"] for a in state["assets"] if a.get("has_audio") and a["status"] == "ready"), None
            )
            start, end = (
                [round(float(v) * 1e6) for v in args.range.split(":")]
                if args.range
                else (state["range"]["start_us"], state["range"]["end_us"])
            )
            config = AnalysisConfig(
                profile=args.profile,
                alignment=args.alignment,
                channel=args.channel,
                speed_pitch=args.speed_pitch,
                fusion=args.fusion,
                tracking_id=args.tracking,
                techniques=args.techniques,
            )
            result = run_analysis(
                store,
                state,
                asset,
                config,
                start,
                end,
                str(uuid4()),
                Event(),
                lambda stage, message, *rest: print(message, file=sys.stderr),
            )
            store.put_job(
                state["id"],
                {
                    "id": result["id"],
                    "kind": "analysis",
                    "status": "completed",
                    "analysis_id": result["id"],
                    "created_at": result["created_at"],
                    "project_revision": result["input_revision"],
                },
            )
            print(json.dumps({"analysis_id": result["id"], "proposals": len(result["proposals"])}))
        elif args.command == "review":
            payload = {
                "analysis_id": args.analysis,
                "proposal_id": args.proposal,
                "decision": "reject" if args.reject else "accept",
                "choice": json.loads(args.choice) if args.choice else None,
            }
            state = store.change(
                state["id"],
                state["revision"],
                str(uuid4()),
                {"kind": "review", "payload": payload},
                lambda s: review_proposal(s, path, payload),
                "Аудиопредложение",
            )
            print(json.dumps({"revision": state["revision"]}))
        elif args.command == "inspect" and args.analysis:
            print(json.dumps(load_analysis(path, args.analysis, state), ensure_ascii=False, indent=2))
        elif args.command == "inspect":
            result = public_project(state)
            result["score"].pop("score_json")
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command in ("edit", "undo", "redo"):
            command = Command(
                expected_revision=state["revision"],
                idempotency_key=str(uuid4()),
                kind="note" if args.command == "edit" else args.command,
                payload={"id": args.event, "patch": json.loads(args.patch)} if args.command == "edit" else {},
            )
            state = store.change(
                state["id"],
                command.expected_revision,
                command.idempotency_key,
                command.model_dump(exclude={"expected_revision", "idempotency_key"}),
                lambda s: apply_command(s, command),
                command.kind,
            )
            print(json.dumps({"id": state["id"], "revision": state["revision"]}))
        else:
            if args.format == "json":
                data = json.dumps(
                    {
                        "project_id": state["id"],
                        "revision": state["revision"],
                        "original_events": state["original_events"],
                        "events": events_with_time(state),
                        "reviews": state.get("reviews", {}),
                        "technique_measurements": state.get("technique_measurements", {}),
                        "rhythm_grids": state.get("rhythm_grids", {}),
                        "rhythm_edits": state.get("rhythm_edits", []),
                        "phrase_reviews": state.get("phrase_reviews", {}),
                        "phrase_rhythms": state.get("phrase_rhythms", {}),
                        "phrase_applications": state.get("phrase_applications", []),
                        "rhythm_plans": export_rhythm_plans(path, state),
                        "analyses": export_analysis_reports(path, state),
                        "vision": state.get("vision", {"calibrations": []}),
                        "tracking_reports": export_vision_reports(path, state),
                    },
                    ensure_ascii=False,
                    indent=2,
                ).encode()
            else:
                if any(d["track"] == state["selected_track"] for d in state["score"]["diagnostics"]):
                    raise ValueError("Исправьте длительности отмеченных тактов")
                result = call_worker(
                    "export" if args.format == "gp" else "midi", score_json=state["score"]["score_json"]
                )
                data = base64.b64decode(result["data"])
            with args.output.open("xb") as output:
                output.write(data)
            print(args.output)
        return 0
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
