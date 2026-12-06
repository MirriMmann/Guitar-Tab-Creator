"""Headless project commands using the same storage and edit/export contracts."""

import argparse
import base64
import json
import shutil
import sys
from pathlib import Path
from threading import Event
from uuid import uuid4

from .api import Command, apply_command
from .domain import events_with_time
from .gp import call_worker, import_gp
from .media import prepare_media
from .project import Projects, public_project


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
        if args.command == "inspect":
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
