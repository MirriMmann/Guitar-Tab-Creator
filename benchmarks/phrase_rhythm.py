"""Re-run both phrase renderers on frozen input. Emit only aggregate rhythm metrics."""

import argparse
import base64
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean

from tab_refiner.gp import import_gp
from tab_refiner.phrase_preview import phrase_preview


def controls():
    # Hand-defined rhythm exercises, one open string. Positions in quarter beats.
    yield "drift", [(i / 2, (i + 1) / 2) for i in range(26)], None, 0.5
    yield "triplets", [(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1), (1, 1.5), (1.5, 2), (2, 3)], 120, 0
    yield "pause", [(0, 0.5), (0.5, 1), (1.5, 2.5), (3.5, 4.5), (8, 8.5), (8.5, 9)], 120, 0
    yield "short", [(0, 0.125), (0.25, 0.375), (0.5, 0.75), (0.75, 1), (1, 1.25)], 120, 0


def exercise(name, spans):
    def time(b):
        return 1_000_000 + round(500_000 * b + (2800 * b * (b - 13) if name == "drift" else 0))

    notes = [
        {
            "observation_id": str(i),
            "midi": 64,
            "string": 1,
            "fret": 0,
            "onset_us": time(b),
            "offset_us": time(e),
        }
        for i, (b, e) in enumerate(spans)
    ]
    accents = [{"onset_us": n["onset_us"], "level": 1 if i % 8 == 1 else 0.3} for i, n in enumerate(notes)]
    return {
        "phrase": {"status": "provisional", "notes": notes, "excluded": [], "rhythm_accents": accents},
        "track": {"tuning": [64, 59, 55, 50, 45, 40], "capo": 0},
    }


def rational(v):
    return Fraction(v["num"], v["den"])


def summary(result, score, spans=None, pickup=0):
    events = score["events"]
    raw = json.loads(score["score_json"])
    bars = raw["tracks"][0]["staves"][0]["bars"]
    beats = [b for bar in bars for b in bar["voices"][0]["beats"]]
    ties = [e for e in events if e["tie"]]
    cross = sum(e["beat_index"] == 0 for e in ties)
    metrics = result["timing_metrics"]
    report = {
        "attacks": len(events) - len(ties),
        "bpm": result["bpm"],
        "meter": result["meter"],
        "pickup_eighths": result["pickup_eighths"],
        "local_clock": result.get("local_clock", False),
        "resolution": result["subdivision"],
        "bars": len(bars),
        "ties": len(ties),
        "cross_bar": cross,
        "within_bar": len(ties) - cross,
        "short_symbols": sum(b["duration"] >= 32 for b in beats),
        "rests": metrics["internal_rest_count"],
        **{k: round(metrics[k], 2) for k in ("onset_mae_ms", "offset_mae_ms", "duration_mae_ms")},
    }
    if spans:
        positions = []
        for e in events:
            if not e["tie"]:
                positions.append([rational(e["beat_position"]), 0, e["bar"]])
            positions[-1][1] += rational(e["duration_beats"])
        errors = [
            (abs(t - a), abs(length - (b - a)), bar != ((a - pickup) // 4 + 1 if pickup else a // 4))
            for (t, length, bar), (a, b) in zip(positions, spans, strict=True)
        ]
        report.update(
            onset_mae_beats=round(mean(float(x) for x, _, _ in errors), 5),
            duration_mae_beats=round(mean(float(y) for _, y, _ in errors), 5),
            wrong_bar=sum(int(z) for _, _, z in errors),
            gp7_manual_edits=None,
        )
    return report


def render(data, bpm, contextual, path):
    result = phrase_preview(**data, fret_count=24, bpm=bpm, contextual=contextual)
    path.write_bytes(base64.b64decode(result["gp_base64"]))
    return {"result": result, "score": import_gp(path.read_bytes())}


def compare(name, data, directory, bpm=None, spans=None, pickup=0, cache=False):
    report = {}
    signatures = []
    for variant in ("before", "after"):
        frozen = directory / f"{name}-{variant}.json"
        if cache and frozen.exists():
            output = json.loads(frozen.read_text(encoding="utf8"))
        else:
            output = render(data, bpm, variant == "after", directory / f"{name}-{variant}.gp")
        score = output["score"]
        if score["diagnostics"]:
            raise ValueError("Invalid reimport")
        signatures.append([(e["base_midi"], e["string"], e["fret"]) for e in score["events"] if not e["tie"]])
        report[variant] = summary(**output, spans=spans, pickup=pickup)
    if signatures[0] != signatures[1]:
        raise ValueError("Changed pitches, strings or attack ordering")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cached-recordings", action="store_true")
    parser.add_argument("--recordings", nargs="*", default=[])
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, spans, bpm, pickup in controls():
        results[name] = compare(name, exercise(name, spans), root, bpm, spans, pickup)
        print(name, results[name]["after"], flush=True)
    for name in args.recordings:
        data = json.loads((root / f"{name}-frozen.json").read_text(encoding="utf8"))
        results[name] = compare(name, data, root, cache=args.cached_recordings)
    (root / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
