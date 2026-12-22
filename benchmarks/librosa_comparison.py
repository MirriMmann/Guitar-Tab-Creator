"""Optional Librosa 0.11 comparison on the frozen development recordings.

Prepare/score in the project's environment. Infer in the separate hashed
Librosa environment; no research dependency is needed by the application.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    with path.open("x", encoding="utf8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(args):
    from threading import Event

    import av
    import numpy as np
    from scipy import signal

    from benchmarks.multimodal_evaluation import Dataset
    from benchmarks.recording_evaluation import Inputs, validate_inputs
    from tab_refiner.audio import AudioConfig, decode_pcm, extract_features, instrument_fmin

    dataset = Dataset.model_validate(read(args.dataset))
    inputs = Inputs.model_validate(read(args.inputs))
    dataset_hash, inputs_hash = digest(args.dataset), digest(args.inputs)
    media_root = args.media_root.resolve(strict=True)
    groups = validate_inputs(dataset, inputs, media_root, dataset_hash)
    args.output.mkdir(parents=True, exist_ok=False)
    recordings = []
    for case in inputs.cases:
        if case.purpose != "development":
            continue
        clip = groups[case.source_sha256][0]
        path = media_root / clip.source.relative_path
        with av.open(str(path)) as container:
            channels = len(container.streams.audio[0].codec_context.layout.channels)
        pcm = decode_pcm(path, channels, Event(), duration_seconds=clip.source.duration_us / 1e6)
        config = AudioConfig(fmin=instrument_fmin(clip.tuning))
        features = extract_features(pcm, config)
        channel = features["channel"]["selected"]
        mono = pcm.mean(axis=1) if channel == "sum" else pcm[:, channel]
        preprocessing = features["preprocess"]
        mono = signal.resample_poly((mono - preprocessing["dc"]) * preprocessing["gain"], 1, 2).astype(
            np.float32
        )
        file = args.output / f"{case.id}.npy"
        np.save(file, mono, allow_pickle=False)
        recordings.append(
            {
                "id": case.id,
                "pcm": file.name,
                "pcm_sha256": digest(file),
                "source_sha256": clip.source.sha256,
                "duration_us": clip.source.duration_us,
                "fmin": config.fmin,
                "fmax": config.fmax,
            }
        )
    validate_inputs(dataset, inputs, media_root, dataset_hash)
    if digest(args.dataset) != dataset_hash or digest(args.inputs) != inputs_hash:
        raise ValueError("frozen corpus changed")
    write(
        args.output / "prepared.json",
        {
            "dataset_sha256": dataset_hash,
            "inputs_sha256": inputs_hash,
            "recordings": recordings,
        },
    )


def infer(args):
    from importlib.metadata import version

    import librosa
    import numpy as np

    prepared = read(args.prepared / "prepared.json")
    results = []
    for item in prepared["recordings"]:
        path = args.prepared / item["pcm"]
        if digest(path) != item["pcm_sha256"]:
            raise ValueError("prepared PCM changed")
        mono = np.load(path, allow_pickle=False)
        start = perf_counter()
        novelty = librosa.onset.onset_strength(y=mono, sr=22050, hop_length=110, n_fft=1024, max_size=3)
        attacks = librosa.onset.onset_detect(onset_envelope=novelty, sr=22050, hop_length=110, units="time")
        onset_seconds = perf_counter() - start
        start = perf_counter()
        f0, voiced, _ = librosa.pyin(
            mono, sr=22050, fmin=item["fmin"], fmax=item["fmax"], frame_length=2048, hop_length=220
        )
        pitch_seconds = perf_counter() - start
        midis = librosa.hz_to_midi(f0)
        frames = librosa.frames_to_time(np.arange(len(f0)), sr=22050, hop_length=220)
        notes = []
        for index, onset in enumerate(attacks):
            end = min(attacks[index + 1] if index + 1 < len(attacks) else len(mono) / 22050, onset + 0.24)
            keep = (frames >= onset + 0.01) & (frames < end) & voiced & np.isfinite(midis)
            if not np.any(keep):
                continue
            values = midis[keep]
            keys, counts = np.unique(np.round(values).astype(int), return_counts=True)
            best = keys[np.argmax(counts)]
            notes.append(
                {
                    "onset_us": round(onset * 1e6),
                    "midi": float(np.median(values[np.round(values) == best])),
                }
            )
        results.append(
            {
                **item,
                "onset_seconds": onset_seconds,
                "pitch_seconds": pitch_seconds,
                "attack_times_us": [round(t * 1e6) for t in attacks],
                "notes": notes,
            }
        )
        print(item["id"], len(attacks), len(notes), round(pitch_seconds, 2), flush=True)
    write(
        args.output,
        {
            **prepared,
            "recordings": results,
            "packages": {name: version(name) for name in ("librosa", "numpy", "scipy", "numba", "llvmlite")},
            "parameters": {
                "rate": 22050,
                "onset_hop": 110,
                "onset_fft": 1024,
                "onset_max_size": 3,
                "pyin_hop": 220,
                "pyin_window": 2048,
                "pitch_window_after_onset_seconds": [0.01, 0.24],
            },
        },
    )


def score(args):
    from benchmarks.multimodal_evaluation import (
        Dataset,
        PredictedClip,
        Prediction,
        evaluate_clip,
        note_counts,
    )

    data = read(args.results)
    if digest(args.dataset) != data["dataset_sha256"]:
        raise ValueError("frozen reference changed")
    dataset = Dataset.model_validate(read(args.dataset))
    rows = []
    for result in data["recordings"]:
        clip = next(c for c in dataset.clips if c.id == result["id"])
        if clip.source.sha256 != result["source_sha256"] or clip.annotation != "complete":
            raise ValueError("recording or annotation changed")
        row = {
            "recording": clip.id,
            "onset_seconds": result["onset_seconds"],
            "pitch_seconds": result["pitch_seconds"],
            "fmin": result["fmin"],
            "fmax": result["fmax"],
        }
        for key, events in (
            ("onset", [{"onset_us": t, "midi": None} for t in result["attack_times_us"]]),
            ("pitch_onset", result["notes"]),
        ):
            prediction = PredictedClip(
                id=clip.id,
                source_sha256=clip.source.sha256,
                events=[Prediction(id=f"obs-{i}", **event) for i, event in enumerate(events)],
            )
            row[key] = evaluate_clip(clip, prediction)[key]
        rows.append(row)
    summary = {
        key: note_counts(
            *(sum(r[key][field] for r in rows) for field in ("matched", "predicted", "references"))
        )
        for key in ("onset", "pitch_onset")
    }
    write(
        args.output,
        {
            "dataset_sha256": data["dataset_sha256"],
            "inputs_sha256": data["inputs_sha256"],
            "packages": data["packages"],
            "parameters": data["parameters"],
            "scope": "Development recordings only; same original PCM channel and normalization. "
            "First-call time includes library initialization/JIT. No GP prior.",
            "recordings": rows,
            "summary": summary,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, inputs in (
        ("prepare", ("dataset", "inputs", "media-root")),
        ("infer", ("prepared",)),
        ("score", ("dataset", "results")),
    ):
        command = commands.add_parser(name)
        for field in (*inputs, "output"):
            command.add_argument("--" + field, type=Path, required=True)
        command.set_defaults(action=globals()[name])
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
