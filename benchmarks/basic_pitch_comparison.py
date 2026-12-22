"""Prepare, run and verify the optional local Basic Pitch experiment (Issue #7)."""

import argparse
import hashlib
import os
import platform
import sys
from dataclasses import asdict
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

from benchmarks.librosa_comparison import digest, read, write

WHEEL = "basic_pitch-0.4.0-py2.py3-none-any.whl"
WHEEL_URL = (
    "https://files.pythonhosted.org/packages/99/0e/3a36d22562daeb0ae3c78ac78da3f8dba96543c5576ed57d4acb8ddbab5b/"
    + WHEEL
)
WHEEL_SHA256 = "738adb503aae7fdfc7d1e1511aa0ce35052315f260a19531ef4c356708425db0"
UPSTREAM_FILES = {
    "LICENSE": "929c910bae2152fa87199a5d0660e09263419b7eee6d4b301d05ee2aaf211c37",
    "NOTICE": "b810e55c0e3b520fabb45fc2ccc74880187bf84e309971968541cc812dcde905",
    "basic_pitch/__init__.py": "808fdb533896d7682441a15008a002884333e5a0344637d61f3424764229be4a",
    "basic_pitch/constants.py": "3374330dbf374cc4ba3d76eba6aad06e089a40252c4c68b3bf93510bd7b37214",
    "basic_pitch/inference.py": "b2dd343a318b85ee91c6d660eae2f48d7e39a8678d82575ab606c1c3617a6269",
    "basic_pitch/note_creation.py": "9c813509acf57ed9b902d2b9fcd9f8118b2c5ffe568a06df9cfa60f5c5ee2572",
    "basic_pitch/commandline_printing.py": "bfdff2ed9f27ed2e609f0c0b2075defd09e9ce00fa2278999698de8a370df175",
    "basic_pitch/saved_models/icassp_2022/nmp.onnx": "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec",
}


def verify_upstream(root):
    if any(digest(root / path) != expected for path, expected in UPSTREAM_FILES.items()):
        raise ValueError("Official Basic Pitch reference files changed")


def fetch(args):
    """Explicit setup only. The official wheel's relevant files match the pinned Git commit."""
    with urlopen(WHEEL_URL, timeout=60) as response:
        data = response.read(2 * 1024**2 + 1)
    if hashlib.sha256(data).hexdigest() != WHEEL_SHA256:
        raise ValueError("Basic Pitch wheel checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    with ZipFile(BytesIO(data)) as archive:
        for relative, expected in UPSTREAM_FILES.items():
            name = (
                relative if relative.startswith("basic_pitch/") else f"basic_pitch-0.4.0.dist-info/{relative}"
            )
            content = archive.read(name)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Unexpected upstream content: {relative}")
            path = args.output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    verify_upstream(args.output)
    (args.output / WHEEL).write_bytes(data)


def prepare(args):
    import av
    import numpy as np
    from scipy.signal import resample_poly

    from benchmarks.basic_pitch_onnx import MAX_SAMPLES, validate_pcm
    from benchmarks.basic_pitch_probes import SEED, generate_probes
    from benchmarks.multimodal_evaluation import Clip, Dataset
    from benchmarks.process_memory import peak_memory
    from benchmarks.recording_evaluation import Inputs, predictions_from, validate_inputs
    from tab_refiner.audio import ALGORITHM, decode_pcm
    from tab_refiner.fusion import TRANSCRIPTION_VERSION, recognize_recording

    dataset_hash, inputs_hash = digest(args.dataset), digest(args.inputs)
    dataset = Dataset.model_validate(read(args.dataset))
    inputs = Inputs.model_validate(read(args.inputs))
    root = args.media_root.resolve(strict=True)
    groups = validate_inputs(dataset, inputs, root, dataset_hash)
    args.output.mkdir(parents=True, exist_ok=False)
    recordings = []
    cancel = Event()

    def add_recording(case_id, clip, samples, purpose, decode_seconds, synthetic=False):
        started = perf_counter()
        phrase, features = recognize_recording(
            samples,
            {"index": 0, "tuning": clip.tuning, "capo": clip.capo},
            clip.fret_count,
            clip.source.duration_us,
            cancel,
        )
        classical_seconds = perf_counter() - started
        observations = features["observations"]
        started = perf_counter()
        if samples.ndim == 1:
            mono = samples
        else:
            channel = features["channel"]["selected"]
            mono = samples.mean(axis=1) if channel == "sum" else samples[:, channel]
        preprocessing = features["preprocess"]
        mono = resample_poly((mono - preprocessing["dc"]) * preprocessing["gain"], 1, 2).astype(np.float32)
        validate_pcm(mono)
        filename = f"pcm-{len(recordings):02d}.npy"
        path = args.output / filename
        np.save(path, mono, allow_pickle=False)
        observations_stream = predictions_from(case_id, clip.source, observations)
        phrase_stream = predictions_from(case_id, clip.source, observations, phrase)
        recordings.append(
            {
                "id": case_id,
                "purpose": purpose,
                "synthetic": synthetic,
                "instrument": clip.instrument,
                "source_sha256": clip.source.sha256,
                "duration_us": clip.source.duration_us,
                "pcm": filename,
                "pcm_samples": len(mono),
                "pcm_sha256": digest(path),
                "pcm_duration_us": min(clip.source.duration_us, round(len(mono) / 22050 * 1e6)),
                "min_midi": min(clip.tuning) + clip.capo,
                "max_midi": max(clip.tuning) + clip.fret_count,
                "decode_seconds": decode_seconds,
                "classical_seconds": classical_seconds,
                "model_pcm_seconds": perf_counter() - started,
                "classical_observations": observations_stream.model_dump(),
                "classical": phrase_stream.model_dump(),
                "observations": observations,
                "attack_candidates": features["attack_candidates"],
                "synthetic_clip": clip.model_dump() if synthetic else None,
                "process_peak_working_set_bytes": peak_memory(),
            }
        )
        print(case_id, "classical", len(phrase_stream.events), round(classical_seconds, 2), flush=True)

    for case in inputs.cases:
        clip = groups[case.source_sha256][0]
        if clip.source.duration_us > 120_000_000:
            raise ValueError("Recording exceeds the 120-second experiment limit")
        source = root / clip.source.relative_path
        started = perf_counter()
        with av.open(str(source)) as container:
            channels = len(container.streams.audio[0].codec_context.layout.channels)
        pcm = decode_pcm(source, channels, cancel, duration_seconds=clip.source.duration_us / 1e6)
        if len(pcm) > 2 * MAX_SAMPLES:
            raise ValueError("Decoded PCM exceeds the experiment limit")
        add_recording(case.id, clip, pcm, case.purpose, perf_counter() - started)
    for pcm, reference in generate_probes():
        clip = Clip.model_validate(reference)
        add_recording(clip.id, clip, pcm, "synthetic", 0.0, synthetic=True)
    validate_inputs(dataset, inputs, root, dataset_hash)
    if digest(args.dataset) != dataset_hash or digest(args.inputs) != inputs_hash:
        raise ValueError("Frozen corpus changed during preparation")
    write(
        args.output / "prepared.json",
        {
            "dataset_sha256": dataset_hash,
            "inputs_sha256": inputs_hash,
            "sample_rate": 22050,
            "classical_algorithm": ALGORITHM,
            "phrase_algorithm": TRANSCRIPTION_VERSION,
            "probe_seed": SEED,
            "packages": {name: version(name) for name in ("numpy", "scipy", "av")},
            "recordings": recordings,
        },
    )


def load_pcm(root, item):
    import numpy as np

    from benchmarks.basic_pitch_onnx import validate_pcm

    path = root / item["pcm"]
    if path.parent != root or digest(path) != item["pcm_sha256"]:
        raise ValueError("Prepared PCM changed")
    samples = np.load(path, allow_pickle=False, mmap_mode="r")
    validate_pcm(samples)
    if len(samples) != item["pcm_samples"]:
        raise ValueError("Prepared PCM length changed")
    return samples


def infer(args):
    import numpy as np

    from benchmarks.basic_pitch_onnx import (
        MEMORY_BUDGET_BYTES,
        MODEL_SHA256,
        PROFILES,
        UPSTREAM_COMMIT,
        BasicPitchOnnx,
        check_memory,
        note_candidates,
    )

    prepared_file = args.prepared / "prepared.json"
    prepared = read(prepared_file)
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    model = BasicPitchOnnx(args.model)
    setup_seconds = perf_counter() - started
    results = []
    cancel = Event()
    for index, item in enumerate(prepared["recordings"]):
        pcm = load_pcm(args.prepared, item)
        started = perf_counter()
        activations = model.infer(pcm, cancel)
        inference_seconds = perf_counter() - started
        profiles = {}
        for name, settings in PROFILES.items():
            started = perf_counter()
            notes = note_candidates(activations, item["pcm_duration_us"], settings, cancel)
            profiles[name] = {"notes": notes, "decode_seconds": perf_counter() - started}
            check_memory()
        filename = f"activations-{index:02d}.npz"
        path = args.output / filename
        np.savez(path, **activations)
        results.append(
            {
                "id": item["id"],
                "pcm_sha256": item["pcm_sha256"],
                "activations": filename,
                "activations_sha256": digest(path),
                "inference_seconds": inference_seconds,
                "profiles": profiles,
                "process_peak_working_set_bytes": check_memory(),
            }
        )
        print(
            item["id"],
            {name: len(profile["notes"]) for name, profile in profiles.items()},
            round(inference_seconds, 3),
            flush=True,
        )
    write(
        args.output / "inference.json",
        {
            "prepared_sha256": digest(prepared_file),
            "model_sha256": MODEL_SHA256,
            "upstream_commit": UPSTREAM_COMMIT,
            "packages": {name: version(name) for name in ("onnxruntime", "numpy", "scipy")},
            "cpu_providers": model.session.get_providers(),
            "setup_seconds": setup_seconds,
            "settings": {name: asdict(settings) for name, settings in PROFILES.items()},
            "memory_budget_bytes": MEMORY_BUDGET_BYTES,
            "recordings": results,
        },
    )


def verify(args):
    import numpy as np
    from scipy.io.wavfile import write as write_wav

    from benchmarks.basic_pitch_onnx import MODEL_PATH, PROFILES, RATE

    verify_upstream(args.upstream)
    sys.path.insert(0, str(args.upstream.resolve(strict=True)))
    from basic_pitch import inference, note_creation

    if Path(inference.__file__).resolve() != (args.upstream / "basic_pitch/inference.py").resolve():
        raise ValueError("Unexpected reference implementation")
    prepared_file = args.prepared / "prepared.json"
    prepared, results = read(prepared_file), read(args.inference / "inference.json")
    if results["prepared_sha256"] != digest(prepared_file):
        raise ValueError("Preparation differs from the inference run")
    by_id = {item["id"]: item for item in results["recordings"]}
    model = inference.Model(args.upstream / MODEL_PATH)
    if model.model_type != inference.Model.MODEL_TYPES.ONNX:
        raise ValueError("Reference must use the official ONNX graph")
    receipts = []
    with TemporaryDirectory(prefix="basic-pitch-reference-", dir=args.output.parent) as folder:
        for item in prepared["recordings"]:
            candidate = by_id[item["id"]]
            if candidate["pcm_sha256"] != item["pcm_sha256"]:
                raise ValueError("Inference PCM identity mismatch")
            pcm = load_pcm(args.prepared, item)
            wave = Path(folder) / "signal.wav"
            write_wav(wave, RATE, pcm)
            reference = inference.run_inference(wave, model)
            path = args.inference / candidate["activations"]
            if digest(path) != candidate["activations_sha256"]:
                raise ValueError("Saved activations changed")
            differences = {}
            with np.load(path, allow_pickle=False) as saved:
                for key, expected in reference.items():
                    actual = saved[key]
                    np.testing.assert_allclose(
                        actual, expected, rtol=1e-5, atol=1e-5, err_msg=f"{item['id']} {key}"
                    )
                    differences[key] = float(np.abs(actual - expected).max(initial=0))
            profiles = {}
            for name, settings in PROFILES.items():
                frame_notes = note_creation.output_to_notes_polyphonic(
                    reference["note"].copy(),
                    reference["onset"].copy(),
                    onset_thresh=settings.onset_threshold,
                    frame_thresh=settings.frame_threshold,
                    min_note_len=settings.min_frames,
                    infer_onsets=True,
                    min_freq=None,
                    max_freq=None,
                    melodia_trick=True,
                    energy_tol=settings.energy_tolerance,
                )
                times = note_creation.model_frames_to_time(len(reference["note"]))
                expected_notes = sorted(
                    (
                        round(float(times[first]) * 1e6),
                        min(item["pcm_duration_us"], round(float(times[end]) * 1e6)),
                        int(midi),
                        int(first),
                        int(end),
                        float(activation),
                    )
                    for first, end, midi, activation in frame_notes
                    if 0
                    <= round(float(times[first]) * 1e6)
                    < min(item["pcm_duration_us"], round(float(times[end]) * 1e6))
                )
                actual_notes = sorted(
                    (
                        note["onset_us"],
                        note["offset_us"],
                        note["midi"],
                        note["start_frame"],
                        note["end_frame"],
                        note["activation"],
                    )
                    for note in candidate["profiles"][name]["notes"]
                )
                if len(actual_notes) != len(expected_notes) or [n[:5] for n in actual_notes] != [
                    n[:5] for n in expected_notes
                ]:
                    raise AssertionError(f"Decoded reference events differ for {item['id']} / {name}")
                np.testing.assert_allclose(
                    [n[5] for n in actual_notes], [n[5] for n in expected_notes], rtol=1e-5, atol=1e-5
                )
                profiles[name] = {"matching_events": len(actual_notes)}
            receipts.append(
                {"id": item["id"], "max_absolute_activation_difference": differences, "profiles": profiles}
            )
            print(item["id"], "reference parity OK", flush=True)
    verify_upstream(args.upstream)
    write(
        args.output,
        {
            "prepared_sha256": digest(prepared_file),
            "inference_sha256": digest(args.inference / "inference.json"),
            "upstream_files": UPSTREAM_FILES,
            "wheel_sha256": WHEEL_SHA256,
            "absolute_tolerance": 1e-5,
            "relative_tolerance": 1e-5,
            "packages": {
                name: version(name) for name in ("onnxruntime", "librosa", "numpy", "scipy", "pretty-midi")
            },
            "recordings": receipts,
        },
    )


def stress(args):
    import numpy as np

    from benchmarks.basic_pitch_onnx import (
        MEMORY_BUDGET_BYTES,
        MODEL_SHA256,
        PROFILES,
        RATE,
        BasicPitchOnnx,
        check_memory,
        note_candidates,
    )

    started = perf_counter()
    model = BasicPitchOnnx(args.model)
    setup_seconds = perf_counter() - started
    time = np.arange(RATE // 2) / RATE
    pluck = np.sin(2 * np.pi * 164.81 * time) + 0.3 * np.sin(4 * np.pi * 164.81 * time)
    pulse = np.zeros(RATE, dtype=np.float32)
    pulse[: len(time)] = 0.3 * pluck * np.minimum(time / 0.005, 1) * np.minimum((0.5 - time) / 0.02, 1)
    samples = np.tile(pulse, 60)
    started = perf_counter()
    activations = model.infer(samples, Event())
    infer_seconds = perf_counter() - started
    started = perf_counter()
    events = note_candidates(activations, 60_000_000, PROFILES["short"], Event())
    decode_seconds = perf_counter() - started
    del activations
    cancel = Event()
    requested = []

    def stop_after_first_window(count):
        if count == 1:
            requested.append(perf_counter())
            cancel.set()

    try:
        model.infer(samples, cancel, stop_after_first_window)
    except InterruptedError:
        latency = perf_counter() - requested[0]
    else:
        raise AssertionError("Inference did not honour cancellation")
    write(
        args.output,
        {
            "model_sha256": MODEL_SHA256,
            "duration_seconds": 60,
            "pcm_sha256": hashlib.sha256(samples).hexdigest(),
            "setup_seconds": setup_seconds,
            "inference_seconds": infer_seconds,
            "decode_seconds": decode_seconds,
            "output_notes": len(events),
            "peak_working_set_bytes": check_memory(),
            "memory_budget_bytes": MEMORY_BUDGET_BYTES,
            "cancellation_seconds_after_first_window": latency,
            "cancelled_without_result": True,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
    )


def score(args):
    from benchmarks.basic_pitch_metrics import score_experiment

    score_experiment(args, UPSTREAM_FILES)


def main():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fields in (
        ("fetch", ()),
        ("prepare", ("dataset", "inputs", "media-root")),
        ("infer", ("prepared", "model")),
        ("verify", ("prepared", "inference", "upstream")),
        ("stress", ("model",)),
        ("score", ("dataset", "inputs", "media-root", "prepared", "inference", "parity", "resources")),
    ):
        command = commands.add_parser(name)
        for field in (*fields, "output"):
            command.add_argument("--" + field, type=Path, required=True)
        if name == "score":
            command.add_argument(
                "--candidates-output", type=Path, help="Local per-event evidence for the next experiment"
            )
        command.set_defaults(action=globals()[name])
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
