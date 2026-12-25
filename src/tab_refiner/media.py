"""Local FFmpeg pipeline. Frame navigation uses decoded PTS, never index/FPS."""

import hashlib
import json
import os
import shutil
import sys
import wave
from array import array
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import cv2

from .errors import Cancelled
from .gp import ROOT
from .media_input import MAX_MEDIA_FRAMES, check_dimensions, input_options, open_local_media
from .process_io import DEFAULT_OUTPUT_LIMIT, capture_process

WINDOWS_DECODER_COMMIT_LIMIT = 1536 * 1024**2


def binaries() -> tuple[str, str]:
    names = ("ffmpeg", "ffprobe")
    configured = tuple(os.environ.get("TAB_REFINER_" + name.upper()) for name in names)
    if any(configured):
        if not all(configured):
            raise ValueError("Укажите обе программы TAB_REFINER_FFMPEG и TAB_REFINER_FFPROBE")
        return configured
    if os.name == "nt":
        paths = tuple(ROOT / ".tools/media" / (name + ".exe") for name in names)
        if all(path.is_file() for path in paths):
            return tuple(str(path) for path in paths)
    available = tuple(shutil.which(name) for name in names)
    if all(available):
        return available
    raise ValueError("Нужны FFmpeg и FFprobe. В Windows выполните npm run setup")


def run_process(
    args,
    cancel,
    timeout=300,
    *,
    source=None,
    output_limit=DEFAULT_OUTPUT_LIMIT,
    output_file=None,
    file_limit=None,
):
    # Only the app opens the input path. FFmpeg receives a seekable stdin handle.
    with Path(source).open("rb") if source is not None else nullcontext() as file:
        result = capture_process(
            args,
            cancel=cancel,
            timeout=timeout,
            input_file=file,
            windows_commit_limit=WINDOWS_DECODER_COMMIT_LIMIT if file is not None else None,
            output_limit=output_limit,
            output_file=output_file,
            file_limit=file_limit,
        )
    if result.returncode:
        raise ValueError("Ошибка декодирования: " + result.stderr.decode(errors="replace")[-1400:])
    return result.stdout


def write_media(args, source, temporary, destination, cancel, limit):
    try:
        run_process([*args, str(temporary)], cancel, source=source, output_file=temporary, file_limit=limit)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_media(source: Path, directory: Path, cancel, progress) -> dict:
    options = input_options(source)
    source = source.resolve(strict=True)
    ffmpeg, ffprobe = binaries()
    progress("metadata", "Чтение параметров файла")
    metadata = json.loads(
        run_process(
            [
                ffprobe,
                "-v",
                "error",
                "-max_alloc",
                "268435456",
                *options,
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                "fd:",
            ],
            cancel,
            timeout=20,
            source=source,
            output_limit=2 * 1024**2,
        )
    )
    video = next((s for s in metadata["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in metadata["streams"] if s["codec_type"] == "audio"), None)
    if not video and not audio:
        raise ValueError("В файле нет видео или аудио")
    if video:
        check_dimensions(video.get("width") or 0, video.get("height") or 0)
    if audio and not 1 <= audio.get("channels", 0) <= 8:
        raise ValueError("Поддерживается звук от 1 до 8 каналов")
    duration = float(metadata.get("format", {}).get("duration", 0))
    if not 0 < duration <= 600:
        raise ValueError("Ручной прототип поддерживает фрагменты от 0 до 600 секунд; выберите короткий клип")
    if shutil.disk_usage(directory).free < max(source.stat().st_size * 3, 256 * 1024 * 1024):
        raise ValueError("Недостаточно свободного места для подготовки медиа")
    start_time = float(metadata.get("format", {}).get("start_time", 0))
    result = {
        "duration_us": round(duration * 1_000_000),
        "has_video": bool(video),
        "has_audio": bool(audio),
        "width": video.get("width") if video else None,
        "height": video.get("height") if video else None,
        "nominal_rate": video.get("r_frame_rate") if video else None,
        "channels": audio.get("channels", 0) if audio else 0,
        "source_start_us": round(start_time * 1_000_000),
        "offset_us": 0,
        "scale": 1.0,
        "frames_us": [],
        "peaks": [],
    }
    with source.open("rb") as original:
        result["source_sha256"] = hashlib.file_digest(original, "sha256").hexdigest()
    if audio:
        progress("waveform", "Подготовка звука и огибающей")
        temporary = directory / "audio.tmp.wav"
        write_media(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-max_alloc",
                "268435456",
                "-y",
                *options,
                "-i",
                "fd:",
                "-map",
                "0:a:0",
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
            ],
            source,
            temporary,
            directory / "audio.wav",
            cancel,
            round((duration + 3) * 44100 * 2 * result["channels"]),
        )
        with wave.open(str(directory / "audio.wav")) as sound:
            channels, rate, count = sound.getnchannels(), sound.getframerate(), sound.getnframes()
            step = max(1, count // 2000)
            peaks = []
            while True:
                samples = array("h", sound.readframes(step))
                if not samples:
                    break
                if sys.byteorder != "little":
                    samples.byteswap()
                peaks.append(
                    [
                        round(max((abs(x) for x in samples[c::channels]), default=0) / 32768, 5)
                        for c in range(channels)
                    ]
                )
                if cancel.is_set():
                    raise Cancelled()
            result.update(
                peaks=peaks,
                peak_step_us=round(step / rate * 1_000_000),
                audio_start_us=round((float(audio.get("start_time", start_time)) - start_time) * 1_000_000),
            )
    if video:
        progress("frames", "Чтение времён исходных кадров")
        frames = json.loads(
            run_process(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-max_alloc",
                    "268435456",
                    *options,
                    "-select_streams",
                    "v:0",
                    "-show_frames",
                    "-show_entries",
                    "frame=best_effort_timestamp_time",
                    "-of",
                    "json",
                    "fd:",
                ],
                cancel,
                source=source,
                output_limit=16 * 1024**2,
            )
        )
        if len(frames["frames"]) > MAX_MEDIA_FRAMES:
            raise ValueError("Слишком много исходных кадров")
        result["frames_us"] = sorted(
            {
                round((float(f["best_effort_timestamp_time"]) - start_time) * 1_000_000)
                for f in frames["frames"]
                if "best_effort_timestamp_time" in f
            }
        )
        progress("proxy", "Подготовка видео для просмотра")
        temporary = directory / "preview.tmp.mp4"
        write_media(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-max_alloc",
                "268435456",
                "-y",
                "-copyts",
                "-start_at_zero",
                *options,
                "-i",
                "fd:",
                "-map",
                "0:v:0",
                "-threads",
                "2",
                "-an",
                "-vf",
                "scale=1280:720:force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-fps_mode",
                "vfr",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-maxrate",
                "6M",
                "-bufsize",
                "12M",
            ],
            source,
            temporary,
            directory / "preview.mp4",
            cancel,
            min(512 * 1024**2, round(duration * 750_000) + 16 * 1024**2),
        )
    progress("done", "Медиа готовы")
    return result


@lru_cache(maxsize=4)
def source_frame(source: str, target_us: int, source_start_us: int) -> tuple[bytes, int]:
    """Decode requested source ROI frame on demand; no frame-index/FPS arithmetic."""
    with open_local_media(source) as container:
        stream = container.streams.video[0]
        target = (target_us + source_start_us) / 1_000_000
        container.seek(max(0, round(target / float(stream.time_base))), stream=stream, backward=True)
        for count, frame in enumerate(container.decode(stream), 1):
            if count > MAX_MEDIA_FRAMES:
                raise ValueError("Слишком много исходных кадров")
            check_dimensions(frame.width, frame.height)
            if frame.pts is None:
                continue
            time_us = round(float(frame.pts * frame.time_base) * 1_000_000) - source_start_us
            if time_us + 1 >= target_us:
                ok, png = cv2.imencode(".png", frame.to_ndarray(format="bgr24"))
                if not ok:
                    raise ValueError("Не удалось подготовить PNG исходного кадра")
                return png.tobytes(), time_us
    raise ValueError("Не удалось декодировать исходный кадр")
