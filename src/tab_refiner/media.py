"""Local FFmpeg pipeline. Frame navigation uses decoded PTS, never index/FPS."""

import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import wave
from array import array
from functools import lru_cache
from pathlib import Path

import av

from .gp import NODE, ROOT


def binaries() -> tuple[str, str]:
    ffmpeg, ffprobe = os.environ.get("TAB_REFINER_FFMPEG"), os.environ.get("TAB_REFINER_FFPROBE")
    if not (ffmpeg and ffprobe):
        command = "console.log(JSON.stringify([require('@ffmpeg-installer/ffmpeg').path,require('@ffprobe-installer/ffprobe').path]))"
        result = subprocess.run(
            [NODE, "-e", command],
            cwd=ROOT,
            capture_output=True,
            timeout=15,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        ffmpeg, ffprobe = json.loads(result.stdout)
    # npm ci --ignore-scripts skips the ffprobe package's postinstall chmod.
    # Restore owner execute only for the installed binaries inside this repo.
    if os.name != "nt":
        for binary in (ffmpeg, ffprobe):
            path = Path(binary).resolve()
            if path.is_relative_to(ROOT / "node_modules") and not os.access(path, os.X_OK):
                path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return ffmpeg, ffprobe


class Cancelled(Exception):
    pass


def run_process(args: list[str], cancel, timeout: int = 300) -> bytes:
    started = time.monotonic()
    process = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        while True:
            if cancel.is_set():
                raise Cancelled("Подготовка отменена")
            if time.monotonic() - started > timeout:
                raise ValueError("Превышено время подготовки медиа")
            try:
                output, error = process.communicate(timeout=0.15)
                break
            except subprocess.TimeoutExpired:
                continue
        if process.returncode:
            raise ValueError("Ошибка декодирования: " + error.decode(errors="replace")[-1400:])
        return output
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.communicate(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()


def prepare_media(source: Path, directory: Path, cancel, progress) -> dict:
    ffmpeg, ffprobe = binaries()
    progress("metadata", "Чтение параметров файла")
    metadata = json.loads(
        run_process(
            [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(source)], cancel, 20
        )
    )
    video = next((s for s in metadata["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in metadata["streams"] if s["codec_type"] == "audio"), None)
    if not video and not audio:
        raise ValueError("В файле нет видео или аудио")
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
        run_process(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(source),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                str(temporary),
            ],
            cancel,
        )
        temporary.replace(directory / "audio.wav")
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
                    "-select_streams",
                    "v:0",
                    "-show_frames",
                    "-show_entries",
                    "frame=best_effort_timestamp_time",
                    "-of",
                    "json",
                    str(source),
                ],
                cancel,
            )
        )
        result["frames_us"] = sorted(
            {
                round((float(f["best_effort_timestamp_time"]) - start_time) * 1_000_000)
                for f in frames["frames"]
                if "best_effort_timestamp_time" in f
            }
        )
        progress("proxy", "Подготовка видео для просмотра")
        temporary = directory / "preview.tmp.mp4"
        run_process(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-copyts",
                "-start_at_zero",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-threads",
                "2",
                "-an",
                "-vf",
                "scale=1280:720:force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-vsync",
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
                str(temporary),
            ],
            cancel,
        )
        temporary.replace(directory / "preview.mp4")
    progress("done", "Медиа готовы")
    return result


@lru_cache(maxsize=12)
def source_frame(source: str, target_us: int, source_start_us: int) -> tuple[bytes, int]:
    """Decode requested source ROI frame on demand; no frame-index/FPS arithmetic."""
    with av.open(source) as container:
        stream = container.streams.video[0]
        target = (target_us + source_start_us) / 1_000_000
        container.seek(max(0, round(target / float(stream.time_base))), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            time_us = round(float(frame.pts * frame.time_base) * 1_000_000) - source_start_us
            if time_us + 1 >= target_us:
                output = io.BytesIO()
                frame.to_image().save(output, format="PNG")
                return output.getvalue(), time_us
    raise ValueError("Не удалось декодировать исходный кадр")
