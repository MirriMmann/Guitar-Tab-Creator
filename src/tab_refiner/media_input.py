"""Inputs accepted by the local media decoders and browser player."""

from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath

import av

MEDIA_TYPES = {
    ".mp4": ("mov", "video/mp4"),
    ".mov": ("mov", "video/quicktime"),
    ".m4a": ("mov", "audio/mp4"),
    ".mkv": ("matroska", "video/x-matroska"),
    ".webm": ("matroska", "video/webm"),
    ".wav": ("wav", "audio/wav"),
    ".flac": ("flac", "audio/flac"),
    ".mp3": ("mp3", "audio/mpeg"),
}
MAX_FRAME_PIXELS = 4096 * 2160
MAX_MEDIA_FRAMES = 600 * 240


def media_type(source):
    metadata = MEDIA_TYPES.get(Path(source).suffix.lower())
    if metadata is None:
        raise ValueError("Поддерживаются MP4/MOV/MKV/WebM, WAV/FLAC/MP3/M4A")
    return metadata


def validate_source_name(filename):
    if (
        PurePosixPath(filename).name != filename
        or PureWindowsPath(filename).name != filename
        or ":" in filename
        or any(ord(char) < 32 for char in filename)
    ):
        raise ValueError("Недопустимое имя исходного медиафайла")
    media_type(filename)


def input_options(source):
    container, _ = media_type(source)
    options = [
        "-protocol_whitelist",
        "fd",
        "-f",
        container,
        "-max_streams",
        "32",
        "-max_pixels",
        str(MAX_FRAME_PIXELS),
        "-threads",
        "2",
    ]
    if container == "mov":
        options += ["-enable_drefs", "0", "-use_absolute_path", "0"]
    return options


def reject_nested_io(_url, _flags, _options):
    raise PermissionError("Вложенные источники медиа запрещены")


@contextmanager
def open_local_media(source):
    path = Path(source)
    container, _ = media_type(path)
    with path.open("rb") as input_file, open_media_file(input_file, container) as decoded:
        yield decoded


@contextmanager
def open_media_file(input_file, container):
    if container not in {fmt for fmt, _ in MEDIA_TYPES.values()}:
        raise ValueError("Недопустимый формат ввода")
    options = {"protocol_whitelist": "fd", "max_streams": "32"}
    if container == "mov":
        options.update(enable_drefs="0", use_absolute_path="0")
    with av.open(input_file, format=container, options=options, io_open=reject_nested_io) as decoded:
        for stream in decoded.streams.video:
            codec = stream.codec_context
            codec.options = {**codec.options, "max_pixels": str(MAX_FRAME_PIXELS), "threads": "2"}
        yield decoded


def check_dimensions(width, height):
    if width <= 0 or height <= 0 or width * height > MAX_FRAME_PIXELS:
        raise ValueError("Размер кадра превышает 8 847 360 пикселей или не определён")
