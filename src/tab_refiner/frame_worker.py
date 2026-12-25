"""Windows video decoder transport with a fixed, bounded raw-pixel protocol."""

import os
import queue
import struct
import sys
import sysconfig
import threading
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory

import numpy as np

from .errors import Cancelled
from .media_input import MAX_MEDIA_FRAMES, check_dimensions, media_type, open_media_file
from .process_io import ERROR_OUTPUT_LIMIT
from .video_frames import exact_frame, indexed_frames

FRAME = struct.Struct("!qII")
PTS = struct.Struct("!q")
CHANNELS = {"gray": 1, "rgb24": 3, "bgr24": 3}
DECODER_COMMIT_LIMIT = 1536 * 1024**2
FRAME_IDLE_TIMEOUT = 90

# Use the base interpreter directly to avoid the venv launcher starting a second
# process. The trusted source and installed dependencies are added explicitly.
BOOTSTRAP = (
    "import runpy,sys;"
    "sys.path[:0]=sys.argv[1:3];"
    "del sys.argv[1:3];"
    "runpy.run_module('tab_refiner.frame_worker',run_name='__main__')"
)


def _read_packet(pipe, pixel_format, width_limit):
    header = pipe.read(FRAME.size)
    if not header:
        return None
    if len(header) != FRAME.size:
        raise ValueError("Неполный заголовок кадра")
    timestamp, width, height = FRAME.unpack(header)
    check_dimensions(width, height)
    if width_limit is not None and width > width_limit:
        raise ValueError("Кадр превышает заданную ширину")
    channels = CHANNELS[pixel_format]
    pixels = bytearray(width * height * channels)
    if pipe.readinto(pixels) != len(pixels):
        raise ValueError("Неполные данные кадра")
    shape = (height, width) if channels == 1 else (height, width, channels)
    return timestamp, np.frombuffer(pixels, dtype=np.uint8).reshape(shape)


def _read_frames(pipe, inbox, done, selected, start_us, max_width, pixel_format):
    def deliver(value):
        while not done.is_set():
            try:
                inbox.put(value, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    try:
        remaining = None if selected is None else selected.copy()
        count = 0
        while not done.is_set():
            packet = _read_packet(pipe, pixel_format, max_width)
            if packet is None:
                deliver(None)
                return
            pts, _ = packet
            if remaining is None:
                if count or pts < start_us - 1:
                    raise ValueError("Неверная временная метка исходного кадра")
            else:
                if pts not in remaining:
                    raise ValueError("Неверная временная метка выбранного кадра")
                remaining.remove(pts)
            count += 1
            if not deliver(packet):
                return
    except (OSError, ValueError) as error:
        deliver(error)


def _discard_stderr(pipe, exceeded):
    size = 0
    with suppress(OSError):
        while chunk := pipe.read1(65536):
            size += len(chunk)
            if size > ERROR_OUTPUT_LIMIT:
                exceeded.set()
                return


def _consume(process, selected, start_us, cancel, max_width, pixel_format):
    inbox, done = queue.Queue(maxsize=1), threading.Event()
    reader = threading.Thread(
        target=_read_frames,
        args=(process.stdout, inbox, done, selected, start_us, max_width, pixel_format),
        daemon=True,
    )
    exceeded = threading.Event()
    error_reader = threading.Thread(target=_discard_stderr, args=(process.stderr, exceeded), daemon=True)
    reader.start()
    error_reader.start()
    try:
        while True:
            last = time.monotonic()
            while True:
                if cancel is not None and cancel.is_set():
                    raise Cancelled("Анализ отменён")
                if exceeded.is_set():
                    raise ValueError("Вывод декодера превышает допустимый лимит")
                try:
                    packet = inbox.get(timeout=0.05)
                    break
                except queue.Empty:
                    if time.monotonic() - last >= FRAME_IDLE_TIMEOUT:
                        raise ValueError("Превышено время декодирования исходного кадра") from None
            if packet is None:
                try:
                    status = process.wait(timeout=5)
                except TimeoutExpired:
                    raise ValueError("Процесс декодирования не завершился вовремя") from None
                error_reader.join()
                if exceeded.is_set():
                    raise ValueError("Вывод декодера превышает допустимый лимит")
                if status:
                    raise ValueError("Не удалось декодировать исходное видео")
                return
            if isinstance(packet, Exception):
                raise packet
            yield packet
    finally:
        done.set()
        if process.poll() is None:
            process.terminate()
        reader.join()
        error_reader.join()


def isolated_frames(source, source_start_us, start_us, end_us, selected, cancel, max_width, pixel_format):
    from .windows_process import start_in_job

    if pixel_format not in CHANNELS or (max_width is not None and max_width < 1):
        raise ValueError("Недопустимый формат выходного кадра")
    if selected is not None and len(selected) > MAX_MEDIA_FRAMES:
        raise ValueError("Слишком много выбранных кадров")
    if cancel is not None and cancel.is_set():
        raise Cancelled("Анализ отменён")
    container_format, _ = media_type(source)
    source_dir = Path(__file__).resolve().parent
    mode = "exact" if selected is None else "index"
    command = [
        sys._base_executable,
        "-I",
        "-S",
        "-B",
        "-c",
        BOOTSTRAP,
        str(source_dir.parent),
        sysconfig.get_path("platlib"),
        container_format,
        mode,
        str(source_start_us),
        str(start_us),
        str(end_us),
        str(max_width or 0),
        pixel_format,
    ]
    with Path(source).open("rb") as file, ExitStack() as cleanup:
        extra_files = ()
        if selected is not None:
            folder = Path(cleanup.enter_context(TemporaryDirectory(prefix="gtr-video-")))
            times = folder / "pts"
            times.write_bytes(struct.pack(f"!{len(selected)}q", *selected))
            extra_files = (cleanup.enter_context(times.open("rb")),)
        with start_in_job(
            command,
            input_file=file,
            cwd=source_dir,
            commit_limit=DECODER_COMMIT_LIMIT,
            extra_files=extra_files,
        ) as process:
            yield from _consume(process, selected, start_us, cancel, max_width, pixel_format)


def _requested_pts(handle):
    import msvcrt

    descriptor = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | os.O_BINARY)
    with os.fdopen(descriptor, "rb") as file:
        data = file.read(MAX_MEDIA_FRAMES * PTS.size + 1)
    if len(data) > MAX_MEDIA_FRAMES * PTS.size or len(data) % PTS.size:
        raise ValueError("Некорректный список временных меток")
    return {item[0] for item in PTS.iter_unpack(data)}


def main(args):
    container_format, mode, raw_source_start, raw_start, raw_end, raw_width, pixel_format, *handles = args
    source_start_us, start_us, end_us, width = map(int, (raw_source_start, raw_start, raw_end, raw_width))
    if pixel_format not in CHANNELS or mode not in ("exact", "index"):
        raise ValueError("Недопустимый формат выходного кадра")
    with open_media_file(sys.stdin.buffer, container_format) as container:
        if mode == "exact" and not handles and pixel_format == "bgr24":
            records = exact_frame(container, source_start_us, start_us)
        elif mode == "index" and len(handles) == 1:
            records = indexed_frames(
                container,
                source_start_us,
                start_us,
                end_us,
                _requested_pts(handles[0]),
                None,
                width or None,
                pixel_format,
            )
        else:
            raise ValueError("Некорректные параметры декодирования")
        output = sys.stdout.buffer
        for pts, image in records:
            height, width = image.shape[:2]
            output.write(FRAME.pack(pts, width, height))
            output.write(image.tobytes())
            output.flush()


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception:  # noqa: BLE001 -- report failure without paths or native diagnostics
        raise SystemExit(1) from None
