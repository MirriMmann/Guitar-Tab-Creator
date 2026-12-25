"""Bounded I/O for local decoder and adapter subprocesses."""

import os
import subprocess
import threading
import time
from typing import BinaryIO

from .errors import Cancelled

DEFAULT_OUTPUT_LIMIT = 32 * 1024**2
ERROR_OUTPUT_LIMIT = 512 * 1024


def capture_process(
    args,
    *,
    cancel=None,
    timeout=300,
    cwd=None,
    input_data=None,
    input_file=None,
    output_limit=DEFAULT_OUTPUT_LIMIT,
    output_file: BinaryIO | None = None,
    file_limit: int | None = None,
    windows_commit_limit: int | None = None,
):
    """Keep pipe buffers bounded while allowing cancellation and partial-file checks."""
    if output_file is not None and file_limit is None:
        raise ValueError("Для файла результата нужен лимит размера")
    if input_data is not None and input_file is not None:
        raise ValueError("У процесса может быть только один вход")
    if windows_commit_limit is not None and (windows_commit_limit <= 0 or input_file is None):
        raise ValueError("Для ограничения памяти нужен открытый входной файл и положительный лимит")
    if cancel is not None and cancel.is_set():
        raise Cancelled("Подготовка отменена")
    stdin = subprocess.PIPE if input_data is not None else input_file or subprocess.DEVNULL
    exceeded = threading.Event()
    output, errors = bytearray(), bytearray()

    def drain(pipe, buffer, limit):
        while chunk := pipe.read1(65536):
            if len(buffer) + len(chunk) > limit:
                exceeded.set()
                return
            buffer.extend(chunk)

    def send(pipe):
        try:
            with pipe:
                pipe.write(input_data)
        except (BrokenPipeError, OSError):
            pass

    def check_file():
        if output_file is not None and os.fstat(output_file.fileno()).st_size > file_limit:
            raise ValueError("Размер обработанного файла превышает допустимый лимит")

    started = time.monotonic()
    if os.name == "nt" and windows_commit_limit is not None:
        from .windows_process import start_in_job

        child = start_in_job(
            args, input_file=input_file, output_file=output_file, cwd=cwd, commit_limit=windows_commit_limit
        )
    else:
        child = subprocess.Popen(
            args,
            stdin=stdin,
            stdout=output_file if output_file is not None else subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    with child as process:
        readers = [
            threading.Thread(target=drain, args=(pipe, buffer, cap), daemon=True)
            for pipe, buffer, cap in (
                (process.stdout, output, output_limit),
                (process.stderr, errors, ERROR_OUTPUT_LIMIT),
            )
            if pipe is not None
        ]
        writer = (
            threading.Thread(target=send, args=(process.stdin,), daemon=True)
            if input_data is not None
            else None
        )
        for reader in readers:
            reader.start()
        if writer:
            writer.start()
        try:
            while process.poll() is None or any(reader.is_alive() for reader in readers):
                if cancel is not None and cancel.is_set():
                    raise Cancelled("Подготовка отменена")
                if time.monotonic() - started > timeout:
                    raise ValueError("Превышено время подготовки медиа")
                if exceeded.wait(0.05):
                    raise ValueError("Вывод процесса превышает допустимый лимит")
                check_file()
            if cancel is not None and cancel.is_set():
                raise Cancelled("Подготовка отменена")
            if exceeded.is_set():
                raise ValueError("Вывод процесса превышает допустимый лимит")
            check_file()
            return subprocess.CompletedProcess(args, process.returncode, bytes(output), bytes(errors))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if writer:
                writer.join(timeout=0.5)
