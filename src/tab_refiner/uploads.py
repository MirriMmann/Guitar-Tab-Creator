"""Bounded multipart parsing for the file import routes."""

import shutil
import tempfile
from contextlib import asynccontextmanager

from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

MAX_GP_BYTES = 32 * 1024**2
MAX_MEDIA_BYTES = 2 * 1024**3
MULTIPART_OVERHEAD = 64 * 1024
DISK_RESERVE = 64 * 1024**2


@asynccontextmanager
async def upload_files(request: Request, **limits):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, "Отправьте файлы как multipart/form-data")
    ceiling = sum(limits.values()) + MULTIPART_OVERHEAD
    length = request.headers.get("content-length")
    if length is not None:
        try:
            size = int(length)
        except ValueError as error:
            raise HTTPException(400, "Неверный размер загрузки") from error
        if size < 0:
            raise HTTPException(400, "Неверный размер загрузки")
        if size > ceiling:
            raise HTTPException(413, "Загрузка превышает допустимый размер")

    async def check_space(incoming):
        usage = await run_in_threadpool(shutil.disk_usage, tempfile.gettempdir())
        if usage.free < incoming + DISK_RESERVE:
            raise HTTPException(507, "Недостаточно места для загрузки файла")

    if length is not None and size > MultiPartParser.spool_max_size:
        await check_space(size)

    async def bounded_stream():
        size = 0
        next_check = MultiPartParser.spool_max_size
        async for chunk in request.stream():
            size += len(chunk)
            if size > ceiling:
                raise HTTPException(413, "Загрузка превышает допустимый размер")
            if size > next_check:
                await check_space(len(chunk))
                next_check = size + 8 * 1024**2
            yield chunk

    parser = MultiPartParser(request.headers, bounded_stream(), max_files=len(limits), max_fields=0)
    try:
        form = await parser.parse()
    except ClientDisconnect as error:
        raise HTTPException(400, "Загрузка прервана") from error
    except MultiPartException as error:
        raise HTTPException(400, "Некорректный набор файлов в загрузке") from error
    try:
        if len(form.multi_items()) != len(limits) or form.keys() != limits.keys():
            raise HTTPException(422, "Отправьте требуемые файлы")
        for name, limit in limits.items():
            file = form[name]
            if not isinstance(file, UploadFile) or not file.size:
                raise HTTPException(422, "Загружен пустой файл")
            if file.size > limit:
                raise HTTPException(413, "Файл превышает допустимый размер")
        yield tuple(form[name] for name in limits)
    finally:
        await form.close()
