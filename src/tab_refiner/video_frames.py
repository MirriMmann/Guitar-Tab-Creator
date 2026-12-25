"""Stream exact indexed camera frames with a bounded number of live images."""

import os

from .errors import Cancelled
from .media_input import MAX_MEDIA_FRAMES, check_dimensions, open_local_media

USE_ISOLATED_DECODER = os.name == "nt"


def iter_indexed_frames(
    source, source_start_us, start_us, end_us, selected_pts, cancel, *, max_width=None, pixel_format="rgb24"
):
    """Use source PTS, optionally resizing images for the classical tracker."""
    if cancel.is_set():
        raise Cancelled("Анализ отменён")
    selected = set(selected_pts)
    if not selected:
        return
    if USE_ISOLATED_DECODER:
        from .frame_worker import isolated_frames

        yield from isolated_frames(
            source, source_start_us, start_us, end_us, selected, cancel, max_width, pixel_format
        )
    else:
        with open_local_media(source) as container:
            yield from indexed_frames(
                container, source_start_us, start_us, end_us, selected, cancel, max_width, pixel_format
            )


def decoded_frames(container, start_us, source_start_us):
    stream = container.streams.video[0]
    container.seek(
        max(0, round((start_us + source_start_us) / 1e6 / float(stream.time_base))),
        stream=stream,
        backward=True,
    )
    for count, frame in enumerate(container.decode(stream), 1):
        if count > MAX_MEDIA_FRAMES:
            raise ValueError("Слишком много исходных кадров")
        check_dimensions(frame.width, frame.height)
        if frame.pts is not None:
            yield round(float(frame.pts * frame.time_base) * 1e6) - source_start_us, frame


def indexed_frames(container, source_start_us, start_us, end_us, selected, cancel, max_width, pixel_format):
    for pts, frame in decoded_frames(container, start_us, source_start_us):
        if cancel is not None and cancel.is_set():
            raise Cancelled("Анализ отменён")
        # The decimal ffprobe clock can differ from the rational PTS by 1 us.
        if pts < start_us - 1:
            continue
        if pts > end_us + 1:
            break
        indexed_pts = next((p for p in (pts, pts - 1, pts + 1) if p in selected), None)
        if indexed_pts is None:
            continue
        selected.remove(indexed_pts)
        width = min(max_width, frame.width) if max_width is not None else frame.width
        height = max(2, round(frame.height * width / frame.width)) if max_width is not None else frame.height
        yield indexed_pts, frame.reformat(width=width, height=height, format=pixel_format).to_ndarray()
        if not selected:
            break


def exact_frame(container, source_start_us, target_us):
    for pts, frame in decoded_frames(container, target_us, source_start_us):
        if pts + 1 >= target_us:
            yield pts, frame.to_ndarray(format="bgr24")
            return


def read_exact_frame(source, source_start_us, target_us):
    if USE_ISOLATED_DECODER:
        from .frame_worker import isolated_frames

        records = list(
            isolated_frames(source, source_start_us, target_us, target_us, None, None, None, "bgr24")
        )
    else:
        with open_local_media(source) as container:
            records = list(exact_frame(container, source_start_us, target_us))
    if not records:
        raise ValueError("Не удалось декодировать исходный кадр")
    return records[0]
