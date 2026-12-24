"""Stream exact indexed camera frames with a bounded number of live images."""

from .errors import Cancelled
from .media_input import MAX_MEDIA_FRAMES, check_dimensions, open_local_media


def iter_indexed_frames(
    source, source_start_us, start_us, end_us, selected_pts, cancel, *, max_width=None, pixel_format="rgb24"
):
    """Use source PTS, optionally resizing images for the classical tracker."""
    selected = set(selected_pts)
    with open_local_media(source) as container:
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
            if cancel.is_set():
                raise Cancelled("Анализ отменён")
            if frame.pts is None:
                continue
            pts = round(float(frame.pts * frame.time_base) * 1e6) - source_start_us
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
            height = (
                max(2, round(frame.height * width / frame.width)) if max_width is not None else frame.height
            )
            image = frame.reformat(width=width, height=height, format=pixel_format).to_ndarray()
            yield indexed_pts, image
