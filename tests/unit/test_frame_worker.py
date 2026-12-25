from io import BytesIO
from queue import Queue
from threading import Event

import numpy as np
import pytest

from tab_refiner.frame_worker import FRAME, _discard_stderr, _read_frames, _read_packet
from tab_refiner.media_input import MAX_FRAME_PIXELS


def test_frame_packet_keeps_pts_shape_and_pixel_order():
    raw = bytes(range(12))
    pts, image = _read_packet(BytesIO(FRAME.pack(313, 2, 2) + raw), "bgr24", 2)

    assert pts == 313
    assert image.dtype == np.uint8
    assert image.shape == (2, 2, 3)
    assert image.tobytes() == raw


@pytest.mark.parametrize(
    ("data", "width_limit", "message"),
    [
        (b"x", None, "заголовок"),
        (FRAME.pack(313, MAX_FRAME_PIXELS + 1, 1), None, "Размер кадра"),
        (FRAME.pack(313, 3, 2), 2, "заданную ширину"),
        (FRAME.pack(313, 2, 2) + b"x", None, "данные кадра"),
    ],
)
def test_frame_packet_rejects_invalid_shape_or_truncated_data(data, width_limit, message):
    with pytest.raises(ValueError, match=message):
        _read_packet(BytesIO(data), "gray", width_limit)


def test_stream_accepts_each_requested_timestamp_once():
    packet = FRAME.pack(313, 1, 1) + b"x"
    inbox = Queue()

    _read_frames(BytesIO(packet + packet), inbox, Event(), {313}, 313, 1, "gray")

    assert inbox.get_nowait()[0] == 313
    error = inbox.get_nowait()
    assert isinstance(error, ValueError) and "временная метка" in str(error)


def test_decoder_stderr_raises_flag_when_budget_is_exceeded(monkeypatch):
    monkeypatch.setattr("tab_refiner.frame_worker.ERROR_OUTPUT_LIMIT", 4)
    exceeded = Event()

    _discard_stderr(BytesIO(b"1234"), exceeded)
    assert not exceeded.is_set()

    _discard_stderr(BytesIO(b"12345"), exceeded)
    assert exceeded.is_set()
