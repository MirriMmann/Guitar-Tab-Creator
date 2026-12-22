"""Research-only bridge: actual local WAV analysis to a server-owned preview."""

import base64

from .audio import ALGORITHM
from .audio_draft import TUNINGS, draft_grid_clock, read_draft_items, render_gp
from .research_partial_grid import partial_grid
from .research_partial_ledger import encode_ledger


def prepare_partial_audio(previews, wav, bpm, tuning):
    """No project writes: preserve the exact A5 report and round-trip-verified GP."""
    items = read_draft_items(wav, bpm, tuning)
    bpm, origin = draft_grid_clock(items, bpm)
    report = partial_grid(items, TUNINGS[tuning], 24, 0, bpm, origin)
    if not report["grid"]["exportable"]:
        raise ValueError("Черновик не создан: нет пригодных нот для предварительной табулатуры")
    rendered = render_gp(report["grid"])
    gp = base64.b64decode(rendered["data"], validate=True)
    ledger = encode_ledger(report, wav, gp, recognizer=ALGORITHM)
    return previews.prepare(wav, gp, ledger, "Черновик из записи")
