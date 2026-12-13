"""Experimental visual fingertip candidates on calibrated strings and frets."""

import cv2
import numpy as np
from scipy.signal import find_peaks

from .vision import fret_x, project_points

MIN_STRING_PIXELS = 5
MIN_FRET_PIXELS = 12
CONTACT_REASON = "По перекрытию линии струны прижатие определить нельзя"
POSSIBLE_REASON = "Кончик пальца перекрывает различимую линию струны в пределах лада"


def contact_observation(occluded=(), pairs=(), reason=CONTACT_REASON):
    return {
        "status": "possible" if pairs else "unknown",
        "reason": POSSIBLE_REASON if pairs else reason,
        "occluded_strings": list(occluded),
        "candidates": [{"string": s, "physical_fret": f} for s, f in sorted(pairs)],
    }


def contact_pairs(contact):
    return {(item["string"], item["physical_fret"]) for item in contact.get("candidates", [])}


def source_resolution(image_shape, frame, fret, position, adjacent_position):
    """Resolve separations in decoded camera pixels, before rectification."""
    x0, x1 = fret_x([fret - 1, fret])
    x = (x0 + x1) / 2
    taper = frame.get("plane_taper", 0)
    coords = [(x, position), (x, adjacent_position), (x0, position), (x1, position)]
    plane = [(col, row * (1 + taper * col)) for col, row in coords]
    a, b, start, end = project_points(frame["matrix"], plane) * [image_shape[1], image_shape[0]]
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < MIN_FRET_PIXELS:
        return False
    dx, dy = b - a
    separation = abs(direction[0] * dy - direction[1] * dx) / length
    return separation >= MIN_STRING_PIXELS


def visible_line(gray, mask, row, start, end):
    """Evidence of a thin, continuous line, with same-polarity contrast on both sides."""
    if start < 0 or end > gray.shape[1] or end - start < 5 or mask[row - 3 : row + 4, start:end].any():
        return 0
    window = gray[row - 3 : row + 4, start:end]
    if np.any(window < 5):
        return 0  # Excluded or unobserved pixels.
    profile = np.median(window, axis=1)
    center = profile[2:5]
    upper, lower = profile[:2].mean(), profile[5:].mean()
    bright = center.max() - max(upper, lower)
    dark = min(upper, lower) - center.min()
    if max(bright, dark) < 6:
        return 0
    return 1 if bright > dark else -1


def fingertip_locations(rectified, mask, top, bottom, positions, min_fret, max_fret):
    """Return putative contacts from bounded tips, with visible string on both sides."""
    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    columns = mask.shape[1]
    string_rows = np.rint(top + np.asarray(positions) * (bottom - top - 1)).astype(int)
    fret_edges = (
        (fret_x(np.arange(min_fret, max_fret + 1)) - fret_x(min_fret))
        / (fret_x(max_fret) - fret_x(min_fret))
        * (columns - 1)
    )
    # Compute both directions. A tip must be a local protrusion and the same
    # connected component must enter from outside the corresponding board edge.
    _, labels = cv2.connectedComponents(mask.astype(np.uint8))
    found = set()
    for side in (1, -1):
        entry, interior = (top - 9, top + 2) if side == 1 else (bottom + 8, bottom - 3)
        crossing = np.intersect1d(np.unique(labels[entry]), np.unique(labels[interior]))
        for label in crossing[crossing > 0]:
            component = labels == label
            band = component[top - 6 : bottom + 6]
            if side < 0:
                band = band[::-1]
            depth = np.max(np.where(band, np.arange(len(band))[:, None] + 1, 0), axis=0)
            peaks, _ = find_peaks(depth, prominence=7, distance=12, plateau_size=(1, 12))
            for col in peaks:
                tip = (top - 7 + depth[col]) if side == 1 else (bottom + 6 - depth[col])
                nearest = int(np.argmin(np.abs(string_rows - tip)))
                row = string_rows[nearest]
                gap = min(abs(row - other) for i, other in enumerate(string_rows) if i != nearest)
                tolerance = min(4, max(1, round(gap * 0.18)))
                if not -tolerance <= side * (tip - row) <= gap * 0.32 + tolerance:
                    continue
                fret_index = int(np.searchsorted(fret_edges, col, side="right"))
                if not 0 < fret_index < len(fret_edges):
                    continue
                cell_left, cell_right = fret_edges[fret_index - 1 : fret_index + 1]
                cell_width = cell_right - cell_left
                if min(col - cell_left, cell_right - col) < 0.12 * cell_width:
                    continue
                for line_row in range(row - tolerance, row + tolerance + 1):
                    if not 0 <= side * (tip - line_row) <= max(2, gap * 0.32):
                        continue
                    if not component[line_row, col]:
                        continue
                    left, right = int(col), int(col)
                    while left > 0 and mask[line_row, left - 1]:
                        left -= 1
                    while right < columns - 1 and mask[line_row, right + 1]:
                        right += 1
                    width = right - left + 1
                    if not 5 <= width <= min(48, cell_width * 0.8):
                        continue
                    before = visible_line(gray, mask, line_row, left - 10, left - 2)
                    after = visible_line(gray, mask, line_row, right + 3, right + 11)
                    if before and before == after:
                        found.add((nearest + 1, min_fret + fret_index))
                        break
    return found
