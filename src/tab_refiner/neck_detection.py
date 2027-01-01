"""Conservative single-camera fret detection. All measurements are in source orientation."""

from itertools import combinations

import cv2
import numpy as np
from scipy.signal import find_peaks

from .vision import Calibration, fit_geometry, fret_x


def string_band(image, strings, *, axis="primary"):
    """Find a fan of string lines between approximately parallel long edges."""
    lines = cv2.createLineSegmentDetector().detect(image)[0]
    if lines is None:
        return
    lines = lines.reshape(-1, 4)
    deltas = lines[:, 2:] - lines[:, :2]
    lengths = np.linalg.norm(deltas, axis=1)
    indices = np.argsort(-lengths)[:100]
    indices = indices[lengths[indices] > 55]
    if len(indices) < 3:
        return
    angles = np.arctan2(deltas[indices, 1], deltas[indices, 0])
    oblique = axis == "oblique"
    votes = (np.abs(np.sin(angles[:, None] - angles)) < (0.075 if oblique else 0.045)) @ lengths[indices]
    angle = angles[votes.argmax()]
    if axis != "primary":
        if axis == "cross":
            angle += np.pi / 2
        indices = np.argsort(-lengths)[:300]
        indices = indices[lengths[indices] > 32]
    angle = (angle + np.pi / 2) % np.pi - np.pi / 2
    # Work in a horizontal coordinate system, retaining the transform back to the source.
    h, w = image.shape
    transform = cv2.getRotationMatrix2D((w / 2, h / 2), float(np.degrees(angle)), 1.0)
    flat = cv2.warpAffine(image, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
    lines = cv2.transform(lines[indices].reshape(-1, 2, 2), transform)
    pairs = []
    for (x, y), (u, v) in lines:
        if abs(v - y) > (0.12 if oblique else 0.075) * abs(u - x) or abs(u - x) < (
            32 if axis != "primary" else 55
        ):
            continue
        slope = (v - y) / (u - x)
        middle = y + slope * (w / 2 - x)
        if any(abs(middle - a) < 2 and abs(slope - b) < 0.006 for a, b in pairs):
            continue
        pairs.append((middle, slope))
    candidates = []
    for (a, b), (c, d) in combinations(sorted(pairs[:28]), 2):
        if (24 if oblique else 32) < c - a < 145 and abs(b - d) < (
            0.115 if oblique else min(0.055, (c - a) / w)
        ):
            candidates.append([a, b, c, d])
    if not candidates:
        return
    # The outer edges are usually a few pixels beyond the first and last strings.
    step = np.linspace(0, 1, strings, dtype=np.float32)[None, :, None]
    x = np.arange(0, w, 4, dtype=np.float32)
    gradient = np.abs(cv2.Sobel(flat, cv2.CV_32F, 0, 1, ksize=3))
    gradient = cv2.dilate(np.minimum(gradient, 130), np.ones((3, 1), np.uint8))
    best = 0
    answer = None
    a, b, c, d = np.asarray(candidates, np.float32).T[:, :, None, None]
    for margin in (0.0, 0.05, 0.09, 0.13):
        fraction = margin + (1 - 2 * margin) * step
        y = (a + b * (x - w / 2)) * (1 - fraction) + (c + d * (x - w / 2)) * fraction
        support = cv2.remap(
            gradient, np.broadcast_to(x, y.shape).reshape(-1, len(x)), y.reshape(-1, len(x)), cv2.INTER_LINEAR
        ).reshape(y.shape)
        scores = np.mean(support, axis=2)
        score = np.mean(scores, axis=1) + 0.65 * np.min(scores, axis=1)
        i = score.argmax()
        if score[i] > best:
            best = score[i]
            answer = (
                flat,
                cv2.invertAffineTransform(transform),
                np.array(candidates[i]).reshape(2, 2),
                margin,
            )
    return answer


def wire_peaks(flat, band, *, bilateral=False, oblique=False):
    w = flat.shape[1]
    x = np.arange(w, dtype=np.float32)
    top, bottom = band[:, :1] + band[:, 1:] * (x - w / 2)
    ratio = np.linspace(0.08, 0.92, 26, dtype=np.float32)[:, None]
    y = (top + (bottom - top) * ratio).astype(np.float32)
    slopes = (
        np.linspace(-1.05, 1.05, 71, dtype=np.float32)
        if oblique
        else np.linspace(-0.5, 0.5, 31, dtype=np.float32)
    )
    u = (x + slopes[:, None, None] * (y - (top + bottom) / 2)).astype(np.float32)
    v = (y[None, :, :] + (u - x) * np.mean(band[:, 1])).astype(np.float32)
    sample = (
        cv2.remap(flat, u.reshape(-1, w), v.reshape(-1, w), cv2.INTER_LINEAR)
        .reshape(u.shape)
        .astype(np.float32)
    )
    left, right = np.roll(sample, 5, axis=2), np.roll(sample, -5, axis=2)
    response = sample - 0.5 * (left + right)
    if bilateral:
        # Reject the one-sided shadow of a wire or the end of the fretboard.
        response = np.maximum(sample - np.maximum(left, right), 0) + np.minimum(
            sample - np.minimum(left, right), 0
        )
    # Repeated metal wires can be light or dark depending on the fretboard.
    strength = np.abs(np.mean(np.clip(response, -60, 60), axis=1))
    values = strength.max(axis=0)
    indices = find_peaks(
        values,
        distance=7 if oblique else 11,
        height=max(6 if oblique else 9, np.percentile(values, 98) * 0.38),
    )[0]
    indices = indices[(indices >= 6) & (indices < w - 6)]
    return indices, slopes[strength[:, indices].argmax(axis=0)], values[indices]


def lattice(x, slopes, *, front_view=False):
    """Match a shrinking run of wires, allowing gaps where fingers hide individual frets."""
    if len(x) < 8:
        return
    left, right = np.triu_indices(len(x), 1)
    keep = (right - left <= 6) & (x[right] - x[left] >= 40) & (x[right] - x[left] <= 340)
    if not keep.any():
        return

    rates = [2 ** (-1 / 12)] if front_view else [0.910, 0.925, 0.94, 0.955, 0.97]
    pair, steps, rate = np.meshgrid(np.flatnonzero(keep), np.arange(2, 8), rates, indexing="ij")
    a = x[left[pair.ravel()]][:, None]
    b = x[right[pair.ravel()]][:, None]
    steps, rate = steps.reshape(-1, 1), rate.reshape(-1, 1)
    limit = (b - a) / (1 - rate**steps)
    fraction = 1 - (x - a) / limit
    n = np.round(np.log(np.maximum(0.01, fraction)) / np.log(rate))
    scale = limit * (1 - rate) * rate**n
    err = np.abs(a + limit * (1 - rate**n) - x)
    valid = (err < np.minimum(4, 0.16 * scale)) & (scale > 10) & (scale < 90) & (n >= -24) & (n <= 24)
    score = (valid * (1 - err / 10)).sum(axis=1)
    i = score.argmax()
    selected = valid[i]
    numbers = n[i].astype(int)
    if selected.sum() < 8:
        return
    # Reject isolated edges that lean against the family of fret wires.
    for _ in range(2):
        tilt = np.polyval(np.polyfit(x[selected], slopes[selected], 1), x)
        selected &= abs(slopes - tilt) < 0.105
        if selected.sum() < 8:
            return
    k = np.flatnonzero(selected)
    if np.ptp(x[k]) < 230 or len(k) < 0.62 * np.ptp(numbers[k]):
        return
    # Extend the seed using a projective equal-temperament model, retaining
    # only peaks consistent with both the predicted centres and wire slopes.
    for _ in range(3):
        z = 1 - 2.0 ** (-numbers[k] / 12)
        a, b, c = np.linalg.lstsq(np.stack((z, np.ones_like(z), -x[k] * z), axis=1), x[k], rcond=None)[0]
        steps = np.arange(numbers[k[0]] - 7, numbers[k[-1]] + 8)
        z = 1 - 2.0 ** (-steps / 12)
        denom = 1 + c * z
        pred = (a * z + b) / np.maximum(0.01, denom)
        near = abs(x[:, None] - pred).argmin(axis=1)
        valid = (abs(x - pred[near]) < 3.5) & (abs(slopes - tilt) < 0.105) & (denom[near] > 0.2)
        if valid.sum() < 8:
            return
        numbers = steps[near]
        k = np.flatnonzero(valid)
        if np.any(np.diff(numbers[k]) <= 0):
            return
    if np.ptp(numbers[k]) > 24 or np.ptp(x[k]) < 230:
        return
    return k, numbers[k] - numbers[k[0]]


def marks(flat, band, x, slopes, numbers):
    """Measure local inlay contrast at the centre and at both sides of each fret."""
    w = flat.shape[1]
    pos = (x[1:] + x[:-1]) / 2
    slope = (slopes[1:] + slopes[:-1]) / 2
    top, bottom = band[:, :1] + band[:, 1:] * (pos - w / 2)
    offsets = np.arange(-10, 11, dtype=np.float32)
    profile = np.linspace(0, 1, 72, dtype=np.float32)
    y = top[:, None] + (bottom - top)[:, None] * profile
    u = (
        pos[:, None, None]
        + slope[:, None, None] * (y[:, :, None] - (top + bottom)[:, None, None] / 2)
        + offsets
    )
    v = y[:, :, None] + (u - pos[:, None, None]) * band[:, 1].mean()
    strips = (
        cv2.remap(
            flat, u.astype(np.float32).reshape(-1, 21), v.astype(np.float32).reshape(-1, 21), cv2.INTER_LINEAR
        )
        .reshape(-1, 72, 21)
        .astype(float)
    )
    # A dot or ring contrasts with the wood on both sides, unlike a string.
    mid = strips[:, :, 8:13].mean(axis=2)
    left = strips[:, :, 3:6].mean(axis=2)
    right = strips[:, :, 15:18].mean(axis=2)
    contrast = np.maximum(np.minimum(left - mid, right - mid), np.minimum(mid - left, mid - right))
    values = cv2.blur(np.maximum(contrast, 0), (3, 1))
    double = np.minimum(values[:, 7:24].max(axis=1), values[:, 48:65].max(axis=1))
    single = values[:, 28:44].max(axis=1)
    return [
        (int(n), round(d, 1), round(s, 1))
        for n, d, s, gap in zip(numbers[1:], double, single, np.diff(numbers), strict=False)
        if gap == 1
    ]


def inlay_start(dots, span):
    """Resolve a hidden octave from the distinctive gap between frets 9 and 15."""
    strong = {i for i, double, single in dots if single >= 35 and single >= 2 * double}
    standard = {3, 5, 7, 9, 15, 17, 19, 21}
    if len(strong) < 5:
        return None
    candidates = []
    for start in range(25 - int(span)):
        observed = {i + start for i in strong}
        if (
            observed <= standard
            and {9, 15} <= observed
            and len(observed & {3, 5, 7}) >= 1
            and len(observed & {17, 19, 21}) >= 1
        ):
            candidates.append(start)
    return candidates[0] if len(candidates) == 1 else None


def truncated_band(image, points):
    """Detect a string band fitted to only part of the neck.

    Most fret ridges must continue well beyond the fitted strings
    on the same side. A single shadow or one protruding wire is insufficient.
    """
    wires = points * image.shape[::-1]
    delta = wires[:, 1] - wires[:, 0]
    normal = delta[:, ::-1] * [-1, 1] / np.maximum(1, np.linalg.norm(delta, axis=1)[:, None])
    positions = np.concatenate([np.linspace(a, b, 15) for a, b in ((-0.5, -0.25), (0.1, 0.9), (1.25, 1.5))])
    xy = (
        wires[:, 0, None, None]
        + delta[:, None, None] * positions[None, :, None, None]
        + normal[:, None, None] * np.array([-5, 0, 5])[None, None, :, None]
    )
    strips = cv2.remap(
        image,
        xy.astype(np.float32).reshape(-1, 3, 2),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    left, mid, right = strips.reshape(len(wires), 3, 15, 3).astype(np.float32).transpose(3, 0, 1, 2)
    lo, inside, hi = np.median(np.median(np.abs(mid - (left + right) / 2), axis=0), axis=1)
    return bool(inside >= 20 and max(lo, hi) > 0.5 * inside and min(lo, hi) < 0.25 * inside)


def visible_nut(image, numbers, points):
    """Confirm a broad terminal ridge against the ordinary wires in the same image."""
    if len(numbers) < 14 or numbers[-1] < 16 or not np.array_equal(numbers[:4], [0, 1, 2, 3]):
        return False
    h, w = image.shape
    wires = points * [w, h]
    # Require visible space on the headstock side. The first wire at a crop
    # boundary or one followed by another wire towards the head is not a nut.
    step = wires[0] - wires[1]
    gap = np.linalg.norm(step.mean(axis=0))
    if gap < 24:
        return False
    prior = wires[0] + 1.06 * step
    return nut_contrast(image, prior, wires, gap)


def nut_contrast(image, prior, wires, gap):
    """Measure a light ridge across the neck, using both flanks as the background."""
    h, w = image.shape
    rows = np.concatenate((prior[None], wires))
    delta = rows[:, 1] - rows[:, 0]
    across = delta[:, ::-1] * [-1, 1] / np.maximum(1, np.linalg.norm(delta, axis=1)[:, None])
    along = np.linspace(0.06, 0.94, 35)
    xy = (
        rows[:, 0, None, None]
        + delta[:, None, None] * along[None, :, None, None]
        + across[:, None, None] * np.arange(-8, 9)[None, None, :, None]
    )
    if np.any(xy[:2] < 0) or np.any(xy[:2] >= [w - 1, h - 1]):
        return False
    strips = cv2.remap(image, xy.astype(np.float32).reshape(-1, 17, 2), None, cv2.INTER_LINEAR)
    strips = strips.reshape(len(rows), len(along), 17).astype(np.float32)
    background = np.maximum(strips[:, :, :3].mean(axis=2), strips[:, :, -3:].mean(axis=2))
    peaks = np.maximum(strips[:, :, 3:-3] - background[:, :, None], 0)
    strength = np.median(peaks.max(axis=2), axis=1)
    area = np.median(peaks.sum(axis=2), axis=1)
    width = area / np.maximum(strength, 1)
    return bool(
        np.percentile(peaks[1].max(axis=1), 20) >= 35
        and strength[1] >= 60
        and np.median(strength[2:]) >= 25
        and area[1] >= 1.65 * np.median(area[2:])
        and max(2.5, 1.2 * np.median(width[2:])) <= width[1] <= gap / 4
        and strength[0] < 0.5 * np.median(strength[2:])
    )


def compact_octave(dots, span):
    """Only use a unique, high-contrast double dot with markers on both sides."""
    singles = {i for i, d, s in dots if s >= 30 and s >= 2 * d}
    offsets = []
    for n, double, single in dots:
        if double < 30 or double < 2 * single or not span - 12 <= n <= 12:
            continue
        if sum(i < n for i in singles) >= 2 and any(n + k in singles for k in (3, 5, 7, 9)):
            offsets.append(int(12 - n))
    return offsets[0] if len(offsets) == 1 else None


def compact_nut(image, numbers, points, start):
    """Check the octave offset against the image at the predicted nut.

    Only use the projection as a probe. Never add an extrapolated wire to
    the calibration, even when the probe passes.
    """
    if len(numbers) < 12 or start + numbers[0] > 4 or start + numbers[-1] < 15:
        return False
    wires = points * image.shape[::-1]
    z = fret_x(numbers + start)
    targets = fret_x([0, -1])
    ends = []
    for side in (0, 1):
        x, y = wires[:, side].T
        if np.ptp(x) < 100:
            return False
        design = np.stack((z, np.ones_like(z), -x * z), axis=1)
        a, b, c = np.linalg.lstsq(design, x, rcond=None)[0]
        if np.min(1 + c * targets) < 0.5:
            return False
        u = (a * targets + b) / (1 + c * targets)
        ends.append(np.stack((u, np.polyval(np.polyfit(x, y, 1), u)), axis=1))
    nut, prior = np.stack(ends, axis=1)
    gap = np.linalg.norm((prior - nut).mean(axis=0))
    if not 16 <= gap <= 80:
        return False
    others = wires[numbers + start > 0]
    return nut_contrast(image, prior, np.concatenate((nut[None], others)), gap)


def frame_grid(image, strings, axes=("primary",)):
    if image.shape[0] > image.shape[1]:
        grid = frame_grid(cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), strings, axes)
        if grid is None:
            return
        nums, xy, start, direction = grid
        return nums, np.stack((xy[:, :, 1], 1 - xy[:, :, 0]), axis=2), start, direction
    # On an unobstructed neck, long fret wires can outvote the strings.
    # Test the other axis only if the first has no valid temperament lattice.
    for axis in axes:
        grid = oriented_grid(image, strings, axis)
        if grid is not None:
            return grid


def oriented_grid(image, strings, axis):
    singles_only = axis == "inlays"
    compact = axis == "compact"
    if singles_only or compact:
        axis = "primary"
    band = string_band(image, strings, axis=axis)
    if band is None:
        return
    flat, transform, edges, margin = band
    sample, band_edges = flat, edges
    if compact:
        # Small fret intervals fall below the usual peak separation. Sample
        # only the strip containing the strings at twice the original scale.
        h, w = flat.shape
        if edges[1, 0] - edges[0, 0] > 56:
            return
        ends = edges[:, :1] + edges[:, 1:] * np.array([-w / 2, w / 2])
        y0 = max(0, int(ends.min()) - 16)
        y1 = min(h, int(ends.max()) + 17)
        if y1 <= y0:
            return
        sample = cv2.resize(flat[y0:y1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        band_edges = edges.copy()
        band_edges[:, 0] = 2 * (edges[:, 0] - y0) + 0.5
    centers, tilts, _ = wire_peaks(sample, band_edges, bilateral=compact or axis != "primary")
    if len(centers) > 65:
        return
    candidates = []
    for direction in (1, -1):
        fit = lattice(
            direction * centers[::direction], direction * tilts[::direction], front_view=axis != "primary"
        )
        if fit is None:
            continue
        indices, numbers = fit
        if axis != "primary" and len(indices) < 0.8 * len(centers):
            continue
        x = centers[::direction][indices]
        slope = tilts[::direction][indices]
        dots = marks(sample, band_edges, x, slope, numbers)
        if compact:
            x = (x - 0.5) / 2
        votes = []
        for n, d, s in dots:
            if not numbers[-1] - 12 <= n <= 12 or d < 7 or d < 1.6 * s + 2:
                continue
            singles = sum(a > 4 and a > b for f, b, a in dots if f - n in (-9, -7, -5, -3, 3, 5, 7, 9))
            votes.append((singles + min(d, 25) / 10, n))
        votes.sort(reverse=True)
        start = 0 if numbers[-1] == 24 and len(numbers) >= 22 else None
        if votes and votes[0][0] >= 2.4 and (len(votes) == 1 or votes[0][0] > votes[1][0] + 1):
            start = 12 - votes[0][1]
        if compact:
            start = compact_octave(dots, numbers[-1])
            if start is None or len(numbers) < 12:
                continue
        if singles_only:
            start = inlay_start(dots, numbers[-1])
        # Reconstruct measured endpoints, never extrapolate beyond visible wires.
        h, w = flat.shape
        top, bottom = edges[:, :1] + edges[:, 1:] * (x - w / 2)
        margin = np.clip(margin, 0.045, 0.11)
        y = np.stack((bottom - margin * (bottom - top), top + margin * (bottom - top)), axis=1)
        u = x[:, None] + slope[:, None] * (y - y.mean(axis=1, keepdims=True))
        y += (u - x[:, None]) * edges[::-1, 1]
        points = cv2.transform(np.stack((u, y), axis=2), transform) / [w, h]
        valid = ((points >= 0) & (points <= 1)).all(axis=(1, 2))
        if valid.sum() < 8:
            continue
        if compact and not compact_nut(image, numbers[valid], points[valid], start):
            continue
        candidates.append((numbers[valid], points[valid], start, direction))
    if candidates:
        return max(candidates, key=lambda c: len(c[0]))


def perspective_run(x, slope, strength):
    """Look for a prominent nut and two following wires, then verify distant wires."""
    if not 9 <= len(x) <= 65:
        return
    # For a plane in perspective, x(z)=nut + scale*z/(1+k*z),
    # where z is the fraction of the scale length up to the fret.
    z = 1 - 2.0 ** (-np.arange(21) / 12)
    k = np.linspace(0.85, 3.4, 103)[:, None]
    relative = z[None, :] / (1 + k * z)
    relative /= relative[:, 1:2]
    runs = []
    for i in range(min(5, len(x) - 8)):
        if strength[i] < max(32, 0.82 * max(strength)):
            continue
        for j in range(i + 1, min(i + 5, len(x) - 6)):
            gap = x[j] - x[i]
            if not 44 <= gap <= 140:
                continue
            predicted = x[i] + gap * relative
            spacing = np.diff(predicted, axis=1, prepend=predicted[:, :1] - gap)
            distance = np.abs(predicted[:, :, None] - x)
            idx = distance.argmin(axis=2)
            errors = distance.min(axis=2)
            hits = (errors < np.minimum(3.5, 0.32 * spacing)) & (spacing > 6.5)
            for q in np.flatnonzero(hits[:, 2] & (hits.sum(axis=1) >= 9)):
                steps = np.flatnonzero(hits[q])
                chosen = idx[q, steps]
                tilt = np.polyval(np.polyfit(x[chosen], slope[chosen], 1), x[chosen])
                steps = steps[np.abs(tilt - slope[chosen]) < 0.115]
                if len(steps) < 9 or not np.array_equal(steps[:3], [0, 1, 2]) or sum(steps >= 7) < 5:
                    continue
                chosen = idx[q, steps]
                if np.ptp(x[chosen]) < 235 or np.ptp(slope[chosen]) < 0.2:
                    continue
                score = len(chosen) - np.sum(errors[q, steps]) / 6
                runs.append((score, chosen, steps))
    if not runs:
        return
    _, indices, numbers = max(runs, key=lambda r: r[0])
    return indices, numbers


def perspective_grid(image, strings):
    result = string_band(image, strings, axis="oblique")
    if result is None:
        return
    flat, transform, edges, margin = result
    centers, tilts, strength = wire_peaks(flat, edges, bilateral=True, oblique=True)
    for direction in (1, -1):
        run = perspective_run(
            direction * centers[::direction], direction * tilts[::direction], strength[::direction]
        )
        if run is None:
            continue
        indices, numbers = run
        x = centers[::direction][indices]
        slope = tilts[::direction][indices]
        h, w = flat.shape
        top, bottom = edges[:, :1] + edges[:, 1:] * (x - w / 2)
        middle = (top + bottom) / 2
        margin = np.clip(margin, 0.045, 0.11)
        y = np.stack((bottom - margin * (bottom - top), top + margin * (bottom - top)), axis=1)
        u = x[:, None] + slope[:, None] * (y - middle[:, None]) / (1 - slope[:, None] * edges[::-1, 1])
        y += (u - x[:, None]) * edges[::-1, 1]
        points = cv2.transform(np.stack((u, y), axis=2), transform) / [w, h]
        valid = ((points >= 0) & (points <= 1)).all(axis=(1, 2))
        # A nut must be fully visible and bright across the whole neck.
        # Otherwise a strong interior wire could shift every position.
        if not valid[0] or valid.sum() < 8:
            continue
        probes = np.linspace(points[0, 0], points[0, 1], 25) * [w, h]
        ridge = cv2.remap(image, probes.astype(np.float32).reshape(-1, 1, 2), None, cv2.INTER_LINEAR)
        if np.percentile(ridge, 20) < 135:
            continue
        return numbers[valid], points[valid], 0, direction


def calibration_for(proposal, number, asset_id, strings, reverse=False):
    first = number - proposal["anchor"]
    lines = []
    for i, (n, points) in enumerate(zip(proposal["numbers"], proposal["points"], strict=True)):
        a, b = points[::-1] if reverse else points
        lines.append(
            {
                "fret": first + n,
                "first": dict(zip("xy", a, strict=False)),
                "last": dict(zip("xy", b, strict=False)),
                "role": "check" if 0 < i < len(proposal["numbers"]) - 1 and i % 4 == 2 else "fit",
            }
        )
    cal = Calibration(
        asset_id=asset_id,
        track=0,
        source_pts_us=proposal["pts_us"],
        string_count=strings,
        mirrored=proposal["mirrored"],
        frets=lines,
    )
    quality = fit_geometry(cal, proposal["width"], proposal["height"], 24)
    if not quality["valid"] or not quality["control_checked"]:
        raise ValueError("Не совпали контрольные линии грифа")
    return cal, quality


def propose(frames, strings):
    # Keep the standard string fit authoritative across the whole sample.
    # Retain eight grey frames for the short-segment and perspective fallbacks.
    reserve = []

    def samples():
        for pts, image in frames:
            if len(reserve) < 8:
                reserve.append((pts, image))
            yield pts, image

    # Retain just the best unnumbered pair for a second reading of the
    # inlays. Never preempt an independently numbered primary grid.
    pair = []
    terminal = []
    primary = stable_grid(samples(), strings, frame_grid, unresolved=pair, terminal=terminal)
    if primary is not None:
        if primary["number"] is None and pair:
            numbered = stable_grid(pair, strings, lambda image, count: frame_grid(image, count, ("inlays",)))
            if numbered and numbered["number"] is not None and numbered["points"] == primary["points"]:
                return numbered
        if primary["number"] is None and terminal:
            return terminal[0]
        return primary
    secondary = stable_grid(
        reserve, strings, lambda image, count: frame_grid(image, count, ("cross", "short"))
    )
    if secondary is not None:
        return secondary
    oblique = stable_grid(reserve, strings, perspective_grid)
    if oblique and oblique["number"] == oblique["anchor"]:
        oblique["oblique"] = True
        return oblique
    compact = stable_grid(reserve, strings, lambda image, count: frame_grid(image, count, ("compact",)))
    if compact and compact["number"] is not None:
        return compact


def stable_grid(frames, strings, detector, *, unresolved=None, terminal=None):
    last_image = None
    previous = None
    last_pts = -200000
    ambiguous = None
    for pts, image in frames:
        grid = detector(image, strings)
        if grid is None:
            continue
        numbers, points, start, direction = grid
        if previous is not None and 0 < pts - last_pts <= 110000 and previous[3] == direction:
            old_n, old_p, old_start, _ = previous
            # Match both ends of each detected wire independently across two nearby frames.
            distance = np.linalg.norm((points[:, None] - old_p) * image.shape[::-1], axis=3).max(axis=2)
            j = distance.argmin(axis=1)
            stable = distance.min(axis=1) < 6
            offsets = old_n[j] - numbers
            if stable.sum() >= 7 and len(set(offsets[stable])) == 1:
                delta = int(offsets[stable][0])
                automatic = start is not None and old_start is not None and start == old_start + delta
                use = np.flatnonzero(stable)
                if len(use) > 20:
                    use = use[np.linspace(0, len(use) - 1, 20).round().astype(int)]
                ns = numbers[use] - numbers[use[0]]
                anchor = int(ns[len(ns) // 2])
                proposal = {
                    "pts_us": int(pts),
                    "numbers": ns.tolist(),
                    "points": points[use].tolist(),
                    "anchor": anchor,
                    "mirrored": direction < 0,
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "number": int(start + numbers[use[0]] + anchor) if automatic else None,
                }
                try:
                    calibration_for(proposal, proposal["number"] if automatic else anchor, "preview", strings)
                except ValueError:
                    pass
                else:
                    if automatic:
                        return proposal
                    if truncated_band(image, points[use]) and truncated_band(last_image, old_p[j[use]]):
                        # A fret number alone cannot repair a partial-width grid.
                        # Clear the pair and require fresh evidence on both frames.
                        previous = None
                        last_image = None
                        continue
                    if (
                        terminal is not None
                        and not terminal
                        and start is None
                        and old_start is None
                        and delta == 0
                        and use[0] == 0
                        and visible_nut(image, numbers, points)
                        and visible_nut(last_image, old_n, old_p)
                    ):
                        terminal.append({**proposal, "number": anchor})
                    if not ambiguous or ns[-1] > ambiguous["numbers"][-1]:
                        ambiguous = proposal
                        if unresolved is not None:
                            unresolved[:] = [(last_pts, last_image), (pts, image)]
        last_image = image
        previous = grid
        last_pts = pts
    return ambiguous
