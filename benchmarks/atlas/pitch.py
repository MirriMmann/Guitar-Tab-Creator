"""Offline adaptation of Ikymuco's pitch_first_core and repeat_core (0759af1).

One ledger entry per sounding voice. Positions are one-based from the thinnest
string. Intervals are half-open and never shortened by the assignment.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.signal import find_peaks
from scipy.sparse import coo_matrix

Position = tuple[int, int]


@dataclass(frozen=True)
class Attack:
    index: int
    midi: int
    onset_us: int
    offset_us: int
    confidence: float = 1.0

    def __post_init__(self):
        if not (0 <= self.midi <= 127 and 0 <= self.onset_us < self.offset_us and 0 <= self.confidence <= 1):
            raise ValueError("Invalid attack")


def distinct_peak(curve, first_us, second_us):
    """Require two different onset peaks and a separating valley on this pitch."""
    if curve is None:
        return False
    times, values = map(np.asarray, curve)
    if (
        times.ndim != 1
        or times.shape != values.shape
        or not np.isfinite(times).all()
        or not np.isfinite(values).all()
        or np.any(times[1:] <= times[:-1])
    ):
        raise ValueError("Expected a finite increasing microsecond axis and matching onset curve")
    peaks, _ = find_peaks(values, height=0.25, prominence=0.04, distance=2)
    if len(peaks) < 2:
        return False
    a, b = sorted((first_us, second_us))
    # Disjoint windows prevent two close proposals from claiming the same peak.
    radius = min(45_000, (b - a - 1) // 2)
    left, right = (min(peaks, key=lambda i: abs(int(times[i]) - t)) for t in (a, b))
    if abs(int(times[left]) - a) > radius or abs(int(times[right]) - b) > radius:
        return False
    return bool(
        int(times[right]) - int(times[left]) >= 35_000
        and min(values[left : right + 1]) <= 0.65 * min(values[left], values[right])
    )


def select_pitch(groups, threshold, *, anchors=(), curves=None):
    """Select at most one hypothesis per voice group, without consulting fingering."""
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    out = list(anchors)
    seen = {a.index for a in out}
    if len(seen) != len(out):
        raise ValueError("Duplicate anchor")
    active = set()
    variants = []
    for group_id, group in enumerate(groups):
        for a in group:
            if a.index in seen:
                active.add(group_id)
            variants.append((group_id, a))
    for group_id, a in sorted(variants, key=lambda x: (-x[1].confidence, x[1].onset_us, x[1].index)):
        if a.confidence < threshold:
            break
        if group_id in active or a.index in seen:
            continue
        nearby = [x for x in out if x.midi == a.midi and abs(x.onset_us - a.onset_us) < 100_000]
        if any(
            abs(x.onset_us - a.onset_us) < 35_000
            or not distinct_peak((curves or {}).get(a.midi), x.onset_us, a.onset_us)
            for x in nearby
        ):
            continue
        out.append(a)
        active.add(group_id)
        seen.add(a.index)
    return sorted(out, key=lambda x: (x.onset_us, x.midi, x.index))


def positions(midi, tuning, fret_count, capo):
    if not tuning or not 0 <= capo <= fret_count:
        raise ValueError("Invalid instrument")
    return [
        (s, midi - pitch - capo) for s, pitch in enumerate(tuning, 1) if capo <= midi - pitch <= fret_count
    ]


@dataclass(frozen=True)
class Assignment:
    by_index: dict[int, Position | None]
    optimal: bool


def assign_positions(attacks, costs, tuning, fret_count, capo=0, *, locked=None):
    """Maximize assigned voices, then prefer lower costs among supplied candidates.

    Missing evidence never creates a new position. A lock is a hard constraint.
    Limit this diagnostic to short phrases and fail explicitly on invalid locks.
    """
    events = sorted(attacks, key=lambda a: (a.onset_us, a.index))
    locked = locked or {}
    result = dict.fromkeys(a.index for a in events)
    if len(result) != len(events) or not locked.keys() <= result.keys():
        raise ValueError("Duplicate index or unknown lock")
    if len(events) > 512 or len(tuning) > 12:
        raise ValueError("Split the diagnostic into shorter phrases or check tuning")
    options = []
    penalties = []
    constraints = []
    lower = []
    # For each string, constrain all intervals active at a new onset together.
    # This avoids the quadratic number of pairwise constraints in the original.
    active = {}
    for a in events:
        valid = positions(a.midi, tuning, fret_count, capo)
        if a.index in locked:
            pos = locked[a.index]
            if pos not in valid:
                raise ValueError("Unplayable lock")
            choices = {pos: 0.0}
        else:
            choices = {p: float(c) for p, c in costs.get(a.index, {}).items() if p in valid}
        if not choices:
            continue
        if not all(math.isfinite(c) for c in choices.values()):
            raise ValueError("Nonfinite assignment cost")
        best = min(choices.values())
        row = []
        for pos, cost in sorted(choices.items()):
            string = pos[0]
            idx = len(options)
            row.append(idx)
            options.append((a, pos))
            penalties.append(min(25.0, cost - best) + 0.2 * (1 - a.confidence))
            live = [i for i in active.get(string, []) if options[i][0].offset_us > a.onset_us]
            if live:
                constraints.append([*live, idx])
            if a.index in locked and any(options[i][0].index in locked for i in live):
                raise ValueError("Overlapping locks")
            active[string] = [*live, idx]
            lower.append(int(a.index in locked))
        constraints.append(row)
    if not options:
        return Assignment(result, True)

    rows = np.repeat(np.arange(len(constraints)), [len(row) for row in constraints])
    cols = np.concatenate(constraints)
    matrix = coo_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(constraints), len(options))).tocsc()
    # Even the worst total penalty must cost less than losing one voice.
    objective = np.asarray(penalties) - (26 * len(events) + 1)
    sol = milp(
        objective,
        integrality=np.ones(len(options)),
        bounds=Bounds(lower, 1),
        constraints=LinearConstraint(matrix, -np.inf, 1),
        options={"time_limit": 3.0, "mip_rel_gap": 0.0},
    )
    if sol.success and sol.x is not None:
        chosen = set(np.flatnonzero(sol.x > 0.5))
    else:
        # Deterministic conservative fallback on timeout, with locks placed first.
        chosen = {i for i, forced in enumerate(lower) if forced}
        for i in sorted(range(len(options)), key=penalties.__getitem__):
            a, p = options[i]
            if all(
                a.index != options[j][0].index
                and (
                    p[0] != options[j][1][0]
                    or a.offset_us <= options[j][0].onset_us
                    or a.onset_us >= options[j][0].offset_us
                )
                for j in chosen
            ):
                chosen.add(i)
    for i in chosen:
        a, pos = options[i]
        result[a.index] = pos
    if any(sum(i in chosen for i in row) > 1 for row in constraints) or not locked.items() <= result.items():
        raise RuntimeError("Infeasible position assignment")
    return Assignment(result, bool(sol.success and sol.x is not None))
