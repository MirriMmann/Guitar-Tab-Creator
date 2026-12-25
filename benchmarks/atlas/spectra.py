"""Numerical calibration controls from Ikymuco's personal_calibration (0759af1).

Inputs are magnitude spectra on the same frequency bins from separate takes.
No decoding, model weights or reference labels are needed here.
"""

from itertools import product
from math import prod

import numpy as np
from scipy.optimize import nnls


def normalized(values):
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Expected finite non-negative spectrum")
    length = np.linalg.norm(v)
    return v / length if length > 1e-10 else None


def template(profile, position):
    """Shift the nearest measured frets on the same string and interpolate."""
    string, fret = position
    frets = sorted(f for s, f in profile if s == string)
    if not frets:
        return None
    lo = max((f for f in frets if f <= fret), default=frets[0])
    hi = min((f for f in frets if f >= fret), default=frets[-1])

    def shift(anchor):
        v = normalized(profile[string, anchor])
        if v is None:
            return None
        bins = np.arange(len(v))
        return normalized(np.interp(bins / 2 ** ((fret - anchor) / 12), bins, v, left=0.0, right=0.0))

    left = shift(lo)
    if lo == hi or left is None:
        return left
    right = shift(hi)
    if right is None:
        return None
    if left.shape != right.shape:
        raise ValueError("Incompatible spectral bins")
    weight = (fret - lo) / (hi - lo)
    return normalized((1 - weight) * left + weight * right)


def fit_costs(spectrum, profile, groups):
    """Return best squared residual per position in each voice, or abstain.

    Do not favour a string just because the competing profile is incomplete.
    Compare configurations of the same size only. More voices always make
    an unpenalized fit easier, even when their fitted amplitude is zero.
    """
    y = normalized(spectrum)
    if y is None or not groups or not all(groups):
        return None
    if len(groups) > 12 or prod(map(len, groups)) > 4096:
        raise ValueError("Too many chord combinations")
    bank = {pos: template(profile, pos) for group in groups for pos in group}
    if any(v is None for v in bank.values()):
        return None
    if any(v.shape != y.shape for v in bank.values()):
        raise ValueError("Incompatible spectral bins")
    costs = [{} for _ in groups]
    for combo in product(*groups):
        if len({s for s, _ in combo}) != len(combo):
            continue
        _, residual = nnls(np.column_stack([bank[p] for p in combo]), y)
        for row, pos in zip(costs, combo, strict=True):
            row[pos] = min(row.get(pos, float("inf")), float(residual**2))
    return costs if all(costs) else None
