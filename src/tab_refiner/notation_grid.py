"""Shared musical grid layout and bounded, ordered attack quantization."""

from bisect import bisect_right
from fractions import Fraction
from itertools import pairwise
from typing import Literal

Meter = Literal["4/4", "3/4", "6/8"]
MeterChoice = Literal["auto", "4/4", "3/4", "6/8"]
METERS = {"4/4": (4, 4), "3/4": (3, 4), "6/8": (6, 8)}
SUBDIVISIONS = (16, 32, 64)
# 120 seconds at 240 quarter notes/min in a three-quarter bar, plus a pickup.
MAX_RECORDING_BARS = 161


def measure_ticks(meter, subdivision):
    if meter not in METERS:
        raise ValueError("Поддерживаются размеры 4/4, 3/4 и 6/8")
    numerator, denominator = METERS[meter]
    return numerator * subdivision // denominator


def validate_pickup(meter, pickup_eighths):
    if type(pickup_eighths) is not int or not 0 <= pickup_eighths < measure_ticks(meter, 8):
        raise ValueError("Затакт должен быть короче полного такта")


def bar_lengths(bars, subdivision, meter="4/4", pickup_eighths=0):
    validate_pickup(meter, pickup_eighths)
    lengths = [measure_ticks(meter, subdivision)] * bars
    if lengths and pickup_eighths:
        lengths[0] = pickup_eighths * subdivision // 8
    return lengths


def bars_for_ticks(end, subdivision, meter="4/4", pickup_eighths=0):
    validate_pickup(meter, pickup_eighths)
    whole = measure_ticks(meter, subdivision)
    if end <= 0:
        return 0
    first = pickup_eighths * subdivision // 8 if pickup_eighths else whole
    return 1 + (max(0, end - first) + whole - 1) // whole


def uniform_score_meter(raw):
    masters = raw["masterbars"]
    signatures = {
        f"{m.get('timesignaturenumerator', 4)}/{m.get('timesignaturedenominator', 4)}" for m in masters
    }
    if len(signatures) != 1 or not signatures <= METERS.keys():
        raise ValueError("Общая сетка должна иметь постоянный размер 4/4, 3/4 или 6/8")
    meter = next(iter(signatures))
    if any(m.get("isanacrusis") for m in masters[1:]):
        raise ValueError("Неполные промежуточные такты требуют ручной проверки")
    pickup = 0
    if masters[0].get("isanacrusis"):
        # An anacrusis uses the longest actually occupied voice of the first bar.
        lengths = []
        for track in raw["tracks"]:
            for staff in track["staves"]:
                for voice in staff["bars"][0]["voices"]:
                    beats = voice["beats"]
                    if not beats or all(b.get("isempty") for b in beats):
                        continue
                    length = Fraction(0)
                    for beat in beats:
                        if beat.get("gracetype", 0) or beat.get("tupletnumerator", -1) > 0:
                            raise ValueError("Нестандартный затакт требует ручной проверки")
                        dots = beat.get("dots", 0)
                        length += Fraction(8, beat["duration"]) * Fraction(2 ** (dots + 1) - 1, 2**dots)
                    lengths.append(length)
        maximum = max(lengths, default=Fraction(0))
        if maximum.denominator != 1 or maximum <= 0:
            raise ValueError("Затакт должен быть представим восьмыми долями")
        pickup = int(maximum)
        validate_pickup(meter, pickup)
    return meter, pickup


def tick_complexity(tick, resolution):
    for subdivision, cost in ((4, 0), (8, 2), (16, 4), (32, 8)):
        if subdivision <= resolution and tick % (resolution // subdivision) == 0:
            return cost
    return 13


def fit_attack_ticks(onsets, clock_beat, clock_time, *, resolution, subdivision, fixed=None, strict=False):
    """Find a monotone path near the clock, favoring simple intervals and positions."""
    if subdivision > resolution or resolution % subdivision:
        raise ValueError("Недопустимая детализация сетки")
    if not onsets or any(b <= a for a, b in pairwise(onsets)):
        raise ValueError("Времена атак должны строго возрастать")
    step, units = resolution // subdivision, resolution / 4
    fixed = fixed or {}
    previous_costs, parents = {}, []
    for i, onset in enumerate(onsets):
        ideal = clock_beat(onset) * units
        center = round(ideal / step) * step
        step_us = clock_time((center + step) / units) - clock_time(center / units)
        if strict and i and onset - onsets[i - 1] < step_us * 0.48:
            raise ValueError("Атаки слишком близки для выбранной сетки")
        if i in fixed:
            if fixed[i] < 0 or fixed[i] % step:
                raise ValueError("Принятый якорь не представим в выбранной сетке")
            choices = [fixed[i]]
        else:
            choices = sorted({center + k * step for k in range(-2, 3) if center + k * step >= 0})
        costs, links = {}, {}
        for tick in choices:
            measured = clock_time(tick / units)
            error = abs(measured - onset)
            if strict and i not in fixed and error > max(30_000, step_us * 0.56):
                continue
            local = error / 1000 + tick_complexity(tick, resolution)
            if not i:
                costs[tick], links[tick] = local, None
                continue
            options = []
            for last, cost in previous_costs.items():
                if last >= tick:
                    continue
                gap_error = abs(measured - clock_time(last / units) - (onset - onsets[i - 1]))
                transition = 0.35 * gap_error / 1000 + 0.35 * tick_complexity(tick - last, resolution)
                options.append((cost + local + transition, last))
            if options:
                costs[tick], links[tick] = min(options)
        if not costs:
            raise ValueError("Ноты слишком близки для выбранной сетки; уточните времена или темп")
        previous_costs = costs
        parents.append(links)
    end = min(previous_costs, key=previous_costs.get)
    cost = previous_costs[end]
    path = [end]
    for links in reversed(parents[1:]):
        path.append(links[path[-1]])
    return list(reversed(path)), cost


def quantization_quality(metrics, attack_cost, attack_count, ends, resolution, subdivision):
    complexity = sum(tick_complexity(end, resolution) for end in ends) / len(ends)
    return (
        attack_cost / attack_count
        + 0.6 * metrics["offset_mae_ms"]
        + 0.15 * metrics["duration_mae_ms"]
        + 0.5 * complexity
        + {8: 0, 16: 0, 32: 4, 64: 11}[subdivision]
    )


def split_duration(start, end, resolution=16, meter="4/4", pickup_eighths=0):
    """Use explicit dots/ties with no part crossing a metrical bar boundary."""
    if end <= start:
        return []
    lengths = bar_lengths(
        bars_for_ticks(end, resolution, meter, pickup_eighths), resolution, meter, pickup_eighths
    )
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    symbols = []
    for duration in (1, 2, 4, 8, 16, 32, 64):
        for dots in range(3):
            value = Fraction(resolution, duration) * Fraction(2 ** (dots + 1) - 1, 2**dots)
            if value.denominator == 1:
                symbols.append((int(value), duration, dots))
    symbols.sort(reverse=True)
    parts = []
    while start < end:
        bar = bisect_right(boundaries, start) - 1
        boundary = min(end, boundaries[bar + 1])
        length = boundary - start
        best = {0: []}
        for n in range(1, length + 1):
            options = [best[n - v] + [(v, d, dots)] for v, d, dots in symbols if n >= v]
            best[n] = min(options, key=lambda p: (len(p), sum(v[2] for v in p)))
        for ticks, duration, dots in best[length]:
            parts.append(
                {"bar": bar, "start_tick": start, "ticks": ticks, "duration": duration, "dots": dots}
            )
            start += ticks
    return parts
