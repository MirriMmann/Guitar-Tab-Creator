"""Compare phrase notation on fixed attacks. Recording times remain immutable."""

from bisect import bisect_right
from collections import Counter
from itertools import groupby, pairwise
from statistics import mean

import numpy as np

from .audio_draft import grid_timing_metrics, make_grid, resolve_grid_overlaps
from .notation_grid import (
    MAX_RECORDING_BARS,
    SUBDIVISIONS,
    bars_for_ticks,
    fit_attack_ticks,
    measure_ticks,
    tick_complexity,
)
from .recording_tempo import recording_meter


def local_clock(times, period):
    """Smooth cumulative timing drift only when a recurring pulse supports it."""
    if len(times) < 8:
        return None
    gaps = np.diff(times)
    steps = np.rint(gaps * 4 / period).astype(int)
    if min(steps) < 1 or max(Counter(steps).values()) < 4:
        return None
    beats = np.r_[0, np.cumsum(steps)] / 4
    # Smooth phase over five attacks. A single late attack cannot move a whole beat.
    drift = times - beats * period
    phase = np.convolve(np.pad(drift, 2, mode="edge"), np.array([1, 2, 3, 2, 1]) / 9, "valid")
    phase[0] = 0
    clock = beats * period + phase
    rates = np.diff(clock) / np.diff(beats) / period
    if (
        max(abs(rates - 1)) > 0.15
        or max(abs(np.diff(rates))) > 0.10
        or max(abs(clock - times)) > min(60_000, 0.12 * period)
    ):
        return None
    return (beats * 4).astype(int).tolist(), clock.tolist(), float(np.mean(abs(rates - 1)))


def triplet_path(times, period):
    """Allow only complete groups of three, with an observed following downbeat."""
    ticks = [round(t * 12 / period) for t in times]
    if len(ticks) < 4 or len(set(ticks)) != len(ticks):
        return None
    groups = {tick // 12 * 12 for tick in ticks if tick % 3}
    if not groups:
        return None
    observed = set(ticks)
    for start in groups:
        if observed.intersection(range(start, start + 13)) != {start, start + 4, start + 8, start + 12}:
            return None
    clock = [tick * period / 12 for tick in ticks]
    if max(abs(t - c) for t, c in zip(times, clock, strict=True)) > min(22_000, period / 24):
        return None
    return ticks, clock, sorted(groups)


def score_guide(state):
    """Only matched notes of a rhythmically valid draft can suggest intervals."""
    if state["score"]["diagnostics"]:
        return {}
    return {
        state["event_ids"][e["address"]]: e["beat_position"]["num"] / e["beat_position"]["den"]
        for e in state["score"]["events"]
        if not e["tie"] and e["track"] == state["selected_track"]
    }


def guide_bonus(items, ticks, units, guide):
    matched = [
        (ticks[n["onset_us"]] / units, guide[n["source_id"]]) for n in items if n["source_id"] in guide
    ]
    gaps = [(b - a, d - c) for (a, c), (b, d) in pairwise(sorted(matched)) if b > a and d > c]
    if len(gaps) < 3:
        return 0
    return 5 * mean(abs(a - b) < 0.01 for a, b in gaps)


def release_ticks(grid, ticks, clock, groups, *, cluster_tails):
    """Cluster close chord tails. Never force a sustained voice to end at a new attack."""
    resolution = grid["subdivision"]
    step = 240_000_000 / (grid["bpm"] * resolution)
    units = resolution // 4
    nodes = set(groups)
    width = measure_ticks(grid["meter"], resolution)
    pickup = grid["pickup_eighths"] * resolution // 8

    def time(tick):
        i = bisect_right(ticks, tick) - 1
        if i == len(ticks) - 1:
            return clock[i] + (tick - ticks[i]) * step
        return clock[i] + (clock[i + 1] - clock[i]) * (tick - ticks[i]) / (ticks[i + 1] - ticks[i])

    def valid(tick):
        if resolution != 48:
            return True
        return tick % (4 if tick // 12 * 12 in nodes else 3) == 0

    for start, members in groupby(grid["notes"], key=lambda n: n["start_tick"]):
        chord = sorted(members, key=lambda n: n["offset_us"])
        i = bisect_right(ticks, start)
        following = ticks[i] if i < len(ticks) else None
        limit = min(210_000, step * units * 0.5) if cluster_tails and len(chord) > 1 else 0
        while chord:
            onset = chord[0]["offset_us"]
            pos = bisect_right(clock, onset) - 1
            release = ticks[pos] + (onset - clock[pos]) / step
            boundary = max(
                pickup + ((start - pickup) // width + 1) * width,
                pickup + round((release - pickup) / width) * width,
            )
            cluster = [chord.pop(0)]
            while (
                chord
                and chord[0]["offset_us"] - cluster[0]["offset_us"] <= limit
                and not onset <= time(boundary) + step * 0.55 < chord[0]["offset_us"]
            ):
                cluster.append(chord.pop(0))
            target = mean(n["offset_us"] for n in cluster)
            pos = bisect_right(clock, target) - 1
            center = ticks[pos] + round((target - clock[pos]) / step)
            # Keep an audible continuation across a bar even if the mean is near its edge.
            low = start + 1
            if target > time(boundary) + step * 0.55:
                low = boundary + 1

            def loss(end, target=target, start=start, following=following):
                error = abs(time(end) - target) / 1000
                if resolution != 48:
                    error += 1.8 * tick_complexity(end - start, resolution)
                if end == following and target - time(start) >= 0.68 * (time(end) - time(start)):
                    error -= min(42, step * units / 1000 * 0.09)
                return error

            choices = [end for end in range(max(low, center - 4), max(low, center) + 5) if valid(end)]
            if target <= time(boundary) and any(end <= boundary for end in choices):
                choices = [end for end in choices if end <= boundary]
            selected = min(choices, key=loss)
            for note in cluster:
                note["end_tick"] = selected
                note["duration_shortened"] = False
    resolve_grid_overlaps(grid["notes"])
    for note in grid["notes"]:
        note["onset_error_us"] = round(time(note["start_tick"]) - note["onset_us"])
        note["offset_error_us"] = round(time(note["end_tick"]) - note["offset_us"])
    grid["bars"] = bars_for_ticks(
        max(n["end_tick"] for n in grid["notes"]), resolution, grid["meter"], grid["pickup_eighths"]
    )


def erased_pauses(notes):
    """Do not trade clearly separated staccato attacks for a coarser resolution."""
    last_release = last_tick = erased = previous = 0
    for _, group in groupby(notes, key=lambda n: n["start_tick"]):
        chord = list(group)
        note = chord[0]
        if last_release and last_tick >= note["start_tick"]:
            silence = note["onset_us"] - last_release
            if silence >= max(25_000, 0.4 * (note["onset_us"] - previous)):
                erased += 1
        previous = note["onset_us"]
        last_release = max(last_release, max(n["offset_us"] for n in chord))
        last_tick = max(last_tick, max(n["end_tick"] for n in chord))
    return erased


def tie_load(grid):
    """Minimum tied heads in a single voice, including changes of chord membership."""
    resolution = grid["subdivision"]
    if resolution == 48:
        return 0
    width = measure_ticks(grid["meter"], resolution)
    pickup = grid["pickup_eighths"] * resolution // 8
    deltas = Counter()
    for n in grid["notes"]:
        deltas[n["start_tick"]] += 1
        deltas[n["end_tick"]] -= 1
    for edge in range(pickup or width, max(deltas), width):
        deltas.setdefault(edge, 0)
    lengths = {
        resolution * (2 ** (dots + 1) - 1) // (d * 2**dots)
        for d in (1, 2, 4, 8, 16, 32, 64)
        for dots in (0, 1, 2)
        if resolution % (d * 2**dots) == 0
    }
    minimum = [0]
    for i in range(1, width + 1):
        minimum.append(1 + min(minimum[i - length] for length in lengths if length <= i))
    heads = active = 0
    for a, b in pairwise(sorted(deltas)):
        active += deltas[a]
        heads += active * minimum[b - a]
    return (heads - len(grid["notes"])) / len(grid["notes"])


def phrase_grid(items, track, fret_count, bpm, onsets, accents, meter, pickup, *, flexible, guide):
    period = 60_000_000 / bpm
    times = [t - onsets[0] for t in onsets]
    paths = []
    for resolution in SUBDIVISIONS:
        try:
            ticks, _ = fit_attack_ticks(
                times,
                lambda t: t / period,
                lambda b: round(b * period),
                resolution=resolution,
                subdivision=resolution,
                strict=True,
            )
        except ValueError:
            continue
        paths.append((resolution, ticks, [tick * 4 * period / resolution for tick in ticks], [], 0))
    local = local_clock(times, period) if flexible else None
    if local:
        ticks, clock, deviation = local
        paths.append((16, ticks, clock, [], 2 + deviation * 65))
    triple = triplet_path(times, period)
    if triple:
        paths.append((48, *triple, 3))
    options = []
    for resolution, ticks, clock, groups, penalty in paths:
        projected = dict(zip(onsets, [round(t * 4 * period / resolution) for t in ticks], strict=True))
        signature = recording_meter(
            list(projected.values()),
            bpm,
            [dict(a, onset_us=projected[a["onset_us"]]) for a in accents if a["onset_us"] in projected],
            meter=meter,
            pickup_eighths=pickup,
        )
        if groups and signature["pickup_eighths"]:
            continue
        mapping = dict(zip(times, ticks, strict=True))
        grid = make_grid(
            items,
            track["tuning"],
            fret_count,
            track["capo"],
            bpm,
            0,
            meter=signature["meter"],
            pickup_eighths=signature["pickup_eighths"],
            subdivision=resolution,
            attack_ticks=mapping,
            triplet_ticks=groups,
        )
        if not grid["exportable"]:
            continue
        # Compare independent string releases against the grouped notation on the same attacks.
        initial = grid
        grouped = len(items) > len(times)
        for cluster_tails in [False, True] if grouped else [False]:
            grid = {**initial, "notes": [n.copy() for n in initial["notes"]], "cluster_tails": cluster_tails}
            release_ticks(grid, ticks, clock, groups, cluster_tails=cluster_tails)
            if grid["bars"] > MAX_RECORDING_BARS:
                continue
            metrics = grid_timing_metrics(grid)
            gaps = [b - a for a, b in pairwise(ticks)]
            # Reward recurring rhythmic figures, independent of pitches or fingerings.
            repeats = Counter(pairwise(gaps))
            recurrence = sum(count - 1 for count in repeats.values()) / max(1, len(gaps) - 1)
            complexity = mean(tick_complexity(t, resolution) for t in ticks) if not groups else 3
            score = (
                metrics["onset_mae_ms"]
                + 0.16 * metrics["duration_mae_ms"]
                + complexity
                + 10 * tie_load(grid)
                + min(32, 16 * erased_pauses(grid["notes"]))
                + 12 * metrics["internal_rest_count"] / len(ticks)
                + {16: 0, 32: 6, 64: 14, 48: 0}[resolution]
                + penalty
                - 5 * recurrence
                - (7 if signature["meter_source"] == "estimated" else 0)
                - guide_bonus(items, mapping, resolution / 4, guide)
            )
            grid.update(timing_metrics=metrics, grid_cost=score, local_clock=bool(penalty and not groups))
            options.append((grid, signature))
    if not options:
        raise ValueError(
            "Ритмическая сетка не вмещает все атаки. Попробуйте более короткий участок или другой BPM."
        )
    grid, signature = min(options, key=lambda v: v[0]["grid_cost"])
    grid["grid_candidates"] = [
        {
            "subdivision": g["subdivision"],
            "cost": g["grid_cost"],
            "local_clock": g["local_clock"],
            "cluster_tails": g["cluster_tails"],
            **g["timing_metrics"],
        }
        for g, _ in options
    ]
    return grid, signature
