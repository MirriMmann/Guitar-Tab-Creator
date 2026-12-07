"""Rule-based continuous-pitch measurements; hypotheses always need manual review."""

from uuid import uuid4

import numpy as np
from scipy import signal

from .alignment import draft_groups
from .audio import check_cancel

ALGORITHM = "pitch-techniques-5.1"


def measure_curve(frames, base_midi):
    usable = [f for f in frames if f.get("midi") is not None and f.get("periodicity", 0) >= 0.9]
    if len(usable) < 18 or len(usable) / max(1, len(frames)) < 0.8:
        return None
    times = np.array([f["time_us"] for f in usable], dtype=float)
    if times[-1] - times[0] < 180000 or np.max(np.diff(times)) > 65000:
        return None
    cents = (np.array([f["midi"] for f in usable]) - base_midi) * 100
    if np.max(np.abs(np.diff(cents))) > 85 or np.max(np.abs(cents)) > 450:
        return None
    smoothed = signal.medfilt(cents, 3)
    edge = max(3, len(cents) // 8)
    beginning, ending = float(np.median(smoothed[:edge])), float(np.median(smoothed[-edge:]))
    low, high = np.quantile(smoothed, [0.1, 0.9])
    peak = int(np.argmax(smoothed))
    rise = float(high - beginning)
    duration = (times[-1] - times[0]) / 1e6
    kind, frequency, depth = None, None, None
    # A stable base, upward motion and a plateau/return distinguish the bend
    # control from a plain sloping pitch or an isolated wrong note.
    if abs(beginning) <= 35 and 65 <= rise <= 350 and peak >= edge:
        rising = np.diff(smoothed[: peak + 1])
        plateau = (smoothed >= high - 15) & (np.abs(np.gradient(smoothed)) < 1.5)
        if np.mean(rising >= -5) >= 0.8 and np.sum(plateau) >= 8:
            kind = "bend_release" if abs(ending - beginning) < 40 and peak < len(cents) - edge else "bend"
            depth = float(high)
    centered = signal.detrend(smoothed)
    step = float(np.median(np.diff(times))) / 1e6
    frequencies = np.fft.rfftfreq(len(centered), step)
    power = np.abs(np.fft.rfft(centered)) ** 2
    band = (frequencies >= 3.5) & (frequencies <= 9)
    if band.any() and power.sum() > 0:
        index = np.flatnonzero(band)[np.argmax(power[band])]
        frequency = float(frequencies[index])
        cycles = signal.find_peaks(centered, prominence=15, distance=max(1, int(0.07 / step)))[0]
        if (
            kind is None
            and duration * frequency >= 3
            and len(cycles) >= 3
            and 25 <= high - low <= 220
            and power[band].sum() / power.sum() >= 0.6
            and abs(beginning - ending) < 70
        ):
            kind, depth = "vibrato", float((high - low) / 2)
    if kind is None and 130 <= abs(ending - beginning) <= 1200 and duration <= 1.2:
        direction = np.sign(ending - beginning)
        if np.mean(np.diff(smoothed) * direction >= -5) >= 0.85:
            kind, depth = "slide", float(ending - beginning)
    # The full sampled curve is retained independently of any GP simplification.
    return {
        "kind": kind,
        "curve": [{"time_us": int(t), "cents": round(float(c), 3)} for t, c in zip(times, cents)],
        "base_midi": base_midi,
        "beginning_cents": beginning,
        "ending_cents": ending,
        "depth_cents": depth,
        "frequency_hz": frequency if kind == "vibrato" else None,
        "duration_us": int(times[-1] - times[0]),
        "coverage": len(usable) / len(frames),
    }


def notation_options(measurement):
    kind = measurement["kind"]
    choices = [{"id": "measurement", "label": "Сохранить измерение в проекте", "patch": {}}]
    if kind in ("bend", "bend_release"):
        target = round(measurement["depth_cents"] / 50) * 50
        points = (
            [
                {"position": 0.0, "cents": 0.0},
                {"position": 0.5, "cents": float(target)},
                {"position": 1.0, "cents": 0.0},
            ]
            if kind == "bend_release"
            else [{"position": 0.0, "cents": 0.0}, {"position": 1.0, "cents": float(target)}]
        )
        start = measurement["curve"][0]["time_us"]
        p = np.array([(v["time_us"] - start) / measurement["duration_us"] for v in measurement["curve"]])
        approximate = np.interp(p, [v["position"] for v in points], [v["cents"] for v in points])
        error = float(np.max(np.abs(approximate - [v["cents"] for v in measurement["curve"]])))
        choices.append(
            {
                "id": "notation",
                "label": f"Бенд GP {target} центов; макс. отличие кривой {error:.0f} ц",
                "patch": {"bend_points": points},
                "rounding_error_cents": target - measurement["depth_cents"],
                "curve_max_error_cents": error,
            }
        )
    elif kind == "vibrato":
        choices.append(
            {
                "id": "notation",
                "label": "Вибрато GP (частота и глубина сохраняются отдельно)",
                "patch": {"vibrato": 1},
            }
        )
    elif kind == "slide":
        choices += [
            {
                "id": "shift",
                "label": "Shift slide на следующую ноту той же струны",
                "patch": {"slide_out": 1},
            },
            {
                "id": "legato",
                "label": "Legato slide на следующую ноту той же струны",
                "patch": {"slide_out": 2},
            },
        ]
    return choices


def analyze_techniques(state, features, comparison, config, start_us, end_us, cancel):
    groups = draft_groups(state, start_us, end_us, config.alignment)
    matches = {m["event_id"]: m for m in comparison["matches"]}
    measurements, proposals = [], []
    global_conflict = any("Многие сопоставленные" in w for w in comparison["warnings"])
    for i, group in enumerate(groups):
        check_cancel(cancel)
        match = matches.get(group["id"])
        if not match:
            continue
        clock_known = bool(state["anchors"] or config.alignment == "rhythm") or all(
            m["id"] in state["timing"] for m in group["members"]
        )
        # With a known clock include the whole written event, since an upward
        # bend can have several segmented audio observations. Otherwise use the
        # matched sound only and explicitly report that limitation.
        start = max(start_us, group["onset_us"] if clock_known else match["onset_us"])
        end = min(end_us, group["offset_us"] if clock_known else match["offset_us"])
        frames = [f for f in features["frames"] if start <= f["time_us"] < end]
        measurement = measure_curve(frames, group["base_midi"])
        if measurement is None or measurement["kind"] is None:
            continue
        measurement.update(
            event_id=group["id"],
            start_us=start,
            end_us=end,
            window_source="score_clock" if clock_known else "matched_sound",
        )
        measurements.append(measurement)
        choices = notation_options(measurement)
        if len(group["members"]) > 1:
            # A curve measured over the whole tie cannot be attached only to
            # its first written duration without changing its time scale.
            choices = choices[:1]
        target = groups[i + 1] if i + 1 < len(groups) else None
        if measurement["kind"] == "slide" and (
            target is None
            or target["string"] != group["string"]
            or abs(measurement["ending_cents"] - (target["base_midi"] - group["base_midi"]) * 100) > 60
        ):
            choices = choices[:1]
        proposals.append(
            {
                "id": str(uuid4()),
                "kind": "technique",
                "technique": measurement["kind"],
                "event_id": group["id"],
                "member_ids": [m["id"] for m in group["members"]],
                "before": {
                    k: group[k]
                    for k in ("base_midi", "string", "fret", "bend_points", "slide_out", "vibrato")
                },
                "time_us": start,
                "status": "pending",
                "pitch_status": "alternatives",
                "technique_status": "requires_manual_confirmation",
                "measurement": measurement,
                "technique_choices": choices,
                "alternatives": [],
                "actionable": not global_conflict
                and not any("technique" in m["locked_fields"] for m in group["members"]),
                "reason": "Непрерывная высота даёт кандидата техники; контакт/боковое движение струны не подтверждены. Выберите измерение либо нотное обозначение вручную",
            }
        )
    return {
        "algorithm": ALGORITHM,
        "measurements": measurements,
        "warnings": [
            "Кандидаты техник по звуку не доказывают способ исполнения. При неверном ритме поставьте якоря или ручные времена; иначе окно ограничено сопоставленным звуком"
        ],
        "proposals": proposals,
    }
