"""Bounded sequence alignment, tied groups, hard anchors and reviewable discrepancies."""

from collections import Counter
from itertools import pairwise
from uuid import uuid4

import numpy as np

from .audio import AudioConfig, check_cancel
from .domain import events_with_time, rational_value
from .synchronization import activity_report, anchor_candidate, tempo_report

ALIGNMENT_VERSION = "draft-alignment-2.5"


def draft_groups(state, start_us, end_us, mode):
    events = [e for e in events_with_time(state) if e["track"] == state["selected_track"]]
    by_id, groups = {}, []
    for event in events:
        root = by_id.get(event["tie_origin"])
        if root is not None:
            root["members"].append(event)
            root["offset_us"] = event["offset_us"]
            by_id[event["id"]] = root
        else:
            root = {**event, "members": [event]}
            groups.append(root)
            by_id[event["id"]] = root
    # In order mode an unanchored, rhythmically broken draft has no reliable clock.
    if mode == "rhythm" or state["anchors"] or state.get("timing"):
        groups = [g for g in groups if g["offset_us"] > start_us and g["onset_us"] < end_us]
    if any(a["beat_position"] == b["beat_position"] for a, b in pairwise(groups)):
        raise ValueError("Аудиобазовый режим рассчитан на одну мелодию; выберите моноголосный фрагмент")
    return groups


def allowed(group, observation, state, config, continuation=False):
    # Later fragments keep the first attack's anchor but cannot cross another anchor.
    beat = rational_value(group["beat_position"])
    tolerance = config.onset_tolerance_ms * 1000
    for anchor in state["anchors"]:
        position, time = rational_value(anchor["beat"]), anchor["time_us"]
        if beat < position and observation["onset_us"] >= time:
            return False
        if beat > position and observation["onset_us"] < time:
            return False
        if not continuation and beat == position and abs(observation["onset_us"] - time) > tolerance:
            return False
    if (
        not continuation
        and "time" in group["locked_fields"]
        and abs(group["onset_us"] - observation["onset_us"]) > tolerance
    ):
        return False
    if not continuation and config.alignment == "rhythm":
        duration = group["offset_us"] - group["onset_us"]
        if abs(group["onset_us"] - observation["onset_us"]) > max(150000, duration * 0.6):
            return False
    return True


def match_cost(group, observation, config):
    distance = abs(group["base_midi"] - observation["midi"])
    pitch = min(2.0, distance / 3)
    # A weak subharmonic tail must not consume a written note and shift the
    # rest of a phrase. A well supported octave correction remains possible.
    if distance >= 10 and observation["periodicity"] < 0.95:
        pitch += 2.2
    time = 0.0
    if config.alignment == "rhythm":
        duration = max(100000, group["offset_us"] - group["onset_us"])
        time = abs(group["onset_us"] - observation["onset_us"]) / duration * 0.8
    return pitch + time + (1 - observation["periodicity"]) * 0.25


def constrained_dtw(groups, observations, state, config, cancel):
    """Event DTW with a clock band, hard anchors and local slope 1/2..2."""
    n, m = len(groups), len(observations)
    if not n or not m or not 0.5 <= n / m <= 2:
        return None
    local = np.full((n, m), np.inf)
    for i, group in enumerate(groups):
        check_cancel(cancel)
        for j, observation in enumerate(observations):
            if allowed(group, observation, state, config):
                local[i, j] = match_cost(group, observation, config)
    costs = np.full((n + 1, m + 1), np.inf)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    costs[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = [costs[i - 1, j - 1]]
            choices.append(costs[i - 1, j - 2] + local[i - 1, j - 2] + 0.2 if j >= 2 else np.inf)
            choices.append(costs[i - 2, j - 1] + local[i - 2, j - 1] + 0.2 if i >= 2 else np.inf)
            operation = int(np.argmin(choices))
            costs[i, j] = choices[operation] + local[i - 1, j - 1]
            back[i, j] = operation + 1
    if not np.isfinite(costs[n, m]):
        return None
    mapping = {i: [] for i in range(n)}
    i, j = n, m
    while i and j:
        mapping[i - 1].append(j - 1)
        operation = back[i, j]
        if operation == 1:
            i, j = i - 1, j - 1
        elif operation == 2:
            mapping[i - 1].append(j - 2)
            i, j = i - 1, j - 2
        else:
            mapping[i - 2].append(j - 1)
            i, j = i - 2, j - 1
    return [(i, sorted(set(indexes))) for i, indexes in mapping.items()], float(costs[n, m])


def align_sequence(groups, observations, state, config, cancel):
    n, m = len(groups), len(observations)
    if n > 1200 or m > 2400:
        raise ValueError("Слишком много событий; уменьшите участок анализа")
    if config.alignment == "rhythm":
        dtw = constrained_dtw(groups, observations, state, config, cancel)
        if dtw is not None:
            return dtw
    costs = np.full((n + 1, m + 1), np.inf)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    costs[:, 0], costs[0, :] = (
        np.arange(n + 1) * 2.2,
        np.arange(m + 1) * (0.35 if config.alignment == "order" else 1.7),
    )
    back[1:, 0], back[0, 1:] = 2, 3
    for i, group in enumerate(groups, 1):
        check_cancel(cancel)
        for j, observation in enumerate(observations, 1):
            choices = [
                costs[i - 1, j - 1] + match_cost(group, observation, config)
                if allowed(group, observation, state, config)
                else np.inf,
                costs[i - 1, j] + 2.2,
                costs[i, j - 1] + 1.7,
            ]
            # One written note may be heard as two same-pitch fragments (decay/gap).
            if (
                j >= 2
                and abs(observations[j - 2]["midi"] - observation["midi"]) < 0.5
                and observation["onset_us"] - observations[j - 2]["offset_us"] < 120000
                and allowed(group, observations[j - 2], state, config)
                and allowed(group, observation, state, config, continuation=True)
            ):
                choices.append(costs[i - 1, j - 2] + match_cost(group, observation, config) + 0.4)
            k = int(np.argmin(choices))
            costs[i, j], back[i, j] = choices[k], k + 1
    path = []
    i = n
    # A short draft may cover only the first phrase of a longer recording.
    # Semi-global order alignment does not scatter its notes across all repeats
    # just to pay for the remaining audio. Leading evidence still has a cost.
    j = int(np.argmin(costs[n, :])) if config.alignment == "order" and n else m
    total_cost = float(costs[n, j])
    trailing = [(None, [k]) for k in range(j, m)]
    while i or j:
        operation = int(back[i, j])
        if operation == 1:
            path.append((i - 1, [j - 1]))
            i, j = i - 1, j - 1
        elif operation == 2:
            path.append((i - 1, []))
            i -= 1
        elif operation == 3:
            path.append((None, [j - 1]))
            j -= 1
        elif operation == 4:
            path.append((i - 1, [j - 2, j - 1]))
            i, j = i - 1, j - 2
        else:
            raise ValueError("Не удалось построить путь выравнивания")
    return list(reversed(path)) + trailing, total_cost


def fingerings(midi, event, state):
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    choices = []
    locks = set().union(*(set(e["locked_fields"]) for e in event["members"]))
    if "pitch" in locks:
        return []
    for string, open_midi in enumerate(track["tuning"], 1):
        fret = midi - open_midi - track["capo"]
        if not 0 <= fret <= state["fret_count"]:
            continue
        if "string" in locks and string != event["string"]:
            continue
        if "fret" in locks and fret != event["fret"]:
            continue
        choices.append({"string": string, "fret": fret, "midi": midi, "status": "requires_manual_choice"})
    return sorted(choices, key=lambda c: (c["string"] != event["string"], abs(c["fret"] - event["fret"])))


def alignment_context(state, features, config, start_us, end_us, cancel):
    observations = features["observations"]
    diagnostics = [
        d
        for d in state["score"]["diagnostics"]
        if d.get("track", state["selected_track"]) == state["selected_track"]
        and d.get("type") == "bar_duration"
    ]
    mode, fallback = config.alignment, ""
    if mode == "rhythm" and diagnostics:
        mode, fallback = (
            "order",
            "Ритм выбранной партии GP не соответствует размерам тактов; использован порядок нот",
        )
    groups = draft_groups(state, start_us, end_us, mode)
    if len(groups) > 1200 or len(observations) > 2400:
        raise ValueError("Слишком много событий; уменьшите участок анализа")
    activity = activity_report(features, start_us, end_us)
    candidate = anchor_candidate(
        state, groups[0] if groups else None, activity, start_us, end_us, config.onset_tolerance_ms * 1000
    )
    clock_offset, path_cost = 0, None
    if mode == "rhythm":
        clock_groups = groups
        if (
            candidate
            and not candidate["blocked"]
            and not state["anchors"]
            and not state.get("timing")
            and not any("time" in g["locked_fields"] for g in groups)
        ):
            clock_offset = candidate["time_us"] - groups[0]["onset_us"]
            clock_groups = [
                {**g, "onset_us": g["onset_us"] + clock_offset, "offset_us": g["offset_us"] + clock_offset}
                for g in groups
            ]
        path_cost = constrained_dtw(clock_groups, observations, state, config, cancel)
        if path_cost is None:
            mode, fallback, clock_offset = (
                "order",
                "Путь с ограничениями ритма не найден; использован порядок нот",
                0,
            )
            groups = draft_groups(state, start_us, end_us, mode)
    if path_cost is None:
        path_cost = align_sequence(
            groups, observations, state, config.model_copy(update={"alignment": mode}), cancel
        )
    path, cost = path_cost
    return (
        groups,
        path,
        cost,
        {
            **activity,
            "requested_mode": config.alignment,
            "effective_mode": mode,
            "fallback_reason": fallback,
            "provisional_clock_offset_us": clock_offset,
            "anchor_candidate": candidate,
            "tempo": tempo_report(state, groups, observations, path),
            "gp_rhythm_diagnostics": diagnostics,
            "manual_timing_events": sum(
                e["id"] in state.get("timing", {}) for g in groups for e in g["members"]
            ),
        },
    )


def compare_draft(state, features, config: AudioConfig, start_us, end_us, cancel):
    groups, path, cost, synchronization = alignment_context(state, features, config, start_us, end_us, cancel)
    observations = features["observations"]
    ambiguous_coverage = not state["anchors"] and len(observations) > max(3, len(groups) * 1.5)
    matched_deltas = [
        round(observations[js[0]]["midi"] - groups[i]["base_midi"]) for i, js in path if i is not None and js
    ]
    shift = Counter(matched_deltas).most_common(1)[0][0] if matched_deltas else 0
    global_shift = (
        abs(shift) >= 1
        and len(matched_deltas) >= 6
        and sum(d == shift for d in matched_deltas) / len(matched_deltas) >= 0.5
        and sum(d != 0 for d in matched_deltas) / len(matched_deltas) >= 0.75
    )
    used = Counter(j for _, js in path for j in js)
    shared = {j for j, count in used.items() if count > 1}
    proposals, matches, unknown = [], [], []

    def proposal(kind, group, observation, **values):
        return {
            "id": str(uuid4()),
            "kind": kind,
            "event_id": group["id"] if group else None,
            "member_ids": [e["id"] for e in group["members"]] if group else [],
            "before": {k: group[k] for k in ("base_midi", "string", "fret", "onset_us", "offset_us")}
            if group
            else None,
            "observation_ids": [observation["id"]] if observation else [],
            "time_us": observation["onset_us"] if observation else group["onset_us"],
            "status": "pending",
            **values,
        }

    candidate = synchronization["anchor_candidate"]
    if candidate:
        first = next(o for o in observations if o["id"] == candidate["observation_id"])
        proposals.append(
            proposal(
                "sync_anchor",
                groups[0],
                first,
                target_beat=candidate["beat"],
                target_onset_us=candidate["time_us"],
                pitch_status="alternatives",
                alternatives=[],
                actionable=not bool(candidate["blocked"]),
                reason=candidate["blocked"]
                or "Привязать первую ноту к первой распознанной атаке. Прослушайте: это может быть другая нота или инструмент. Сохранится только якорь; ритм GP и ручные метки сохраняются. После принятия нужен повторный анализ",
            )
        )

    for index, indexes in path:
        group = groups[index] if index is not None else None
        if group is None:
            obs = observations[indexes[0]]
            proposals.append(
                proposal(
                    "extra_audio",
                    None,
                    obs,
                    pitch_status="insufficient",
                    reason=f"Звук обнаружен (MIDI {obs['midi']:.2f}), но не сопоставлен с нотой черновика. Это не тишина; возможны хвост, повтор или пропуск в черновике. Проверьте вручную",
                    alternatives=[],
                    actionable=False,
                )
            )
            continue
        if not indexes:
            unknown.append(group["id"])
            proposals.append(
                proposal(
                    "unmatched",
                    group,
                    None,
                    pitch_status="insufficient",
                    reason="Надёжного соответствия в звуке не найдено; проверьте участок, канал и точки синхронизации",
                    alternatives=[],
                    actionable=False,
                )
            )
            continue
        obs = dict(observations[indexes[0]])
        obs["offset_us"] = observations[indexes[-1]]["offset_us"]
        observed = round(obs["midi"])
        frames = [
            f
            for f in features["frames"]
            if obs["onset_us"] <= f["time_us"] < obs["offset_us"] and f["midi"] is not None
        ]
        agreement = (
            float(
                np.mean(
                    [
                        f["harmonic_midi"] is not None and abs(f["harmonic_midi"] - obs["midi"]) < 0.6
                        for f in frames
                    ]
                )
            )
            if frames
            else 0.0
        )
        strong = (
            not ambiguous_coverage
            and not global_shift
            and (
                config.profile == "mono-clean"
                and obs["periodicity"] >= 0.97
                and obs["spread_cents"] < 18
                and obs["frames"] >= 12
                and agreement >= 0.75
            )
        )
        pitch_status = "strong_audio" if strong else "alternatives"
        expressive = bool(
            group["bend_points"] or group["slide_out"] or group["vibrato"] or obs["spread_cents"] > 45
        )
        uncertain_octave = abs(obs["midi"] - group["base_midi"]) >= 10 and agreement < 0.5
        uncertain = expressive or uncertain_octave or global_shift or bool(shared.intersection(indexes))
        matches.append(
            {
                "event_id": group["id"],
                "observation_ids": [observations[j]["id"] for j in indexes],
                "midi": obs["midi"],
                "onset_us": obs["onset_us"],
                "offset_us": obs["offset_us"],
                "pitch_status": pitch_status,
                "harmonic_agreement": agreement,
            }
        )
        if abs(obs["midi"] - group["base_midi"]) > 0.6:
            choices = fingerings(observed, group, state)
            proposals.append(
                proposal(
                    "pitch",
                    group,
                    obs,
                    target_midi=observed,
                    observed_midi=obs["midi"],
                    pitch_status="insufficient" if uncertain else pitch_status,
                    fingering_status="unconfirmed",
                    reason=(
                        "Возможен bend/slide/vibrato: звучащая высота не доказывает базовый лад"
                        if expressive
                        else "Общее расхождение высоты: возможна ошибка распознавания; проверьте запись, строй и настройки замедления перед исправлением нот"
                        if global_shift
                        else "Неоднозначная октава или соответствие нескольких нот одному звуку; проверьте запись вручную"
                        if uncertain
                        else f"Устойчивая высота в звуке MIDI {obs['midi']:.2f}; в черновике {group['base_midi']}. Аппликатура по аудио не подтверждена"
                    ),
                    alternatives=choices,
                    pitch_alternatives=obs["alternatives"],
                    actionable=bool(choices) and not uncertain,
                    blocked_by_locks=not bool(choices),
                    evidence={
                        "periodicity": obs["periodicity"],
                        "spread_cents": obs["spread_cents"],
                        "harmonic_agreement": agreement,
                        "frames": obs["frames"],
                    },
                )
            )
        anchored = any(
            rational_value(a["beat"]) == rational_value(group["beat_position"]) for a in state["anchors"]
        )
        if (
            abs(obs["onset_us"] - group["onset_us"]) > config.onset_tolerance_ms * 1000
            and not anchored
            and not any("time" in e["locked_fields"] for e in group["members"])
        ):
            proposals.append(
                proposal(
                    "timing",
                    group,
                    obs,
                    target_onset_us=obs["onset_us"],
                    target_offset_us=max(obs["onset_us"] + 1000, obs["offset_us"]),
                    pitch_status="alternatives",
                    reason="Атака записи отличается от времени черновика. Принятие меняет метки записи, нотный ритм GP остаётся отдельным",
                    alternatives=[],
                    actionable=not global_shift and not bool(shared.intersection(indexes)),
                )
            )
    return {
        "proposals": sorted(proposals, key=lambda p: p["time_us"]),
        "matches": matches,
        "alignment": {
            "algorithm": ALIGNMENT_VERSION,
            "mode": synchronization["effective_mode"],
            "requested_mode": config.alignment,
            "cost": cost,
            "matched": len(matches),
            "unmatched": len(unknown),
            "observations": len(observations),
            "draft_groups": len(groups),
            "hard_anchors": state["anchors"],
            "constraints": "ordered match/insertion/deletion; same-pitch observation merge; folded tied chains",
            "synchronization": synchronization,
        },
        "warnings": (
            [
                f"Многие сопоставленные ноты смещены на {shift:+d} полутона. Возможна ошибка распознавания: проверьте запись и параметры инструмента; исправления высоты заблокированы"
            ]
            if global_shift
            else []
        )
        + ([synchronization["fallback_reason"]] if synchronization["fallback_reason"] else [])
        + (
            [
                "В записи значительно больше атак, чем в черновике. Без якорей возможны повторы: сопоставлен локальный фрагмент, остальные события требуют проверки"
            ]
            if ambiguous_coverage
            else []
        )
        + (
            [
                "Ритм черновика не соответствует размерам: исправления высоты допустимы, GP-экспорт требует отдельного восстановления тактов"
            ]
            if synchronization["gp_rhythm_diagnostics"]
            else []
        ),
    }
