"""Bounded sequence alignment, tied groups, hard anchors and reviewable discrepancies."""

from collections import Counter
from itertools import pairwise
from uuid import uuid4

import numpy as np

from .audio import AudioConfig, check_cancel
from .domain import events_with_time, rational_value
from .note_gaps import gap_evidence, independent_attack, solid_positions
from .pitch_review import fingering_candidates, pitch_hypotheses, review_choices
from .synchronization import activity_report, anchor_candidate, phrase_anchors, tempo_report

ALIGNMENT_VERSION = "draft-alignment-7.0"


def draft_groups(state, start_us, end_us, mode, *, allow_polyphonic=False):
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
    if not allow_polyphonic and any(a["beat_position"] == b["beat_position"] for a, b in pairwise(groups)):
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


def match_cost(group, observation, config, *, probe_gaps=False):
    distance = abs(group["base_midi"] - observation["midi"])
    pitch = min(2.0, distance / 3)
    if probe_gaps and abs(distance - 12) < 0.6 and observation["periodicity"] >= 0.95:
        # Allow a clean octave disagreement in the alternative path. Comparing
        # neighboring clear matches still decides whether to use that path.
        pitch = 1.0
    # A weak subharmonic tail must not consume a written note and shift the
    # rest of a phrase. A well supported octave correction remains possible.
    if distance >= 10 and observation["periodicity"] < 0.95:
        pitch += 2.2
    time = 0.0
    if config.alignment == "rhythm":
        duration = max(100000, group["offset_us"] - group["onset_us"])
        time = abs(group["onset_us"] - observation["onset_us"]) / duration * 0.8
    return pitch + time + (1 - observation["periodicity"]) * 0.25


def reattack(previous, observation):
    return independent_attack(observation) and observation["onset_us"] > previous["onset_us"]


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
    merges = [False, False, *(not reattack(a, b) for a, b in pairwise(observations))]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = [costs[i - 1, j - 1]]
            choices.append(costs[i - 1, j - 2] + local[i - 1, j - 2] + 0.2 if merges[j] else np.inf)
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


def align_sequence(groups, observations, state, config, cancel, *, probe_gaps=False):
    n, m = len(groups), len(observations)
    if n > 1200 or m > 2400:
        raise ValueError("Слишком много событий; уменьшите участок анализа")
    costs = np.full((n + 1, m + 1), np.inf)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    costs[:, 0], costs[0, :] = (
        np.arange(n + 1) * 2.2,
        np.arange(m + 1) * (0.35 if config.alignment == "order" else 1.7),
    )
    back[1:, 0], back[0, 1:] = 2, 3
    merges = [
        False,
        False,
        *(
            abs(a["midi"] - b["midi"]) < 0.5
            and b["onset_us"] - a["offset_us"] < 120_000
            and not reattack(a, b)
            for a, b in pairwise(observations)
        ),
    ]
    # A short, measured repeat is cheaper to leave for review than to
    # shift the following draft note onto it and cut off the phrase.
    extras = [1.7]
    for a, b in pairwise(observations):
        if probe_gaps:
            extras.append(0.25 if reattack(a, b) else 0.6)
        elif (
            config.alignment == "order"
            and abs(a["midi"] - b["midi"]) < 0.5
            and b["onset_us"] - a["onset_us"] <= 300_000
            and reattack(a, b)
        ):
            extras.append(0.5)
        else:
            extras.append(1.7)
    for i, group in enumerate(groups, 1):
        check_cancel(cancel)
        for j, observation in enumerate(observations, 1):
            choices = [
                costs[i - 1, j - 1] + match_cost(group, observation, config, probe_gaps=probe_gaps)
                if allowed(group, observation, state, config)
                else np.inf,
                costs[i - 1, j] + 2.2,
                costs[i, j - 1] + extras[j - 1],
            ]
            # One written note may be heard as two same-pitch fragments (decay/gap).
            if (
                merges[j]
                and allowed(group, observations[j - 2], state, config)
                and allowed(group, observation, state, config, continuation=True)
            ):
                choices.append(
                    costs[i - 1, j - 2] + match_cost(group, observation, config, probe_gaps=probe_gaps) + 0.4
                )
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


def supported_gap_path(groups, observations, path_cost, state, config, cancel):
    path, _ = path_cost
    if (
        len(observations) <= len(groups)
        or (not state["anchors"] and len(observations) > max(3, len(groups) * 1.5))
        or not any(
            0.6 < abs(groups[i]["base_midi"] - observations[js[0]]["midi"]) <= 3.5
            for i, js in path
            if i is not None and js
        )
    ):
        return path_cost
    candidate = align_sequence(groups, observations, state, config, cancel, probe_gaps=True)
    proposed = candidate[0]
    original_pairs = {(path[p][0], path[p][1][0]) for p in solid_positions(path, groups, observations)}
    anchors = solid_positions(proposed, groups, observations)
    proposed_pairs = {(proposed[p][0], proposed[p][1][0]) for p in anchors}
    lost = len(original_pairs - proposed_pairs)
    if lost > 2 or len(proposed_pairs) < len(original_pairs) + 1 + lost:
        return path_cost
    for left, right in pairwise(sorted(anchors)):
        between = proposed[left + 1 : right]
        if all(i is None for i, _ in between) and any(
            independent_attack(observations[js[0]]) for _, js in between
        ):
            return candidate
    return path_cost


def fingerings(midi, event, state):
    return [c for c in fingering_candidates(midi, event, state) if not c["blocked_reasons"]]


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
        if (
            path_cost is None
            or len(clock_groups) != len(observations)
            or any(len(indexes) != 1 for _, indexes in path_cost[0])
        ):
            edited = align_sequence(clock_groups, observations, state, config, cancel)
            # Prefer explicit gaps when the clock and clear matches support
            # them over an enforced merge or one sound shared by two notes.
            exact = len(solid_positions(edited[0], clock_groups, observations))
            baseline = (
                len(solid_positions(path_cost[0], clock_groups, observations)) if path_cost is not None else 0
            )
            if (
                exact >= max(2, baseline)
                and exact * 2 >= min(len(clock_groups), len(observations))
                and (path_cost is None or edited[1] + 0.25 < path_cost[1])
            ):
                path_cost = edited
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
    if mode == "order":
        path_cost = supported_gap_path(
            groups, observations, path_cost, state, config.model_copy(update={"alignment": mode}), cancel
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


def chord_comparison(state, features, model_audio, config, start_us, end_us, cancel):
    """Associate chord attacks in order, with GP pitch sets as a soft prior."""
    from .model_audio import chord_observations

    groups = draft_groups(state, start_us, end_us, config.alignment, allow_polyphonic=True)
    track = next(t for t in state["score"]["tracks"] if t["index"] == state["selected_track"])
    audio = chord_observations(features, model_audio, track, state["fret_count"]) if model_audio else []
    written = []
    for group in groups:
        if written and written[-1][0]["beat_position"] == group["beat_position"]:
            written[-1].append(group)
        else:
            written.append([group])
    heard = []
    for note in audio:
        if heard and heard[-1][0]["attack_group"] == note["attack_group"]:
            heard[-1].append(note)
        else:
            heard.append([note])
    n, m = len(written), len(heard)
    if n > 1200 or m > 1200:
        raise ValueError("Слишком много аккордовых атак; уменьшите участок")
    costs = np.zeros((n + 1, m + 1))
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    costs[:, 0] = np.arange(n + 1) * 0.8
    costs[0, :] = np.arange(m + 1) * 0.8
    back[1:, 0] = 1
    back[0, 1:] = 2
    for i, chord in enumerate(written, 1):
        check_cancel(cancel)
        expected = {g["base_midi"] for g in chord}
        for j, observed in enumerate(heard, 1):
            measured = {o["midi"] for o in observed if o["model_evidence"]["confidence"] == "strong"}
            if not measured:
                measured = {o["midi"] for o in observed}
            similarity = len(expected & measured) / max(1, len(expected | measured))
            choices = (
                costs[i - 1, j - 1] + (1 - similarity) * 1.6,
                costs[i - 1, j] + 0.8,
                costs[i, j - 1] + 0.8,
            )
            operation = int(np.argmin(choices))
            costs[i, j], back[i, j] = choices[operation], operation
    priors = {}
    measured_priors = {}
    locked_attacks = []
    classical = {g["id"]: g["classical_id"] for g in model_audio["attacks"]} if model_audio else {}
    measured = {o["id"]: round(o["midi"]) for o in features["observations"]}
    i, j = n, m
    matched = 0
    while i or j:
        operation = back[i, j]
        if operation == 0:
            expected = written[i - 1]
            # A mixed draft can use the measured solo path at this attack.
            # Carry the GP prior only for an identical measured pitch.
            attack_id = heard[j - 1][0]["attack_group"]
            if any(m.get("locked_fields") for g in expected for m in g["members"]):
                locked_attacks.append(attack_id)
            identity = classical.get(attack_id)
            for g in expected:
                if measured.get(identity) == g["base_midi"]:
                    measured_priors[identity] = g["id"]
                    break
            available = {g["id"]: g for g in expected}
            for observed in heard[j - 1]:
                match = next((g for g in available.values() if g["base_midi"] == observed["midi"]), None)
                if match is not None:
                    priors[observed["id"]] = match["id"]
                    available.pop(match["id"])
                    matched += 1
            i -= 1
            j -= 1
        elif operation == 1:
            i -= 1
        else:
            j -= 1
    return {
        "proposals": [],
        "matches": [],
        "polyphonic_priors": priors,
        "measured_priors": measured_priors,
        "locked_attacks": locked_attacks,
        "all_chords": bool(written) and all(len(chord) > 1 for chord in written),
        "alignment": {
            "algorithm": "chord-order-9.1",
            "mode": config.alignment,
            "requested_mode": config.alignment,
            "cost": float(costs[n, m]),
            "matched": matched,
            "unmatched": len(groups) - matched,
            "observations": len(audio),
            "draft_groups": len(groups),
            "hard_anchors": state["anchors"],
        },
        "warnings": [
            "Аккордовые атаки сопоставлены по измеренным высотам и порядку. Проверьте распознанную партию."
        ],
    }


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
    gaps = gap_evidence(
        state,
        groups,
        observations,
        path,
        synchronization,
        start_us,
        end_us,
        global_shift,
    )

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

    anchors = (
        phrase_anchors(state, groups, observations, path, start_us, end_us)
        if config.profile == "mono-clean" and not global_shift
        else []
    )
    if anchors:
        proposals.append(
            proposal(
                "sync_map",
                groups[0],
                None,
                time_us=anchors[0]["time_us"],
                target_anchors=anchors,
                pitch_status="alternatives",
                alternatives=[],
                actionable=True,
                reason="Точки начала и продолжения фразы получены из сопоставленных атак. Проверьте начало и конец записи перед сохранением.",
            )
        )

    for position, (index, indexes) in enumerate(path):
        group = groups[index] if index is not None else None
        if position in gaps:
            evidence, choices, reason = gaps[position]
            obs = observations[indexes[0]] if group is None else None
            if group is not None:
                unknown.append(group["id"])
            item = proposal(
                "extra_audio" if group is None else "unmatched",
                group,
                obs,
                pitch_status="insufficient",
                reason=reason,
                alternatives=choices,
                actionable=False,
                gap=evidence,
            )
            if "start_us" in evidence:
                item["time_us"] = evidence["start_us"]
            proposals.append(item)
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
        uncertain_attack = obs.get("attack_evidence", {}).get("status") == "ambiguous"
        strong = (
            not uncertain_attack
            and not ambiguous_coverage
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
        uncertain = (
            uncertain_attack
            or expressive
            or uncertain_octave
            or global_shift
            or bool(shared.intersection(indexes))
        )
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
            hypotheses = pitch_hypotheses(obs, frames, group, state)
            choices = review_choices(
                hypotheses, uncertain, expressive or global_shift or bool(shared.intersection(indexes))
            )
            primary_choices = [c for c in choices if c["midi"] == observed]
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
                        else "Высота короткой или неоднозначной атаки требует проверки"
                        if uncertain_attack
                        else "Неоднозначная октава или соответствие нескольких нот одному звуку; проверьте запись вручную"
                        if uncertain
                        else f"Устойчивая высота в звуке MIDI {obs['midi']:.2f}; в черновике {group['base_midi']}. Аппликатура по аудио не подтверждена"
                    ),
                    alternatives=choices,
                    pitch_hypotheses=hypotheses,
                    pitch_alternatives=obs["alternatives"],
                    actionable=bool(primary_choices) and not uncertain,
                    manual_reviewable=bool(choices),
                    blocked_by_locks=any(c["blocked_reasons"] for h in hypotheses for c in h["fingerings"]),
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
                f"Многие ноты смещены относительно GP. Частый сдвиг в полутонах — {shift:+d}. Проверьте строй, каподастр и скорость записи. Строй не изменён. Исправления высоты заблокированы"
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
