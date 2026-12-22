"""Evidence for structural discrepancies in a monophonic draft."""

from collections import Counter
from itertools import pairwise

from .pitch_review import fingering_candidates


def independent_attack(observation):
    evidence = observation.get("attack_evidence")
    if evidence is not None:
        return evidence["status"] == "supported"
    # Saved analyses and the mixed-audio path predate the attack detector.
    return (
        observation.get("onset_strength", 0) >= 0.75
        and observation.get("frames", 0) >= 8
        and observation["periodicity"] >= 0.9
        and observation.get("spread_cents", 100) <= 30
        and observation["offset_us"] - observation["onset_us"] >= 65_000
    )


def clear_match(group, observation):
    return observation["periodicity"] >= 0.9 and abs(group["base_midi"] - observation["midi"]) <= 0.6


def solid_positions(path, groups, observations):
    used = Counter(j for _, indexes in path for j in indexes)
    return {
        position
        for position, (i, indexes) in enumerate(path)
        if i is not None
        and len(indexes) == 1
        and used[indexes[0]] == 1
        and clear_match(groups[i], observations[indexes[0]])
    }


def local_window(group, left_group, right_group, left_audio, right_audio):
    written = right_group["onset_us"] - left_group["onset_us"]
    heard = right_audio["onset_us"] - left_audio["onset_us"]
    if written <= 0 or not 0.5 <= heard / written <= 2:
        return None
    scale = heard / written
    origin = left_audio["onset_us"] - left_group["onset_us"] * scale
    onset = round(origin + group["onset_us"] * scale)
    offset = min(right_audio["onset_us"], round(origin + group["offset_us"] * scale))
    return onset, offset


def audio_gap(state, observation, left_group, previous, following, context):
    start, end = observation["onset_us"], observation["offset_us"]
    evidence = {
        "status": "uncertain_audio",
        "start_us": start,
        "end_us": end,
        "midi": observation["midi"],
        "onset_strength": observation.get("onset_strength"),
    }
    if context == "outside":
        evidence["status"] = "outside_alignment"
        return evidence, [], "Этот звук вне участка, уверенно сопоставленного с черновиком."
    if not independent_attack(observation):
        return evidence, [], "Самостоятельная атака не установлена. Возможны хвост, переход высоты или шум."
    if context != "bounded":
        evidence["status"] = "ambiguous_gap"
        return (
            evidence,
            [],
            "Есть отдельная атака. По соседним нотам пока нельзя отличить пропуск в черновике от ошибки сопоставления.",
        )
    choices = fingering_candidates(round(observation["midi"]), {**left_group, "members": []}, state)
    if not choices:
        return evidence, [], "Есть отдельная атака. Её высота вне диапазона выбранного инструмента."
    evidence["status"] = "possible_missing_draft"
    if any(
        neighbor is not None and abs(neighbor["midi"] - observation["midi"]) <= 0.6
        for neighbor in (previous, following)
    ):
        return (
            evidence,
            choices,
            "Слышен отдельный повтор высоты. Проверьте обе атаки и число повторов в черновике.",
        )
    return (
        evidence,
        choices,
        "Между двумя совпавшими нотами слышна отдельная атака. Проверьте, пропущена ли нота в черновике.",
    )


def draft_gap(group, left, right, context, quiet, start_us, end_us):
    evidence = {"status": "uncertain_draft"}
    if context != "bounded" or left is None or right is None:
        return evidence, "Атаку черновика не удалось сопоставить. Проверьте соседние ноты и синхронизацию."
    window = local_window(group, left[0], right[0], left[1], right[1])
    if window is None:
        return evidence, "Локальный темп не позволяет надёжно оценить время этой ноты."
    onset, offset = window
    if not start_us <= onset < offset <= end_us:
        return evidence, "Ожидаемая нота лежит за границей проверенного участка."
    evidence.update(start_us=onset, end_us=offset)
    probe_end = min(offset, onset + 140_000)
    if probe_end - onset < 90_000 or not any(
        q["start_us"] <= onset - 25_000 and q["end_us"] >= probe_end for q in quiet
    ):
        return (
            evidence,
            "Между соседними нотами нет подтверждённой паузы у ожидаемой атаки. Возможен слабый звук или ошибка высоты.",
        )
    if any(member["locked_fields"] for member in group["members"]):
        evidence["status"] = "protected_draft"
        return evidence, "У ожидаемой атаки тихий участок. В группе есть закреплённые поля."
    evidence["status"] = "possible_extra_draft"
    return (
        evidence,
        "Между совпавшими нотами у ожидаемой атаки тихий участок. Проверьте, должна ли здесь быть пауза.",
    )


def gap_evidence(state, groups, observations, path, synchronization, start_us, end_us, unreliable):
    solid = solid_positions(path, groups, observations)
    matched = [position for position, (i, js) in enumerate(path) if i is not None and js]
    result = {}
    for left, right in pairwise([-1, *matched, len(path)]):
        between = path[left + 1 : right]
        if not between:
            continue
        kinds = {i is None for i, _ in between}
        context = (
            "outside"
            if left == -1 or right == len(path)
            else "bounded"
            if left in solid and right in solid and len(kinds) == 1 and not unreliable
            else "ambiguous"
        )
        left_pair = (groups[path[left][0]], observations[path[left][1][0]]) if left >= 0 else None
        right_pair = (groups[path[right][0]], observations[path[right][1][0]]) if right < len(path) else None
        for position, (i, indexes) in enumerate(between, left + 1):
            if i is None:
                j = indexes[0]
                evidence, choices, reason = audio_gap(
                    state,
                    observations[j],
                    left_pair[0] if left_pair else None,
                    observations[j - 1] if j else None,
                    observations[j + 1] if j + 1 < len(observations) else None,
                    context,
                )
            else:
                evidence, reason = draft_gap(
                    groups[i],
                    left_pair,
                    right_pair,
                    context if len(between) == 1 else "ambiguous",
                    synchronization["quiet_intervals"],
                    start_us,
                    end_us,
                )
                choices = []
            if context == "bounded":
                evidence["between_event_ids"] = [left_pair[0]["id"], right_pair[0]["id"]]
            result[position] = evidence, choices, reason
    return result
