"""Draft-free candidates from measured observations; never an editable score."""

from math import isfinite


def _integer(value, lower, upper):
    return type(value) is int and lower <= value <= upper


def _number(value, lower, upper):
    return type(value) in (int, float) and isfinite(value) and lower <= value <= upper


def candidates(observations, tuning, fret_count, capo):
    """Return one review item per observation, with no chosen fingering."""
    if (
        not isinstance(tuning, (tuple, list)) or not 4 <= len(tuning) <= 6
        or any(not _integer(p, 0, 127) for p in tuning)
        or not _integer(fret_count, 1, 36) or not _integer(capo, 0, fret_count)
        or not isinstance(observations, list) or len(observations) > 2400
    ):
        raise ValueError("invalid instrument or observation count")
    result, seen = [], set()
    for row in observations:
        identifier = row["id"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("invalid or repeated observation identity")
        seen.add(identifier)
        midi, onset, offset = row["midi"], row["onset_us"], row["offset_us"]
        periodicity, spread, frames = row["periodicity"], row["spread_cents"], row["frames"]
        alternatives = row["alternatives"]
        if (
            not _number(midi, 0, 127) or not _integer(onset, 0, 600_000_000)
            or not _integer(offset, onset + 1, 600_000_000)
            or not _number(periodicity, 0, 1) or not _number(spread, 0, 12700)
            or not _integer(frames, 1, 100000)
            or not isinstance(alternatives, list) or len(alternatives) > 3
            or any(not _integer(a, 0, 127) for a in alternatives)
        ):
            raise ValueError(f"invalid observation evidence: {identifier}, onset={onset}, offset={offset}, "
                             f"midi={midi}, periodicity={periodicity}, spread={spread}, frames={frames}, "
                             f"alternatives={alternatives}")
        rounded = round(midi)
        fingerings = [
            {"string": string, "fret": rounded - open_midi - capo}
            for string, open_midi in enumerate(tuning, 1)
            if capo <= rounded - open_midi <= fret_count
        ]
        priority = (
            "unplayable" if not fingerings else
            "ordinary" if periodicity >= 0.97 and spread < 18 and frames >= 12 else
            "uncertain"
        )
        result.append({
            "source_id": identifier, "measured_midi": midi,
            "midi": rounded if fingerings else None,
            "onset_us": onset, "offset_us": offset,
            "periodicity": periodicity, "spread_cents": spread, "frames": frames,
            "measured_alternatives": sorted(set(alternatives) - {rounded}),
            "fingerings": fingerings, "selected_fingering": None, "review_priority": priority,
        })
    return result
