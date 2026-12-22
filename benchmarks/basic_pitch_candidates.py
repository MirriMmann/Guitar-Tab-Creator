"""Experimental selection of independent model evidence beside classical audio."""

from benchmarks.multimodal_evaluation import ONSET_US, PITCH_SEMITONES, PredictedClip, Prediction, match


def same_pitch(a, b):
    return a.midi is not None and b.midi is not None and abs(a.midi - b.midi) <= PITCH_SEMITONES


def model_predictions(baseline, events):
    return PredictedClip(
        id=baseline.id,
        source_sha256=baseline.source_sha256,
        events=[
            Prediction(id=f"model-{index}", **{key: note[key] for key in ("onset_us", "offset_us", "midi")})
            for index, note in enumerate(events)
        ],
    )


def select_candidates(baseline, observations, attacks, model, model_events, min_midi, max_midi):
    """Compare a candidate pool and a restricted experimental selection.

    Keep DSP evidence immutable. A model event may agree, suggest an alternative
    to an ambiguous observation, or corroborate a rejected transient. Evidence
    from model-only events remains in the candidate pool for evaluation.
    """
    by_id = {observation["id"]: observation for observation in observations}
    evidence = dict(zip((note.id for note in model.events), model_events, strict=True))
    playable = [note for note in model.events if min_midi <= note.midi <= max_midi]
    classic = baseline.events
    agreement = match(classic, playable, same_pitch)
    used_classic, used_model = {i for i, _ in agreement}, {j for _, j in agreement}
    associations = {playable[j].id: {"status": "agrees", "classical_id": classic[i].id} for i, j in agreement}
    selected = list(classic)

    def supported_alternative(note, hypothesis):
        observation = by_id[note.id]
        return (
            observation.get("attack_evidence", {}).get("status") == "ambiguous"
            and not same_pitch(note, hypothesis)
            and any(abs(midi - hypothesis.midi) <= PITCH_SEMITONES for midi in observation["alternatives"])
            and evidence[hypothesis.id]["onset_activation"] >= 0.5
        )

    remaining_classic = [i for i in range(len(classic)) if i not in used_classic]
    remaining_model = [j for j in range(len(playable)) if j not in used_model]
    replacements = match(
        [classic[i] for i in remaining_classic],
        [playable[j] for j in remaining_model],
        supported_alternative,
    )
    for local_i, local_j in replacements:
        i, j = remaining_classic[local_i], remaining_model[local_j]
        note, hypothesis = classic[i], playable[j]
        selected[i] = note.model_copy(
            update={
                "midi": hypothesis.midi,
                "string": None,
                "fret": None,
                "candidates": sorted(set(note.candidates + [note.midi, hypothesis.midi])),
                "strong_fields": [],
            }
        )
        associations[hypothesis.id] = {"status": "measured_alternative", "classical_id": note.id}
        used_model.add(j)

    transients = []
    for index, attack in enumerate(attacks):
        if (
            attack.get("status") == "rejected"
            and attack.get("reason") in ("weak_change", "ambiguous_pitch_without_clear_attack")
            and attack.get("midi") is not None
            and attack.get("periodicity", 0) >= 0.8
            and attack.get("pitch_consensus", 0) >= 0.5
            and attack.get("pitch_window_coverage", 0) >= 0.45
            and all(abs(note.onset_us - attack["onset_us"]) > ONSET_US for note in classic)
        ):
            transients.append(
                Prediction(id=f"rejected-{index}", onset_us=attack["onset_us"], midi=attack["midi"])
            )
    remaining_model = [j for j in range(len(playable)) if j not in used_model]
    recoveries = match(
        transients,
        [playable[j] for j in remaining_model],
        lambda transient, hypothesis: (
            same_pitch(transient, hypothesis)
            and hypothesis.offset_us > transient.onset_us
            and evidence[hypothesis.id]["onset_activation"] >= 0.5
        ),
    )
    recovered = 0
    for i, local_j in recoveries:
        transient, j = transients[i], remaining_model[local_j]
        hypothesis = playable[j]
        if any(abs(note.onset_us - transient.onset_us) <= ONSET_US for note in selected):
            continue
        selected.append(
            transient.model_copy(update={"midi": hypothesis.midi, "offset_us": hypothesis.offset_us})
        )
        associations[hypothesis.id] = {"status": "corroborated_transient", "classical_id": transient.id}
        used_model.add(j)
        recovered += 1

    # Unrestricted pool deduplicates only agreeing events. Model conflicts and
    # unsupported extra attacks are counted as additional hypotheses, not edits.
    agreeing_model = {j for _, j in agreement}
    pool = classic + [note for j, note in enumerate(playable) if j not in agreeing_model]
    playable_ids = {note.id for note in playable}
    decisions = []
    for note in model.events:
        association = associations.get(note.id)
        if association is None:
            status = "outside_instrument" if note.id not in playable_ids else "unconfirmed"
            association = {"status": status, "classical_id": None}
        decisions.append({"model_id": note.id, **association, "model_evidence": evidence[note.id]})

    def stream(notes):
        return PredictedClip(
            id=baseline.id,
            source_sha256=baseline.source_sha256,
            events=sorted(notes, key=lambda note: (note.onset_us, note.midi, note.id)),
        )

    return (
        stream(pool),
        stream(selected),
        {
            "model_events": len(model.events),
            "outside_instrument": len(model.events) - len(playable),
            "agreeing": len(agreement),
            "ambiguous_replacements": len(replacements),
            "recovered_attacks": recovered,
            "unconfirmed": len(playable) - len(used_model),
        },
        decisions,
    )
