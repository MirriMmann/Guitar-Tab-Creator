# A6 — durable progressive transcription evidence (design / not implemented)

Base A5 7b4d8c412c3e6539b8bc744f1fe3bfdf7c5018ce.
Observed A5 evaluation 49008944444: 24/24 GP exports, 1177/1615
reference attacks matched, 1634 predictions, precision .720318,
delivered recall .728793, F1 .724531, retention .947796.
90 excluded observations: 75 attack collisions, 15 unplayable pitches.
Relative gate passed, absolute A3 precision gate did not. The corpus
is reused GuitarSet, supplied filename BPM; no new accuracy claim.
A5 Workstation 49008944349 failed one UI test. Stabilization is a
separate branch fix/audio-review-revision-sync; do not integrate A6
into the application until that regression and full CI are resolved.

## Product intent

A musician starts from recording, gets an explicitly provisional
playable score, and can revisit unresolved observations without
repeating analysis or losing evidence. A GP alone is not a complete
transcription record. Do not equate unrecognized sound with silence,
excluded observation with a proven omitted note, or retention with recall.

## First research slice A6a

Create a versioned, deterministic, bounded JSON ledger, bound to the
exact WAV bytes and round-trip-verified provisional GP bytes by SHA-256.
It is a read-only derivation of the server-owned A5 result, not another
editable score or new inference algorithm. Record recognizer identity,
BPM, tuning, capo, fret count, origin, subdivision, exact observation
identities and evidence, retained grid links and explicit exclusions
including competing retained ID where applicable. The GP digest
identifies the initial draft, not all later edited exports.

Validate a complete disjoint partition of all observation IDs:
each ID unique, every retained ID represented once in the grid, every
excluded ID represented once with matching original evidence, no
dangling competitor IDs, no implicit omissions. Collision competitors
must be retained and share the relevant fine-grid tick. Unplayable and
outside-grid exclusions have no competitor. Keep unknown values explicit.
Reject nonfinite floats, wrong schema, unsupported reason, malformed
types, duplicate JSON keys, oversized input and inconsistent hashes.
Enforce bounds derived from current audio duration and GP/grid limits;
document and test concrete byte/row limits before implementation.
Canonical serialization uses stable keys/array order and UTF-8; never
treat a matching hash as authentication. No filesystem paths, credentials,
raw audio, Base64 GP duplication or network operations inside ledger.

A6a is a pure serialization/validation spike: caller supplies original
bytes and derived data, receives validated bytes; no project creation,
write API, new dependency, UI, or authority to apply a proposal.
No ledger for failed/empty GP generation. Roundtrip through existing
render_gp semantic gate; do not use ledger claims instead of that gate.
Retain all prior A5 behavior. Unknown or corrupt evidence must not
appear as confirmed. Any intentional coverage limitation is explicit.

## Persistence slice A6b (after A6a)

Trace existing Projects.create, backup/restore/export/history and
media attachment boundaries. Choose server-owned storage and bind
ledger to original project identity and original recording hash;
do not trust browser-submitted analysis data. Keep score the sole
editable source of truth. Publication must be an explicit action.
Avoid extending two-step A2 import into an untracked third write:
define failure/recovery contract so a visible provisional project
cannot silently lose its ledger. If audio attach fails, preserve draft
and show recovery status; no silent retry, deletion or false success.
Validate reopen, backup/restore, interrupted creation, and evidence
unavailable state. No external upload, and no changes to upstream
without review. Revisit mapping from initial GP to current note IDs;
do not guess mapping after edits. A7 is explicitly out of scope.

## Predeclared verification

- RED first: strict malformed/duplicate/unknown/dangling data,
  omitted or duplicated observation, changed competitor, wrong audio
  or GP digest, rejected empty/failed grid, nonfinite and over-limit
  payloads. Independent fixture expectations, not a mirrored builder.
- Deterministic bytes for equivalent input order; encode/decode
  preserves original evidence and retained/excluded identity partition.
  Inputs unchanged. Real render_gp/import_gp checks for valid fixtures.
- All fixed A5 recordings: retain 24/24 verified exports and exact
  per-track partition/counts and GP musical semantics; zero lost or
  duplicated IDs. No accuracy tuning or using reference labels in
  generation. Publish aggregate diagnostics only. Actual GP bytes
  may vary if the adapter emits nondeterministic metadata; compare
  semantic tuples for cross-run identity and bind each ledger to its
  own byte digest.
- Run hosted Python, GP adapter and Workstation CI on pinned SHA;
  distinguish engineering gates from musical usefulness.
  No promotion merely on green CI.

## Future interaction

Show the provisional score first. Mark unresolved regions with
non-color-only cues, offer one click to listen and an accessible list
of evidence; keep technical details collapsed. No calibrated confidence
percentage, no automatic deletion/acceptance, no claim of completeness.
Measure active time, pitch/fingering errors, unintended edits against
ordinary workflow using the existing guided-review acceptance protocol.
A minimum eight musicians and a 30% active-time target remain product
acceptance goals, not achieved results.

Design principles: simple workflow (Experience), persistent usable
capability (Capability), explicit limits and evidence (Reliability).
This document records proposed design constraints, not implemented
behavior, an independent security review or a completed experiment.

## A6a test-first contract

The test-only candidate fixes the JSON envelope keys: schema
partial-draft-ledger-a6.v1, recognizer, audio_sha256, gp_sha256, report
(the complete A5 report), write_authority=false. Public research
functions encode_ledger(report, wav, gp) -> bytes and
decode_ledger(data, wav, gp) -> dict do not write files.
Canonical UTF-8 JSON uses sorted keys and compact separators; finite
numbers only. Bound the encoded ledger at 8 MiB, observations at 2400
(existing candidates limit), WAV at 11 MiB, GP at 32 MiB (existing
adapter limits). The 8 MiB ceiling is an engineering choice to be
verified against the full corpus and worst-case valid reports.
Limit identity length and nesting before implementation.

The initial GP must be semantically consistent with the report, not
just have a matching digest: use the existing GP import and semantic
round-trip checks. A caller who substitutes another valid GP and
updates its digest must still fail. A hash binds bytes, not the
authenticity of a report or its derivation from audio; A6a does not
rerun acoustic recognition. A server-owned derivation is a required
precondition for future publication. Synthetic WAV in tests is a
binding fixture, not evidence of recognition accuracy.
The test-only stub intentionally raises NotImplementedError; no
implementation or new benchmark result is asserted. Prior stabilization
GREEN 49020829447 and adapter 49020829535 passed at 66ed6ca22872071c7725256283a12b0bad44c78c,
on a separate branch, not this A6 candidate.

## A6a implementation candidate

RED 49074261424: Ubuntu 185 existing tests passed, all 26 new tests
failed on the stub; Windows cancelled. Adapter 49074261469 passed.
The candidate reconstructs A5 from its measured fields and compares
canonical JSON byte-for-byte, then independently checks the ID partition.
This checks derivation, not whether the supplied acoustic observations
are true or complete. Strict identity alphabet ASCII alphanumeric plus
._:-, max 128 characters; JSON depth 12, 500000 visited values/keys,
max array 2400, object 32 keys, string 256 characters, integer magnitude
10^12, finite floats. These are v1 research format limits, not claims
of compatibility with every future recognizer. GP is reimported and
compared with initial grid ticks, durations, pitch, fingering, tie,
track tuning/capo, tempo and bar count; a same-musical-content GP may
legitimately have different bytes, each ledger binds its own digest.
This is not a full GP equivalence/security proof (e.g. unprojected
score effects are not compared). WAV format and byte bounds checked;
no recognition rerun, no claim of measured audio provenance.
No new API, persistent files, automatic confirmation or UI changes.
GREEN and corpus checks pending.

## Frozen A6a corpus verification candidate

The new benchmark compares all seven per-recording counts against
the 24 observed rows of A5 run 49008944444 / job 150743238796:
references, predictions, matches, observations, retained, excluded,
subdivision. It uses the same archive SHA-256 checks and roster.
Each generated GP is verified by the existing renderer and the new
ledger, which must survive decode and deterministic re-encode with
identical report content and a complete identity partition. Only counts
and ledger byte sizes are published; no media, raw observations or GP.
Historical A5 musical tuples were not archived; exact cross-run tuple
equivalence cannot be asserted from counts. The current generated GP
is checked against its own grid. This is regression on a reused corpus,
not generalization or user evidence. Dedicated CI verifies the 26
integration tests before evaluating the corpus. Both remain pending.

## First GREEN attempt: failed, diagnosis and correction

Implementation CI 49075179997: Ubuntu 210 passed, one failed
(test_encoder_refuses_inconsistent_report[altered_evidence]); Windows
cancelled. The A5 report has intentional shared object references
between all_observations and excluded. deepcopy preserves that alias,
so incrementing frames on the exclusion also incremented the original
observation. The result remained a valid internally consistent A5
derivation. The original test therefore did not create the corruption
it claimed to test. No production validation weakened or changed.
The corrected test detaches the excluded observation, asserts the
original frames remain 15, then requires rejection. A separate
serialized-decoder case injects the same inconsistency into JSON.
Neither test claims authentication: a fully rewritten consistent
report is not detectable without trusted provenance.

Corpus CI 49075261110 and Workstation 49075260976 stopped at Ruff I001
on a long benchmark import; the evaluate job was skipped. Apply the
exact suggested import formatting. No changes to benchmark roster,
frozen counts, evaluation criteria or implementation. New CI pending.
