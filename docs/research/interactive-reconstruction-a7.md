# A7 — Interactive Reconstruction: initial review queue (A7.1)

Status: test-only research contract. Parent 1146fc0710c4c2fd1bcf246e899c6dd205e28d15.
A6b2b3 Workstation 49086863381 was still running at branch creation:
Ubuntu pytest and build successful, adapter successful, browser and
Windows checks pending. Do not promote A7 before the parent is GREEN.

## Product hypothesis

A musician should spend less time finding questionable passages, not
merely receive more diagnostic data. A7.1 exposes a bounded, deterministic
list of existing observations that deserve attention in the initial
draft. This is a navigation aid, not an accuracy estimate, an automatic
correction engine, or evidence of reduced editing time.

Existing sources: research_draft_free.candidates labels observations
ordinary/uncertain/unplayable from heuristic measurements;
research_partial_grid.partial_grid preserves all observations and
exclusions (including retained competitor source ID); audio_draft.make_grid
records shortened durations. research_partial_storage.validate_draft_bundle
revalidates exact stored original GP/WAV/ledger. No established stable
mapping from initial observation IDs to edited score event IDs.

## Contract

Read-only authenticated GET
/api/v1/projects/{project_id}/research/initial-review?offset=0&limit=50.
Validate original bundle before projection. Limit 1..100, offset 0..2400.
Reject invalid query bounds. Use existing local session boundary.
Return status available with scope initial_draft, provisional true,
write_authority false, counts observations/retained/excluded/review_items,
offset and next_offset (null at end), and items. No raw ledger, paths,
hashes, current event IDs or executable edit proposals.

Exactly one review item for each excluded observation (original reason,
retained competitor only if present) and each retained observation
with uncertain review_priority or shortened duration. Reasons for retained
items ordered uncertain_observation, duration_shortened; both flags if both
apply. Ordinary retained observations without these flags are not queued.
Their omission is not confirmation. Order excluded before retained,
then onset_us, then source_id. Excluded reasons do not silently become
pitch corrections. Each item contains only source_id, onset_us, offset_us,
measured_midi, measured_alternatives, disposition, reasons,
retained_source_id. Preserve original observed times, not current score
or media-alignment times. Initial scope remains unchanged after score edits.
No state changes, jobs, confirmation, or persisted review decisions.
A damaged bundle yields unavailable with scope/provisional/authority
and no counts or items (not a verified empty list); ordinary project
not_applicable and write_authority false. Missing project uses existing
error behavior. Existing store connection/migration behavior unchanged.

## Verification

Three tests in test_audio_draft_storage_a6b.py. Synthetic observation
fixture deliberately has a collision, shortened duration, uncertainty,
unplayable pitch and ordinary note; uses actual A5 derivation, GP adapter,
canonical ledger, SQLite project and HTTP. WAV is silent by design:
this validates projection and persistence, not recognition. Independent
literal expectations for both pages and ordering; repeat reads and rename
preserve historical results, no jobs or score changes; damaged ledger
and ordinary project distinct; session/origin and pagination bounds.
Expected RED: new route missing. No production code in this commit.

## Next UI slice (not implemented)

Score remains primary. A small review summary, one suggested next
passage and expandable chronological detail. Clear initial-draft label;
seek only after verifying the exact original media and its current time
mapping. Never claim the highlighted observation is the selected
current note. Keyboard accessible navigation, explicit text reasons,
no confidence percentages. A musician may decide no correction needed.
Future work: current-score linkage, explicit decisions/review history,
unrecognized gaps, repeated-phrase reasoning, playback mapping, tests
with both flags and max-size queues, stale-response tests, real musician
pilot. Avoid a new engine until observed benefit justifies it.

Pilot hypothesis (not measured): at least 30% reduction in active
time to a musician-accepted playable tab compared with existing
workflow; paired counterbalanced tasks with at least 8 musicians,
same reference/quality criterion, report per-person times, edit errors
and failures. This is a proposed pilot criterion, not validated sample
size or demonstrated user benefit. No production promotion.

## A7.1 implementation candidate

Parent A6b2b3 1146fc0710c4c2fd1bcf246e899c6dd205e28d15 completed
Workstation 49086863381: Ubuntu job 150994215612, Windows job
150994215934, 255 Python tests per OS and 35 browser tests, adapter
49086863331 success. A7 RED 96e5cb661d828feb6ecdd9eeb765d1905b799a09,
Workstation 49087213929 Ubuntu job 150995390771: 255 passed and all
three new tests failed with missing route (404). Windows cancelled;
adapter 49087213884 passed.

New research_partial_review.initial_review validates the initial
bundle under the existing project lock, then projects only allowlisted
fields from the validated report. One item per excluded observation
or flagged retained note; preserve measured values and original
exclusion reason. Sort excluded first, then original onset and ID.
Pagination bounded both at HTTP and helper boundaries. Ordinary
projects and unavailable evidence distinct; catch expected validation,
filesystem and GP runtime failures with a generic unavailable result,
not a zero count. No edits, new jobs, note confirmation, current-score
links or new persistence. Existing authentication unchanged. This is
a historical queue, not a diagnosis of the present score. Full ledger
validation on every page costs time and holds the store lock; latency,
resource use and multi-process behavior remain unmeasured. No change to
existing recognition, draft construction or UI. Candidate CI pending.

## A7.2a — initial review navigation, browser RED contract

Branch from A7.1 candidate 2dfd83e4334038e69a9fd8e7693c36c3c0916649.
At branch creation Workstation 49087476270 pytest and build passed
on both OS, adapter passed; E2E pending. No promotion before full GREEN.

Use existing workspace with a collapsed, explicitly labeled initial
observation panel, opened by "Наблюдения исходного черновика".
Lazy GET initial-review, one item at a time (page limit 1 is sufficient);
show counts, disposition, measured pitch/alternatives, reason and
original timestamp. Show explicit historical scope, not linked to
current note, no claim of complete recognition or correct tab.
Previous/next and refresh controls, no persistent review completion
or acceptance action. Distinguish unavailable from an available empty
queue. No new theme, use accessible region and text status, explicit
button names and existing focus styles.

Seek only if the server original-media status is ready, its asset ID
matches the current ready marked asset and the current selected sound,
project revision is not pending, and the observation is within the
source duration. Do not silently switch to another recording or apply
an edit. Require finite positive scale, finite offset and valid media
time; refuse negative/out-of-range mapped target, nonzero/unverified
audio start if source mapping is uncertain. Project time is
(offset_us + scale * original_onset_us) / 1e6 for the exact original
WAV; reuse existing seek, which inverts this mapping for prepared
audio. Pause existing playback before seeking; no autoplay. Do not
change current selected note, range, anchors, history or score. Do
not treat navigation as user confirmation. Guard against stale
responses on project/revision changes and refresh media state.
If another source selected, ask user to select original explicitly.

Three new browser tests in audio-draft.spec.ts: actual API summary
with real recognized WAV; deterministic presentation fixture with
real media and actual alignment command (0.625s -> 1.000s and
1.125s -> 1.600s), checking actual HTMLAudioElement position,
unchanged project and selected fret; unavailable media and simulated
damaged-evidence response, no seek and no fake zero count. Fixture
is explicitly UI-only, does not test recognition or claim those
observations were measured. Existing backend tests cover real ledger.
Expected RED: absent initial-review panel. Tests-only commit.
Remaining probes: alternate source, stale status race, both reason
flags, large queues, zero/negative mapping, actual edited note ID,
keyboard focus, visual/accessibility checks and real user pilot.

### RED fixture correction

Workstation 49087929296 at 9b2e5f15036354d12c4cdcc12eca4429e92c953d:
Ubuntu job 150997638503: 258 Python passed, 35 browser passed,
3 new browser tests failed. Two failed as intended at the absent
initial-observation panel. The alignment test failed earlier at
changed.ok() after page.request.post /commands. The log did not
print the response status or body. Static inspection of
api.py local_access identifies the missing Origin header on the
cookie-authenticated POST as the likely cause; the server requires
it even for same-host clients. Supply exactly the current page
origin (configured loopback 127.0.0.1:8766), not an auth bypass,
and improve failure diagnostics. Assert that the actual alignment
command returns the intended offset and scale before continuing
to the unchanged UI and playback assertions. No server or UI
changes in this correction. Verify all three tests fail for the
missing panel before implementing it.

The review navigation must additionally revalidate original media
and current project identity/revision at the seek gesture, not rely
on an earlier readiness response alone. Do not conflate a changed
alignment with a changed source timestamp. Fail closed on absent,
stale or mismatched source; do not seek a different recording.
This is a static design constraint, not an independently audited
or verified implementation. No main changes or promotion.

### A7.2a read-only presentation slice

Corrected RED e56c2bf620b0268d31ce9ceff03e7d99380ae615 remains
unchanged on research/interactive-review-ux-a7. Its Workstation
49089622507 is still running at this observation; adapter
49089622548 passed. Two earlier tests demonstrated the missing
panel on 9b2e5f1. To avoid blocking that verified scope on the
unconfirmed alignment fixture, this separate candidate branch
implements only the read-only presentation/navigation of review
items. It does not implement the audio seek gesture and explicitly
disables that action even with a ready asset. No claim of complete
A7.2a or GREEN: the real alignment E2E is expected not to pass yet.

InitialReview.tsx is mounted only for projects with draft_evidence,
inside the existing score panel. Collapsed by default, explicit
accessible region and buttons, one item per bounded server page.
Request key includes project, revision, offset and refresh generation;
abort and discard superseded reads. Show original times, rounded
measured pitch, alternatives, reasons, historical counts, and
unavailable separately from an empty page. The view writes no
project, changes no note selection and makes no media requests.
No auto-acceptance, review completion, playback or seek. CSS
reuses existing tokens and 44px action targets. Actual visual
acceptance, source switching and timing validation remain pending.
Existing tests and authority boundaries untouched. Do not promote
until corrected RED is observed, the audio gesture is implemented
and full CI passes.

### A7.2b audio navigation candidate

Corrected RED e56c2bf620b0268d31ce9ceff03e7d99380ae615,
Workstation 49089622507 Ubuntu job 151002938942: 258 pytest and
35 existing E2E passed, all three new E2E fail at missing panel.
The real alignment fixture now reaches the expected RED, including
its asserted offset/scale. Windows job 151002939217 and adapter
49089622548 passed. Read-only slice e66132d945740b3dd773c87f9d8e1760d117adb7
has passed Ubuntu pytest and build; full UI verification pending
at this observation.

Enable explicit seek only for a ready marked original asset matching
server status and currently selected sound, valid original timestamp,
zero audio start, finite positive scale and nonnegative project time.
Read media status alongside the historical page; keep evidence usable
when media is unavailable. At gesture, re-read status and project,
compare ID/revision, current selection, mapping and loaded audio URL
and duration. Abort on superseded panel request; block overlapping
gestures. Pause playback and synchronously reuse existing seek with
(offset_us + scale * onset_us)/1e6. No automatic source switching,
autoplay, note selection, score/range/history changes or confirmation.
No server changes or test changes. Explicit failure instead of guessing.
The readiness endpoint checks source identity and prepared-file
presence, not a digest of derived playback. Sequential revalidation
is not an atomic cross-process guarantee; concurrent external
changes after the final read remain possible. Media metadata readiness,
other-source selection, cancellation races and real-user benefit need
further coverage. Candidate CI pending; no promotion.

## A7.3a — explicit historical review decisions (RED contract)

Parent 2cff7625e5f120a460cce41772c228413a7094b8. At branch creation
Workstation 49090276916 Ubuntu pytest/build passed, E2E and Windows
pending; GP adapter passed. The preceding read-only candidate had
258 pytest and 37 browser passes, one expected disabled-seek failure
(49089856850). Do not promote A7.3 before A7.2 full GREEN.

Reuse POST /projects/{id}/commands with kind initial_review_decision,
expected_revision and idempotency_key. Exact payload keys source_id,
decision, ledger_sha256; accept reviewed/deferred only. These are
user statements about attention to an initial observation, not verified
pitch, fingering, current event correctness or model training.
Validate the server-owned original bundle, exact ledger identity and
membership in the initial review queue inside the existing transaction.
No ordinary project or unqueued source may receive a decision.
Store initial_review_decisions as {schema:"initial-review-decisions-a7.v1",
ledger_sha256,items:{source_id:decision}}; absence means no decisions.
Bound map by validated queue; no arbitrary text. Preserve initial
review GET response unchanged, including all observations and counts.
Reuse project history, undo/redo and existing idempotency semantics.
A decision changes only this metadata and revision/history, not notes,
locks, media, anchors, original evidence, or jobs. Backup restore must
preserve valid decision metadata under new project ID; validate every
declared map against the corresponding ledger before publication.
No automatic acceptance or suppression of historical observations.
UI later: "Проверено" and "Отложить", not "Нота верна"; visible distinction
between visited item and confirmed musical fact. No automatic edits.

Two new tests: real synthetic ledger plus actual HTTP command,
replay, undo/redo, reopen, backup/restore and byte invariants;
invalid scope/decision/binding/extra field, auth/origin, stale revision,
damaged evidence with unchanged state. Expected RED: unknown command.
Future probes: malformed restored metadata, ordinary project write,
undo to absent state, same-key different payload, conflicting edits,
large history cost and actual UI recovery. No production changes.

### A7.3a restore admission probes

A7.2 Workstation 49090276916 failed Windows test_worker.py::
test_blocked_work_cancels_within_two_seconds (observed 2.25s vs <2s;
257 other Python tests passed). Ubuntu pytest/build passed, E2E was
cancelled by matrix failure. Candidate changed only review UI/docs;
worker cancellation code is unchanged. Inspection of worker.py:
spawn startup is synchronous, cancellation grace 0.8s, cleanup join
0.1s, Windows taskkill timeout 0.5s, two further joins of 0.2s.
These are potential contributors, not measured root cause. Do not
relax the test or claim flakiness from one failure. Same-SHA repeat
49090677647 and A7.3 initial RED 49090687982 still running at review.

Extend the A7.3 RED contract with five parameterized restore cases:
foreign source, ordinary unqueued source, wrong ledger hash, invalid
boolean decision, and corrupt history-only decisions. Seed a valid
metadata state via trusted internal transaction, verify valid restore,
then mutate a separate backup and recompute its archive checksum.
Reject publication, preserve existing projects. This exercises semantic
validation rather than merely checksum mismatch. Also assert ordinary
projects cannot receive decisions via the authenticated command.
No new production code, unchanged prior tests and authority gates.
These checks do not prove authenticity against a coherent rewrite of
the entire ledger and database, nor protect against hostile local disk
access. No claim of audit or ARA seal. Full GREEN of A7.2 remains a
promotion prerequisite. UI should represent review marks as attention
status only, never a correctness badge.

### A7.3a implementation candidate

Extended RED 704fcba590977bdac80a9d849092b544336d3367,
Workstation 49090946114 Ubuntu job 151007088222: 260 passed,
six expected failures (unknown decision command and five malformed
restore cases accepted). Windows cancelled. A7.2 same-SHA repeat
49090677647 passed pytest/build on both platforms; UI still pending
at admission. No promotion.

Extract the existing deterministic queue projection into one shared
helper, preserving GET response and ordering. The new command runs
inside Projects.change's existing revision/idempotency transaction.
Exact payload and enumerated decision validation, revalidate the
original bundle, check its ledger hash and queued source membership,
validate any existing decision map, then copy only the decision
metadata. No current score links or musical confirmation. Replays
inherit existing transaction semantics (same-key replay returns the
current state, without reapplying the transform). Undo/redo inherit
existing project history. Restore uses the already validated ledger
once and validates every current/historical decision map before
publication. No independent state store, migration or new endpoint.
No changes to tests, UI, worker cancellation or security middleware.

Static scope: decisions are bounded by the validated queue; metadata
absence is allowed in older states. No proof of author authenticity
against a consistent local rewrite, no independent security audit.
Full history copying may increase archive size; no performance
measurements. Restore validation is not continuous validation of a
hostile local database. UI presentation and user pilot remain pending.
CI required before GREEN.
