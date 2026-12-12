# Performance Model PM1 — read-only evidence projection

Scope: research spike adjacent to stage 6.12, not acceptance of stage 6.
Base 8203bdacf052f93ea967518772de062549531846. Independent from unmerged UI/research branches.
The score remains the sole editable model. Analysis is a source of
observations and hypotheses, not proof of a correct score. No new
inference, write API, storage, schema migration, external AI or UI.

## Contract
Build from a public_project snapshot and its load_analysis response.
Require project identity, exactly matching input revision and explicit
stale=false. This intentionally excludes even some valid continued review
sessions after revision changes. Do not bypass the canonical freshness
gate or claim the projection independently proves freshness. Caller must
use server-generated snapshots, not untrusted client assertions. A future
API adapter must bind both to a consistent server snapshot.

One note row per selected-track event, keeping stable event ID, GP address,
beat/duration, written pitch/string/fret, recording-time estimate, locks
and tie root. Follow tie_origin only within selected track; reject cycles
and dangling refs. A tied continuation references the root evidence,
not an independent attack. Group evidence is linked by root ID.

Index existing observation IDs, matches, proposal IDs, fusion segment
and technique measurement event IDs. Reject missing or duplicate
references and wrong-track links. Preserve merged and shared audio
references, explicitly mark shared observation IDs. Do not turn
unmatched audio into missing notes or absence of evidence into correctness.
Distinguish matched, explicitly unmatched and not_assessed. Report
unlinked observations separately. Store only selected draft fields and
read-only references; do not duplicate raw frames, GP blobs, private paths,
candidate arrays or media. Existing proposals remain in their source
analysis with original reason, status, alternatives and actionability.
Projection never supplies authorization to apply a proposal.

## Product design
A later score-centered inspector may use the note ID to resolve audio,
visual and technique evidence in one place, and show the source reason
when available. Distinct labels: written, observed, inferred, not assessed.
No percentage confidence, no green "correct" badge merely for a match.
Show stale/unknown explicitly. Use progressive disclosure for technical
details and accessible navigation. No change to existing UI in PM1.

## Verification
- Synthetic public-snapshot fixture: ties, shared and merged observations,
  unmatched vs not assessed, audio-only observations, fusion/technique
  references; input immutability and deterministic output.
- Reject stale, unknown freshness, wrong project/revision/track, dangling
  or duplicate references, cycles and inconsistent member links.
- Integration with actual existing GP/audio run and load_analysis.
- Existing hosted CI, no local workstation; no manual visual acceptance.
Serena unavailable; direct source inspection used. No independent audit.

## Implementation and review
The only new module is src/tab_refiner/performance_model.py; no existing
production callers. The tests import the projection directly. Source
inspection traced public_project -> events_with_time and load_analysis ->
review_proposal, including canonical continued-review fingerprint behavior.
PM1 does not reimplement it. No edit commands or file/network operations.
The stricter revision requirement is a deliberate limitation, not a new
rule for existing review. Future UI must resolve references from the same
analysis snapshot and cannot use this output as acceptance authority.
Test-only baseline 3b7c48c7d9928ec2126fed0571c417e0c9a4f35c; hosted RED/GREEN outcomes pending.

Initial RED CI 48967211642: all 11 new tests failed on the stub. Initial
implementation CI 48967283543 stopped at Ruff TRY004 before pytest; corrected
the exception type for non-list references. No test assertions weakened.
