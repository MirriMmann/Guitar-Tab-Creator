# Guided performance review — product slice G1

Goal: make the existing correction workflow discoverable from the score and
reduce simultaneous technical choices, without claiming new inference ability.

One explicit score action opens the existing audio review in guided mode.
Without audio, state the prerequisite; with audio, show the existing
Analyze action. Always show recording profile and draft alignment choices.
Other settings are collapsed by default, with a visible summary of their
actual values; the user can expand or change them. Do not auto-start jobs.
Results use the existing pending filter and one-at-a-time navigation.
Keep stale notices, warnings, synchronization, proposal reasons, locks,
manual choices and review controls available. Collapse only auxiliary
visual diagnostics (fusion paths and spectral plot) on request.
The standard review tab remains unchanged and accessible.

No changes to backend, R10 policy, data formats, dependencies or GP export.
Guided state is UI-only and resets on project switch. No automatic
accept/reject, range, sync or note command. Existing analysis requests use
the existing revision, idempotency and config fields. Standard mode remains
the control. This is a candidate product workflow, not accepted stage 6.12.

## Acceptance experiment
Compare standard and guided workflows with the same fixed analysis engine,
recording and GP draft. Recruit at least 8 musicians, counterbalanced paired
sessions on distinct matched-difficulty excerpts; no private media sent to
CI. Freeze tasks before evaluating. Measure active elapsed time (exclude
compute wait, separately report wall time), command count, accepted/rejected
proposals, final independently checked pitch/fingering errors and
unintended modifications. Target >=30% median paired active-time reduction
with no increase in final errors or unintended edits. Report per-user pairs,
missing/aborted sessions, error distribution, and confidence intervals.
The hosted synthetic fixture validates interaction only; cannot establish
time savings. Do not substitute button count for human effort.

## Verification / implementation
1. tests/e2e/audio-review.spec.ts: real GP/WAV fixture; score action,
   missing-media prerequisite, collapsed settings, value preservation,
   explicit Analyze, focused pending review, no command on navigation,
   expandable diagnostic and normal-mode exit.
2. apps/web/src/main.tsx: UI-only guided state and score action; keep tabs.
3. apps/web/src/AudioReview.tsx: render guided state and reuse existing
   analysis, filters, navigation and proposal decisions.
4. apps/web/src/style.css: wrap score header, accessible disclosure,
   responsive minimum width and touch targets.
5. Run unchanged CI; do not send upstream until parent PR and G1 acceptance
   are independently reviewed. Serena and interactive browser tools are
   unavailable here; hosted browser tests do not substitute visual review.

R10 evidence: 17 clips, 276 notes, 6 players; active 117 vs uniform 128
residual errors across all rates, but strong false 25 vs 22. Primary gate
failed; keep experimental inference isolated.
