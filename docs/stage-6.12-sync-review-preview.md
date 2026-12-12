# Stage 6.12 — synchronization and review UX preview

Historical contribution record; final integrated work is described in
[the stage 6.12 report](stage-6.12-report.md).

This is a limited UI-only contribution, not completion or acceptance of stage
6.12. Base: 8203bdacf052f93ea967518772de062549531846. Extracted from the fork's
research branch at 14ac20c8be546938924b5306d9b17e37135cc29b. All five source/test files
were identical between upstream base and R9 before the UI work. No experimental
inference modules, research benchmarks, dataset downloads, or workflow changes
are included.

## Changes
- Numbered synchronization points on the waveform and explicit seek to a point.
- Manual anchor time editing with the original rational beat preserved, local
  validation, revision-scoped edit state and existing undo history.
- View-only waveform zoom (1–32x), panning, recentering, and keyboard/button
  navigation in 10/100 ms increments. Cached peak resolution is unchanged.
- Explicit start/end capture, duration, reset and range validation. Existing
  range drag remains a commit; range input changes require explicit Apply.
  Starting repeat playback outside the saved range seeks to its beginning.
- Review summary and filters for actionable, blocked and decided proposals;
  original fingering, blocked explanation and optional single-proposal mode.
  Context seek goes up to 250 ms before the proposal, without starting playback
  or changing saved analysis boundaries.

Existing backend validation, manual acceptance, stale analysis, fingering and
lock gates, GP export, history, media storage and dependencies are unchanged.
No auto-accept or experimental algorithm promotion.

## Verification
Use the existing hosted CI on this exact branch, including Python, Node build,
Playwright, GP7 recorded-artifact checks and Windows installer smoke. No local
PC used. Latest verified research-branch complete CI before navigator:
48842368098 (190 Python tests on each platform, 13 browser tests).
Navigator multi-proposal fixture passed on 48844429862; the real-analysis
test required an exact pitch-category filter. The corrected test is included.
The isolated UI-only branch must independently pass; inherited CI is not proof
of that. The multi-proposal fixture is presentation evidence, not DSP accuracy.

Research motivation and limitations:
https://github.com/kymuco/Guitar-Tab-Creator/blob/14ac20c8be546938924b5306d9b17e37135cc29b/docs/research/handoff-r0-r9.md

Manual visual review, actual musician timing/usability, real GP playback and
independent mobile acceptance are still pending. Loop timing is frame-driven,
not sample-accurate. Serena and interactive browser/DevTools checks were not
available; source inspection and hosted CI were used. No binary release.


## Upstream Codex review follow-up
Finding: https://github.com/MirriMmann/Guitar-Tab-Creator/pull/1#discussion_r4892148223
The keyboard guard accidentally excluded focused buttons from project undo,
redo and save shortcuts. Handle history/save after the existing editable,
dialog and defaultPrevented guards but before the button-only transport
guard. Add a regression test for Ctrl and Meta undo/redo while a note button
has focus and for retaining native input handling without project writes.
Previous isolated CI 48846355198 passed 130 Python checks per OS and all
14 UI checks, but did not cover this shortcut regression. New exact-head
verification required; no backend or research changes.

## Second Codex review: explicit range intent
Finding: https://github.com/MirriMmann/Guitar-Tab-Creator/pull/1#discussion_r4897830280
The persisted range includes a separate range_auto flag. public_project returns
it unchanged; create initializes true and apply_command('range') clears it.
The prior UI optimized away explicit Apply when numeric bounds matched,
which incorrectly retained automatic behavior during first media import.
Restore the original unconditional valid Apply command (including repeated
explicit confirmation); reset still never writes. Show the automatic/manual
status separately, without changing server schema, validation or history.
The optional TS property handles older state without that key. No changes to
analysis algorithms, review gates, transport timing, or backend.

Test-only baseline commit 16f897173ce85e6b69814dcd10aa433aa346b0f1, isolated branch
 test/range-auto-regression; CI 48956121608. Tests assert actual API state,
unchanged GP/anchors, undo/redo, reload and first-import retention. A paired
untouched/reset scenario verifies automatic selection still works. Existing
keyboard regression and changed-bounds checks retained. Baseline and patched
CI outcomes must be observed before asserting RED/GREEN. Manual differential
review traced create -> public_project -> Apply -> project history -> media
attach. No claim of exhaustive PR correctness or independent security audit;
Serena and interactive Playwright MCP unavailable. CI only.

## Third Codex review: reset edited text
Finding: https://github.com/MirriMmann/Guitar-Tab-Creator/pull/1#discussion_r4897892570
Numeric comparison is appropriate for a changed effective interval, but not
for deciding whether a text field needs resetting. Empty/whitespace strings
and negative sub-microsecond numbers may convert or round to zero, while
text such as 0.0 is valid but noncanonical. Compute reset availability from
raw input versus the exact strings restored by resetRange. Keep rangeValid,
rangeChanged, explicit Apply and server-side behavior unchanged.
Test-only baseline 9501303cc605c1c53182d466bd0fdbe3db456362 on test/range-reset-regression (CI 48959775227).
Real browser test covers nine invalid/valid edited text cases, disabled reset
for canonical values, no command dispatch, unchanged revision, range_auto,
GP and anchors. The numeric predicate counterexamples were reproduced
separately; full baseline and patched browser outcomes remain to be observed.
Previous fix fba1204 verified RED (48956121608: expected range_auto false,
received true) and GREEN (48956200276: 130 Python per OS, 17 UI, installer).
No dependency, backend or workflow changes.

## Fourth Codex review: viewport clipping (P1)
Finding: https://github.com/MirriMmann/Guitar-Tab-Creator/pull/1#discussion_r4898024015
The desktop grid retained its pre-navigation fixed 215px waveform row;
children exceeded the available height, and the panel's overflow:hidden
could conceal transport and range controls. Replace fixed viewport sizing
with a content-sized waveform row and document scrolling, while keeping
video and notation minimum room, bounded score scrolling, and wrapping
transport/range controls. No command, DSP, state or dependency changes.
Baseline test commit 4df20387962692e51610f4bfc090e2a58fc50e1d, branch test/waveform-layout-regression,
CI 48962795003. Geometry assertions check actual containment and panel
scroll dimensions at 1280x720, 1920x1080, 1024x768, 801x600 and 390x844;
hit testing after document scroll and loop interaction are included.
Prior P3 CI 48959829805 and GP CI 48959829806 succeeded. New baseline and
patched viewport tests are pending; DOM geometry is not a substitute for
manual visual usability acceptance. Serena/interactive browser unavailable;
source inspection and hosted CI used. This is a targeted layout fix, not
acceptance of a redesigned workspace.

## Fifth review: scale-independent waveform drag (P2)
Finding: https://github.com/MirriMmann/Guitar-Tab-Creator/pull/1#discussion_r4898116837
A fixed 120ms threshold made drag selection impossible in a 93.75ms window
(3s recording at 32x). Use the existing >6 CSS pixel intent threshold and
require distinct rounded microsecond boundaries, so short jitter still seeks
and a collapsed interval never creates an invalid range command. All other
pointer and keyboard handlers, explicit range semantics and backend gates
remain unchanged. Test-only baseline 6ab199e70bdb4edde96393c6610d9b1a369dcdeb; the real browser fixture
checks a reverse drag at 32x, jitter, persisted short range, unchanged score
and anchors, and undo. New exact-head CI required. P1 was reproduced on
48962795003 and fixed-head CI 48962860632 passed on both OSes with 19 UI tests.
No changes to the underlying waveform peak resolution or DSP range support.
