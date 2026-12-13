# Experimental Audio → Tab entry (A1)

Isolated fork branch based on upstream 6.12 da05eda53cf7d9a93282aacacf74117239253cea. This is a
proposed extension beyond existing stage 6.13 real-material acceptance,
not a claim of completed official stage or release. D3a/b relative
gates passed (F1 .7148/.6863), absolute precision target .80 failed.
D3c verified synthetic WAV -> GP CLI. D4c technical tests passed but
real-track results not yet observed: do not include it.

One recording-first home entry, explicit WAV / BPM / tuning (standard,
half-step down, drop D), fixed 24 frets, capo 0, fixed 4/4 grid,
monophonic PCM16 44.1kHz, 0.1–120s. Preview runs frozen short-window
candidate using D1 corrected segment boundary; retain old production
audio segmenter for ordinary review. Preview produces GP only in
memory, with explicit provisional status and event count. No project
write, no automatic source attachment. Open draft separately through
existing GP import route; user can attach original audio in editor.
No existing project mutation. If quantized events collide or pitch is
unplayable, refuse preview rather than silently drop notes. UI shows
errors, busy state, clear limitations; editing input invalidates preview.
Reuse existing styles, labels, keyboard focus, wrap on narrow screens.
No additional dependencies or external requests.

Security: raw authenticated local POST; bounded streaming body <=
11 MiB, no caller-provided paths, one active generation per app, worker
uses shipped adapter with timeout and semantic reimport, no arbitrary
file writes, no project create until explicit existing import.
Preserve Host/Origin/session middleware, reject invalid WAV and BPM.
This is not a sandbox or independent security audit. CPU runs in a
thread; no progress/cancellation contract for this first preview.
No public installer distribution. Independent GP7 and musician
acceptance remain open. Serena/Context7/Playwright MCP unavailable;
use hosted CI and exact source inspection instead.

Implementation candidate uses the existing GP worker protocol and packaged adapter directory. D1 boundary correction is opt-in for short-window segmentation; ordinary review defaults unchanged. No independent visual review or security audit. Test-only revision 8e30947060f2607c96d0a40f8352c35e291921e8.
