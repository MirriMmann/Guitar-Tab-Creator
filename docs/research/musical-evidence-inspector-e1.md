# E1 — Musical Evidence Inspector, stage 6.12 candidate

Base: upstream 3af2f55f4b4e9b09525073c28ba6f297551beede, stage 6.10. Retain PitchEvidence and its
manual_reviewable / confirm_pitch semantics unchanged. This branch ports
PM1 from 2a144e4f6ce78cae7773e4debb22248754ff4a24; no unmerged UX branch code or experimental DSP.

Goal: a selected score note has one small evidence explanation within
audio review. Show written note, observed alignment pitch and time
(not ground truth), whether shared, a tie-continuation explanation,
links/counts to existing proposals, presence of visual and technique
evidence. Existing detailed pitch candidates, diagnostics and review
controls remain the only correction workflow. No confidence percentage,
no new edit action. A seek is view-only. Missing observations are not
silence. No automatic inference or acceptance.

The existing GET analysis endpoint accepts optional performance=true.
Only server snapshots taken from the same state may generate PM1.
Default response is unchanged. Distinct stale, revision_changed and
incompatible statuses with no model. Never invalidate a valid continued
review session just because this stricter inspector is unavailable.
UI binds projection to project ID, selected track, analysis ID and
current revision; if mismatched suppress all evidence/seek. No new
storage, network destination, dependency or raw media export.
No stale snapshot is authoritative for correction. This is a local
prototype, not a claim that musicians are faster or more accurate.

Tests: real GP/audio API integration (default response, exact model,
nonmutation, continued review) and real browser inspector selection,
navigation, mandatory fingering, revision invalidation and accepted
proposal display. PM1 contract unit tests retained. Existing CI only.
MCP Serena and interactive Playwright unavailable; direct source
inspection and hosted CI substitute for execution, not visual audit.

## Implementation
Test-only revision 66a1c065d454e0b8a46118ddf09bc049848326cf. The existing server route uses one state snapshot;
projection errors are represented as incompatible without replacing normal
review response. The component receives the existing selected event identity
and does not issue commands. No existing ProposalCard gate was modified.
The optional response is requested by AudioReview only. The current analysis
session can remain reviewable even after the inspector becomes unavailable;
this deliberate stricter scope prevents comparing historical evidence with
changed written notes. Exact-head CI still required.
