# I1 — Consolidated performance review candidate

Base upstream 3af2f55f4b4e9b09525073c28ba6f297551beede (6.10); parent E1 5ab720bdb59edcaaa6998f7f33267c158dfd7434; port UX/G1 db1b6a1b62e893ee27c772e2303c4b7e373cbc54.
New isolated branch; existing PR and main remain untouched.
Prior CI: PM1 48967467372 (retry, 141 Python each OS, 10 UI); E1
48967736125 (149 Python each OS, 12 UI); G1 48965882181 (130 Python
each OS, 21 UI). These runs do not verify integration.

Design: score-first guided review, precise waveform/anchors, one selected
note evidence panel. Preserve upstream pitch candidates, locks, explicit
confirmation, accepted MIDI and server review gate. PM1 remains optional
and read-only. No DSP, dependency, storage or review-authority changes.
Keep manual-only proposals distinct from ordinarily actionable and blocked
proposals: prior UX classification using actionable alone would mislabel
the new 6.10 manual review path. Four overview categories including decided.
Existing upstream ProposalCard retained except informational draft text.
No loss of upstream tests: retain octave fixture/test and original expanded
UX regression tests, E1 regression, new manual category presentation test.
The mocked history endpoint is adjusted only for the real query string.
Manual category test checks that confirmation still gates acceptance, no
commands are sent. Full CI required; no automatic merge or release.
G1 usability target remains unverified; R10 remains research-only.

Manual differential review: upstream changes overlap AudioReview and E2E
fixtures. Other copied UI files did not change upstream from 6.9 to 6.10.
E1 backend retained exactly. Review logic copied from stage 6.10, not
older G1. API review authority unchanged. No independent security audit,
Serena or interactive visual acceptance available. Skill guidance informed
progressive disclosure, semantics separation, verification and review.

## Recording identity gate (pilot hardening)
During manual review after I1 code review, noticed the active sound is
frontend state (audioId), while analysis fingerprint covers the whole asset
list, not the current playback choice. Selecting a different already-ready
asset therefore does not stale a saved analysis. main.tsx seek targets the
currently selected sound. A musician could hear another recording while
reviewing proposals or the evidence inspector. Gate the entire result panel
(including seek links and review actions) on matching project and recording
identity; retain the history picker and new-analysis action. Show the actual
analyzed asset name and how to return to it. No automatic playback switch,
no command or server fingerprint change. This is a UI integrity guard,
not a new authorization boundary. API callers still use the existing review
contract; this does not prove actual listening or enforce playback mode.
Two presentation fixtures now include a real imported asset and matching
asset_id; no mock without source identity can stand in for valid review.
Test-only baseline ccc7d862f24f60fc22efd7f87fb5b9a61f43ab57, CI 48976689290; two distinct real WAV
imports, select another sound, suppress all result interactions, switch back,
verify project unchanged and existing review available. RED and GREEN must
be verified from exact revision logs. No UI MCP available.

## Frame keyboard regression
Codex finding 4898703493: the unconditional button guard in the global
keyboard handler blocked frame arrows after clicking a button. Restrict
that guard to native Space activation; editable controls, dialogs and
handled waveform events remain excluded. Undo/save behavior unchanged.
New real PTS browser regression at 20fps checks both directions after
focused frame controls. Test baseline 68c17e07f99ba74aff087318b23202c83ce70bbd. Exact-head CI required.
