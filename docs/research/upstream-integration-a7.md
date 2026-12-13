# A7 integration candidate for upstream review

This branch integrates the verified A7.3a source
bbf4844406ff9102aff9260b70600f85e195d67e with upstream main
58e8a678280d5e5024d408f907ecec411058d213 (stage 6.13).
Common ancestor da05eda53cf7d9a93282aacacf74117239253cea.
Before integration: 40 commits ahead, two behind, 50 changed files.
Merge commit preserves both histories. Fourteen upstream-only files
copied as exact git blobs; both overlapping files resolved by applying
the author's exact edits (verified against the common ancestor).
Preserve export menu closing, the author's revision wait in the
saved-analysis E2E, rhythm tie repair, stale-plan gate and acceptance
tests. No original repository main or existing PR changes.

Previous independent CI runs of the branch (not this merge):
49091190976: 266 Python tests each on Ubuntu and Windows, 38 browser
tests on Ubuntu, build/package passed. Adapter 49091190931 passed.
A7.3b RED e861e6001002e8ade45adb4e1e6a4538a6de3bb1:
49091461983 Ubuntu 266 Python and 38 existing E2E passed;
two new tests fail at missing decision controls, actual D2 excluded
observation confirmed. A7.3b UI/test-only changes deliberately not
included in this integration. G1 pilot separate proposal, not run.

Product scope: opt-in experimental local audio-to-provisional-GP,
original recording and complete observation ledger, persistent
preview receipt, historical review and exact original audio
navigation, server-side reversible reviewed/deferred decisions.
These are attention marks, not confirmed pitch or fingering.
No model training, polyphonic transcription, or demonstrated user
time savings. Legacy workflows and write authority unchanged.
A5 research result: 24/24 GuitarSet recordings produced drafts,
micro precision 72.03%, recall 72.88%, F1 72.45%; reused corpus,
known tempo, no independent generalization. Original absolute
precision target 80% not reached. Research dataset evaluations
remain branch-gated, not required to download archives for PRs.

Before merge: full CI on the combined source, review existing PR #1
overlap, independent musical/visual acceptance, review backup and
local media boundaries, complete A7.3b separately if desired.
Do not infer combined GREEN from parent results. No public installer
release, independent audit or user pilot approval.
