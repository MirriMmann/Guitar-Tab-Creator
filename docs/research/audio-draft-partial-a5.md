# A5 — explicit partial draft and failure accounting

Base A4 c990a804a49314347baf41e92b5ad9b87cad51cf. A4 experiment 49005104009: baseline 1/24 exports,
51 matches, adaptive 2/24 exports, 83 matches, delivered recall .05139,
precision .78302; relative gate false. Both 181 Python tests on each OS
and GP adapter passed; Linux UI 30 pass, one repeat failure
audio-review.spec.ts:681 (missing pitch proposal). Cause unverified;
no promotion or PR. Upstream advanced to stage 6.13 d8e3d34.

Research-only partial draft: first use exact A4 adaptive path unchanged.
If it fails, build 1/32 diagnostic grid from all observations; exclude
unplayable/outside-grid notes with complete original observation and reason.
For each remaining group sharing a tick retain exactly one event, ranked
ordinary before uncertain, periodicity descending, frames descending,
spread ascending, onset ascending, source ID ascending. These are
heuristics, not calibrated probabilities. Rebuild grid only from retained
observations; do not modify pitch, attack time evidence, tempo or tuning.
Do not silently delete anything: output a full partition of original
observations and explicit exclusions with the retained competitor ID.
A failed or empty grid must not generate GP. No application or UI exposure.
Future UI must present excluded events and allow correction before
confirmation, persist evidence with project; GP alone is insufficient.

Benchmark on fixed 24 full recordings and same canonical PCM, supplied
filename BPM. Compare against observed A4 counts, measure strict grid
reason counts by unique observation (multi-reason totals may overlap),
all retained and excluded counts, actual GP pitch/onset matching at
50ms. Failed recordings remain in denominator. Gate: >=20 exports,
precision >=.65, delivered recall >=.50, >=.85 retained observation
fraction among successful exports, preserve both A4 successful tracks
and metrics. Absolute A3 target remains separate. No label enters
generation. Full-recording stress corpus not guaranteed monophonic.
No tuning on result, no automatic promotion, no real user study.
Manual review: no new runtime dependency, network or app mutation;
bounded existing GP roundtrip; report only JSON diagnostics, no GP/audio
artifact. A3/A4 UI failure still blocks integration.

Implementation splits existing WAV decoding and recognition into a shared helper, preserving the default preview path. The experiment calls the new partial-grid function directly; UI/API behavior unchanged. Evidence ledger remains in memory; benchmark publishes counts only, not the GP nor individual evidence. Test-only revision 6a9a23809ee52d9acfdfb59d8084ded7904a7c47. Full CI pending.
