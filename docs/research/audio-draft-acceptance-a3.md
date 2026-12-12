# A3 — real-recording product-path acceptance diagnostic

Base A2 e26a5bcd19848e01f62db67868db13a2edd647fa. A1 full CI 48998139265 passed 174 Python each OS
and 30 browser tests. A2 Linux CI 49003738792 passed 174 Python, 31
browser tests; Windows still in progress when protocol frozen. D3a/b
improved raw note detection, but .80 precision not met. D4c failed.
No production behavior changes in A3.

Measure actual audio_draft() and imported GP attacks, not merely raw
observations. Fixed 24 full GuitarSet solo tracks: first four sorted
solo track IDs per player, same as D3a. No oracle excerpts, no retries,
no dropping failed tracks. Explicit BPM from filename (provided tempo,
not inferred), standard tuning, fixed 24 frets, origin zero as A1.
Canonical mono PCM16 44.1kHz conversion from pinned archive (same
resampling helper, round and clip). This differs from floating-point
benchmark input. No reference note label enters generation.
Check official MD5 and previously observed SHA256 of both archives.
Invoke actual packaged worker, then reimport exported GP. Match
non-tied attacks by MIDI and quantized onset in us with 50ms tolerance,
one-to-one. Read truth only after preview outcome. Include all notes
even overlaps; these are full-recording stress inputs, not guaranteed
monophonic, so scope mismatch is explicitly noted. Count refusals as
zero delivered notes, preserving all reference denominators.
Report grid refusals separately from other ValueErrors, including
adapter/validation failures; unexpected exceptions fail the run.
No GP or audio published, only JSON counts/provenance and bounded
error messages. No source paths or arbitrary inputs to worker.
Gate fixed before experiment: 24 tracks, >=100 references, >=80%
successful GP exports, delivered precision >=.80, delivered recall
>=.60. Report conditional recall among exported tracks separately
to expose selection bias. Not a release criterion or human benefit
measurement. Even a pass requires real musician study against manual
creation, external dataset, independent GP7 and supported format tests.
UI implication: if grid refusal dominates, expose actionable recovery
instead of a generic failure, but do not silently discard observations.

Manual review: only benchmark/test/workflow files added, existing
runtime/API/auth/project persistence unchanged. CI uses fixed public
archives and read-only repository permissions. No additional runtime
dependencies, no private recordings, no independent audit or ARA seal.

Test-only baseline 379fa8893dcf12821f141d9eb8c4cf098cfee60c. Frozen helper files copied verbatim
from D4c 8a07b0df7000ac2a707d28b99b2b798186e2f9a1. A3 invokes the real A2 preview function,
not the HTTP transport or media attachment (already exercised in A2).
Duration and timing metrics are based on the returned GP grid, not raw
acoustic observations. No algorithm or application code changed.
