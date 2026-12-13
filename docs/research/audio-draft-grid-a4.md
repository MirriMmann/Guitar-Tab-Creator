# A4 — collision-only finer-grid research candidate

Base A3 5d9e16538199ff08c4fc865f3cdf446792b64e22; A3 evaluation 49004504322 still in progress
when protocol written. No outcome assumed. A2 exact CI confirmed.
Independent source-level defect/opportunity: nearest sixteenth
quantization may assign distinct attacks to the same tick, refusing
the entire score even when finer notation can preserve both.

Keep the existing A3 preview default unchanged. Explicit research-only
option adaptive_grid selects nearest 1/16 as before; only when the
coarse grid is blocked exclusively by attack_collision, try 1/32.
Use same BPM, tuning, origin, pitch, order and candidate set. No
deletion, temporal stretching, resampling change, attack movement
other than ordinary nearest-grid quantization, or further fallback.
Retain failed 1/32 report if collision persists. Other reasons do not
trigger recovery. Preserve existing duration clipping disclosure.
GP adapter accepts only 16 or 32; bounded 120 bars, 1920 attacks,
up to 3840 ticks; reimport checks exact tick, pitch, string, fret, ties.
Default sixteenth output unchanged; API does not expose research flag.
This does not identify true subdivision or guarantee readable notation:
many short tied beats remain; independent Guitar Pro review open.

Compare A3 baseline and adaptive on same 24 full recordings, supplied
tempo from filename and same canonical WAV. Reuse existing evaluator
with explicit opt-in; no reference notes in inference. Report exports,
all-reference precision/recall/F1, reasons, chosen subdivisions,
per-track metrics; gate at least 3 additional exports, no lost baseline
exports, delivered recall +.05 absolute, delivered precision >=.65.
Absolute A3 gate remains unchanged. This is a developmental diagnostic,
not a product release criterion. No tuning after results.

Tests: unchanged valid coarse grid, collision rescue with real GP
reimport, persistent collision and unplayable rejection. No app/UI/API
behavior change or new dependencies. Security review limited to worker
bounds and exact reimport; no independent audit. Future UI should
display changed subdivision explicitly before confirmation.

Test-only revision 75d03b80d2fa6e71395be572a8ed7c514a133b57. Default API response unchanged; internal report includes subdivision. Research evaluator compares unchanged default against explicit opt-in, and checks existing successful outcomes for metric parity. No GP or WAV artifact publication. Full hosted CI pending.
