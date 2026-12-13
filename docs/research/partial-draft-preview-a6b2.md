# A6b2 — server-owned preview and explicit publication (proposal)

Base A6b1 candidate 3e3331856c34f9ee0bb974dea2b24c5ae7ef912e.
Do not expose the partial transcription path until A6b1 and the
follow-up storage checks pass. A5/A6a gates were on a reused fixed
corpus; precision .720318 remains below the earlier .80 target.
The feature must be clearly experimental, not a default replacement
for the existing audio-draft route.

## Decision: retain the prepared package, do not rerun recognition on Open

Observed AudioDraft.tsx: the browser stores preview GP base64 and the
selected File, then calls onOpen(gp, recording). api.py independently
creates the GP project and imports media. A6b1 can instead publish a
validated server-owned package. Repeating recognition during Open would
double that phase's work and could produce a result different from the
one reviewed. Keeping the package costs bounded memory. No latency or
peak RSS measurement yet: these are design tradeoffs, not benchmark claims.

A6b2a is a pure internal lifecycle first, no API or UI changes. One
active uncommitted prepared package per application instance, max
51 MiB raw bytes (11 WAV + 32 GP + 8 ledger), TTL 15 minutes measured
with monotonic clock. No raw GP/ledger in preview response; display
retained/excluded counts, chosen subdivision, recognizer, provisional
state and an opaque random preview identity. Set explicit maximum
committed-receipt count and TTL before implementation. Memory cap is
payload only, not full process RSS; measure peak RSS and preparation/
commit latency on short and 120-second inputs. No external upload.

Transitions: absent -> prepared -> committing -> committed; failed
before publication may return to prepared only when absence of project
is verified. Unknown outcome -> recovery_required, never silent retry.
Expiry/discard releases only uncommitted in-memory bytes. A new preview
must not replace a committing one. An authenticated session is
required for any future endpoint; preview ID is not authentication.

Stable publication identity: allocate a UUID when preparing and bind
it to the exact validated package. Extend internal A6b1 publication
to accept that server-assigned destination; never accept arbitrary
filesystem paths or client-supplied destination. Revalidate existing
destination metadata before classifying replay as committed. The
committed project itself is the durable receipt. A request that loses
its response may query the same identity after a restart; if project
exists and binding matches, return the same project, never a second.
If the prepared bytes were lost, status is expired/unavailable rather
than automatically rebuilding and publishing. Need a bounded durable
receipt design (including explicit deletion and restore semantics)
before claiming replay across restarts. Restored copies must not be
mistaken for the original commit. Test conflicting identity/binding.
A6b1 currently allocates UUID internally; this is a proposed extension,
not implemented.

## A6b2b: user interaction only after lifecycle tests

Keep existing WAV selection and tempo/tuning fields. Add clearly
labelled experimental partial transcription path, without changing
existing stable behavior. Preview summary: provisional score with
N retained attacks and M excluded observations, not a confidence
percentage. Text "Некоторые звуки могли не распознаться" distinguishes
unknown omissions from excluded evidence. Primary action "Открыть
черновик" publishes exactly that prepared bundle. Disable duplicate
clicks, retain explicit status while committing, offer expiry/reprepare
and recovery without duplicate projects. Labels, keyboard focus,
aria-live status, errors adjacent to controls, no color-only semantics.
No raw hashes or internal paths in the default interface.

Media preparation follows successful project publication and is a
separate explicit state: source saved, playback preparing, ready,
or unavailable/retry. Only copy the verified original WAV bytes,
not a browser re-upload or unrelated asset. Preserve the saved
project if preparation fails. Use existing media jobs and revision
synchronization; test a lost response after publication and after
media registration. No duplicate media imports on recovery.
Do not claim "ready" before observable job state confirms it.

## Acceptance and rejection

RED first: expiry at boundary using injectable monotonic clock,
no project on preview, bounded payload, one in-flight commit,
same preview replays same project, unknown outcome never creates
a duplicate, wrong identity and altered bytes rejected, restart
status recovery, failed media leaves a usable score and original
evidence. Preserve ordinary GP workflows and legacy audio-draft.
Hosted full CI, browser accessibility checks, timing/RSS measurement,
then separate musician pilot. No claim of generalization, calibrated
uncertainty or user time savings without actual observations.

Decision rationale: simplify the musician's workflow (Experience),
reuse a verified representation rather than repeating expensive
recognition (Capability), and make ambiguity explicit (Reliability).
All choices are proposed, including memory and TTL limits. No
implementation, independent security audit or visual acceptance yet.

## A6b2a RED contract: internal lifecycle

Separate branch from A6b1 shape-fix candidate 8997cc49a01de000565e169d92e5ccc39a0ca263.
A6b1 base GREEN observed, additional shape fix verification pending;
do not promote before both pass. DraftPreviews(store, clock=...) exposes
prepare(wav,gp,ledger,name), status(id), commit(id), discard(id). This is
internal, not a browser authority or endpoint. Prepare accepts already
server-produced bytes and returns summary only; valid new preview
replaces previous uncommitted one, invalid input preserves it, committing
slot refuses replacement and duplicate commit without waiting on storage.
15 minute TTL inclusive. Unknown or expired identity returns unavailable;
commit refuses it. No new project on preview/discard.

Allocate UUID as preview and eventual project identity; durable publication
marker must distinguish an actual commit from an ordinary project or a
restored copy. A committed project with valid marker and intact origin
is the durable receipt. No separate unbounded receipt cache; after explicit
deletion no receipt and no recreation by replay. On restart an unpublished
preview is unavailable; do not reconstruct it. This first slice tests
replay after publication, after lost response and restart; a post-rename
exception is accepted as committed only after checking exact binding.
Pre-rename known absence may permit retry on same ID, while ambiguous
destination or damaged metadata requires recovery, never another ID.
Keep one active payload, max 51 MiB; no claim of full RSS cap.
The test-only stub and 12 cases cover summary/side effects, expiry,
invalid replacements, durable replay, lost unpublished preview,
discard/wrong ID, injected pre/post-rename faults, real concurrent
commit/prepare, and restored-copy identity. No changes to production
storage in this commit. Additional probes needed for oversize payload,
conflicting destination, damaged receipts, deletion, ambiguous outcome,
session middleware, and media pipeline. No API, UI or recognizer wiring.

## A6b2a implementation candidate

A6b1 shape-fix 8997cc49a01de000565e169d92e5ccc39a0ca263 passed
Workstation 49079976992 (235 Python tests per OS, 32 browser tests)
and adapter. RED 49080051415 Ubuntu: 235 passed, 12 failed on the
expected preview stub; Windows cancelled. Adapter passed.

Implement one in-memory _Prepared record, nonblocking per-instance
operation gate, monotonic 900-second expiry on access, validated
immutable byte payload (51 MiB maximum, individual A6a limits),
bounded name, and summary copy. Prepare validates before replacing
an old preview. No project creation during prepare or discard.
TTL is lazy expiry on access, not a timed memory erasure. Preparing
a replacement can temporarily coexist with old payload and validation
allocations; full RSS not bounded by 51 MiB. Status during a busy
operation is explicit busy/committing, never false ready.

Internal Projects.create accepts a canonical preallocated ID only via
keyword; no HTTP caller changed. Stage origin and draft_publication_id
are recorded together in initial state/history before rename.
Receipt lookup checks exact project identity, marker, all history
origins and markers, and validates initial bundle, comparing active
origin when known. Restored copies keep the old marker but have a new
project ID, so cannot replay as original. No extra receipt database.
An occupied or ambiguous destination drops active bytes and returns
recovery_required; a known absent destination after error permits
same-ID retry before TTL. No automatic retry or new ID.
After explicit deletion a committed receipt is absent, not recreated.
Scope: one instance and cooperative local storage, no authenticated
receipt signature, no cross-process race guarantees, no API or media
job yet. Exception reconciliation is conservative but needs further
fault tests; original score remains independent of evidence status.
Current candidate not yet GREEN. No measured latency/RSS or musician
pilot. No production promotion.

## A6b2b1 RED: real recognition and internal lifecycle through authenticated HTTP

Separate branch research/partial-draft-api-a6b2b from A6b2a candidate
a68ca987d4e0eccf972698fec7759f7dfba5317b. Its full CI was still
running when this test slice was written; no promotion without GREEN.
Three new integration tests reuse the existing synthetic 64/67/69
MIDI recording, run the actual recognizer and GP adapter, inspect
SQLite project publication and validate exact original WAV/GP/ledger
on disk, including replay after restart. This proves integration, not
real-recording generalization.

Proposed routes under /api/v1/research/audio-draft:
POST /preview?bpm=...&tuning=... (raw WAV, exact existing size and
format limits); GET /{preview_id}; POST /{preview_id}/commit (no body);
DELETE /{preview_id} (discard only pending bytes, 204). All use
existing Host/Origin/session middleware. Do not allow browser-supplied
GP, ledger, write authority or destination paths. Use existing shared
draft processing lock for expensive recognition and one DraftPreviews
instance per app. Construct server-owned bytes with read_draft_items,
partial_grid, render_gp, encode_ledger. No recognizer retuning.
Status must be explicit and not conflate expired/unavailable with
committed. No media jobs in this first HTTP slice; source is persisted
but not ready for playback. No changes to existing /audio-draft or
ordinary GP routes. No new UI or production feature promotion.

Tests: actual prepare/commit/no project during preview/replay/restart;
session/origin/format/size and client package substitution rejection;
unknown/discard without publication. No production route added yet:
expected RED is route absence (404), not a recognizer failure.
Additional lifecycle tests for corrupted receipts, occupied IDs, payload
bounds, deletion, and ambiguity remain required before enabling UI.

## A6b2b1 HTTP implementation candidate

A6b2a a68ca987d4e0eccf972698fec7759f7dfba5317b: Workstation
49081413857 passed 247 Python tests on each OS and 32 browser tests;
adapter 49081413782 passed. A second Workstation run 49081615025 also
completed successfully. HTTP RED b9063caad24bab316f339cc2d03947a5665cf7d0
run 49081623052: 247 passed, three failed on absent routes (404 or
missing status in the 404 body), Windows cancelled. Adapter passed.

New research_partial_input.py calls existing read_draft_items,
partial_grid, render_gp, encode_ledger and DraftPreviews.prepare with
actual WAV bytes. No recognizer, A5 ranking, or GP validation change.
An unexportable report returns a controlled error, not a project.
Four experimental routes use the existing local session middleware.
The research preview acquires the shared draft lock before reading
the bounded upload; commit/discard also acquire it nonblocking so
they cannot race recognition. The legacy endpoint retains its old
behavior and still shares the recognition lock. Commit and discard
reject any nonempty request body or query string without buffering
untrusted GP/ledger data. Status is read-only with respect to project
publication; ordinary store access can perform its existing migration.
No API caller can set a publication destination or evidence content.
Return only lifecycle summaries, not raw GP/ledger bytes. Fixed
default project name; no media job starts yet. No UI changes.
Full CI for this candidate pending. Remaining risks: legacy upload
buffering unchanged; local authenticated single-user trust model;
receipt validation cost, TTL lazy cleanup, independent processes,
damaged receipt and ambiguous deletion probes, real-user experience
and recognition generalization. No production promotion.

## A6b2b2 — exact original playback, RED contract

Unified API 3a682ee27e3b0a2af7b22014e8595d3e492b4657 passed
Workstation 49082879013: 250 Python tests on each OS, 32 E2E; adapter
49082878991 passed. Separate media research branch; no promotion.

Observed MediaJobs.start registers a queued job and submits work;
start_asset currently writes source, adds a preparing asset through
Projects.change, then starts the job. Those are separate effects.
Failure between asset registration and job registration must not
produce another asset on retry. MediaJobs.run computes source hash
and prepares audio.wav/peaks, updates history via media_ready, and
records the completed revision. Restart marks queued/running jobs
interrupted. Existing revision synchronization remains mandatory.

Decision: keep explicit commit response unchanged; a separate
authenticated POST /api/v1/projects/{id}/research/original-media
prepares/retries the exact immutable WAV, no request body or paths.
GET same route projects read-only status: not_applicable, not_prepared,
preparing, ready, unavailable. Report asset identity where present.
Future UI may call commit then this operation from one explicit user
gesture, but failure of media must not imply failed project publication.
No new recognizer or automatic score changes. A restored draft may
use its own project identity, not the old preview identity.

Plan deterministic UUID5 derived from project UUID and a fixed namespace
label, check declared origin, exact verified WAV, no links/junctions,
bounded copy to asset directory, source hash and explicit origin marker.
Never infer source identity from a ready asset's name. Under the project
lock, check existing asset/associated active jobs before new registration.
If asset exists but job absent/failed/interrupted, explicit retry should
reuse its ID and source, not add another asset. A ready response must
require actual prepared media and matching origin; do not mistake
failed/interrupted jobs for readiness. Retain original evidence on
failure. Define orphan file recovery and undo/redo semantics explicitly:
do not silently reattach after user undo. Avoid modifying legacy
media API or job authority. No cross-process guarantee.

Five test scenarios in this test-only commit: real FFmpeg playback
and replay after restart; injected preparation failure then retry;
injected failure before job registration after asset is recorded and
restart; damaged evidence and unauthorized/substitution requests;
ordinary project rejection. Expected RED: missing routes. Tests use
actual recognition, GP, database and filesystem; failure injections
only at media processing/registration boundaries. Additional checks
required for occupied paths, unrelated media, undo/redo, actual job
submission interruption, post-registration lost response, source
tampering and malformed history. No UI change or implementation yet.

## A6b2b2 implementation candidate

RED 49083612213: Ubuntu 250 passed, five failed on absent media routes
(404/missing status), Windows pytest cancelled. Adapter 49083612274
passed. Implement two experimental routes using existing local access
and empty-request checks, with no change to preview commit or legacy
media routes. Under Projects.lock verify initial bundle on explicit
prepare; bounded exact WAV read and matching origin on status. Fixed
UUID5 for the first attachment, explicit marker and exact source bytes
for reuse (including restored copies). Original source remains separate.
Exclusive directory/file creation, fsync before recording asset, reuse
existing MediaJobs for FFmpeg. Existing marked asset without active
job may be retried; an already ready asset with source hash, audio
file and completed job is not reimported. Non-media jobs block new
preparation as before. Cancelled worker still unwinding is busy.
Undo does not silently reattach: history, request key or occupied
destination block automatic registration. A pre-registration orphan
is preserved and requires recovery, not automatically adopted.
No request-body authority, no new score changes, no new media worker.
Status does not validate full ledger on every poll; it validates
origin WAV/copy and derived audio file presence, not acoustic fidelity
or derived audio digest. Full bundle validated on explicit POST.
No cross-process protection, hard-link/tamper threat beyond cooperative
local store, or crash durability claim. Existing worker submission gap
after queued record remains a follow-up probe, as do undo/redo, restored
asset replay, linked/occupied paths, damaged copies and cancelled
worker races. Current candidate not yet GREEN. No UI changed.

## A6b2b3 — Unified UX, first browser RED contract

Separate research/partial-draft-ux-a6b2b branch from media candidate
bc307a1b68aa09947ae342c795a3fa04caa257f9. Media CI 49083902089
was in progress when this contract was prepared; no promotion before
its full GREEN. Adapter and Ruff passed. Existing AudioDraft.tsx uses
base64 GP + browser reupload; main.tsx openAudioDraft separately imports
both. Reuse existing workspace, notes editor, waveform and media
revision watermark rather than creating a second editor.

UI/UX decision: retain legacy audio draft default; explicit accessible
checkbox "Сохранять музыкальные свидетельства (эксперимент)" opts in.
Keep the same file, BPM and tuning fields. Render retained note and
excluded observation counts with the separate warning about potentially
unrecognized sounds. No confidence percentage. Primary open action
commits exact prepared ID, then opens the committed project even if
preparation of the original recording fails. One gesture, two effects
with distinct statuses. No raw GP/ledger transfer and no upload again.
On lost commit response, GET same preview status once; open if
committed, otherwise retain explicit recovery state and same ID, no
automatic new preview or publication. Do not reset a potentially
committed ID into a new operation without user acknowledgement.

Workspace has a named region "Исходная запись черновика", text status
of publication and playback, and "Подготовить сохранённую запись"
action when retry is needed. Reopening a project only checks status;
does not restart failed/undone imports. Reuse existing job/event and
revision synchronization; derive ready from server evidence and current
snapshot, not local click. Keep score available during media failure.
Disable duplicate commands, expose keyboard-accessible controls, use
text rather than color alone, status announcements and adjacent errors.
Keep existing legacy tests/behavior. No new theme. Static UI/UX skill
guidance applied; no visual or screen-reader acceptance yet.

Three new E2E tests use real WAV recognition, GP, publication and FFmpeg:
exact server-owned project and source bytes with no legacy uploads,
lost commit response after actual server commit (intercept only response),
and failed media request followed by retry on the already saved project.
No route mock claims to produce real musical output. Existing helper
adds opt-in argument; legacy calls unchanged. Test-only commit, expected
RED is missing experimental toggle. Further tests needed for expired
preview, input invalidation, delayed refresh, concurrent navigation,
undo/redo and unavailable evidence. No UI implementation yet.

## A6b2b3 implementation candidate

Media candidate bc307a1b68aa09947ae342c795a3fa04caa257f9 passed
Workstation 49083902089 (255 Python tests per OS, 32 browser tests),
adapter 49083902103 and repeat Workstation 49084065624.
Browser RED a9732ebe85fc3c7260184001dd7f3c58f19fe545:
49084074726 passed 255 Python per OS and 32 existing E2E, failed
all three new E2E at missing opt-in checkbox; adapter passed.
Implement opt-in inside existing AudioDraft, preserve default and
legacy handlers. Keep server summary and opaque ID, no raw GP in
research path. Commit once, query same ID after failed response,
validate exact committed ID before opening. Session storage holds
only pending ID until open succeeds; on unresolved outcome lock
input/prepare, allow explicit same-ID check/retry or acknowledged
abandonment (project may already exist). No automatic new commit.
A reload can recover the ID within the same browser session; no
cross-browser or multi-tab recovery guarantee.

Open saved project even if separate media request fails. Fetch jobs
before project refresh and remember completed revision watermark;
reuse existing SSE handling and score editor. Named OriginalRecording
region reports server status plus matching ready asset in current
snapshot, exposes explicit prepare/retry and status refresh.
No automatic retry on re-open. Keep original source distinct from
derived playback; no claim of recognition correctness. Existing
CSS tokens, keyboard labels, text status and 44px action targets,
no theme changes. No accessibility or visual acceptance yet.
Candidate CI pending; additional failure/navigation probes and
user pilot required. No production promotion or main changes.

### Compile gate correction

Workstation 49085623915 (4a87aa85b54eba7529d63706f70b8480d806042d):
Ubuntu 255 Python passed, TypeScript build failed TS18047 in
OriginalRecording.tsx:16. Windows cancelled, GP adapter passed.
Use the direct optional-chain discriminant guard on status before
accessing the asset ID inside the callback. Preserve readiness
semantics and all tests; do not use a non-null assertion or disable
strict mode. Browser tests did not run. Corrected candidate requires
full CI; no GREEN claim.
