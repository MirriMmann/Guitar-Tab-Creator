# A6b — durable draft package (design candidate; no implementation)

Base e1933d786b884af04527af71daa8e4dfa8251b18, A6a validation pending.
Do not promote A6a/A5 or merge this branch until pinned test and corpus
gates pass. Revision-sync fix 66ed6ca is separately verified and not
included here. A5 precision remains below the original A3 absolute gate.

## Actual storage boundaries inspected

- project.py Projects.create writes original.gp, initializes the database
  and revision-zero history in a newly allocated directory. Projects.list
  enumerates directories with project.sqlite. Undo/redo restores entire
  JSON state; immutable provenance must be present in every history state.
- api.py preview_audio_draft is bounded by draft_lock, WAV size and existing
  session middleware. POST /audio-draft is read-only with respect to projects.
  new_project accepts GP bytes and start_asset later imports a separate
  recording. Neither currently establishes a durable evidence relationship.
- apps/web/src/AudioDraft.tsx retains GP bytes and File in browser memory;
  explicit Open calls the parent callback. This browser must not become an
  authority for analysis evidence.
- backup.py export_backup includes ordinary project files except listed cache,
  export, backup and temporary paths; it hashes each entry. restore_backup
  extracts into staging, verifies manifest/file bytes, checks SQLite, rewrites
  project IDs in current state/history and certain analysis JSONs, then
  publishes a new directory. Manifest hashes detect inconsistency, not forgery.
- maintenance.py clean_storage removes named cache folders or explicitly
  selected projects, guarded by revision, job status and path/link checks.
  Draft evidence is not cache.
- migrations.py currently accepts v1/v2; prefer optional immutable state
  metadata and versioned ledger rather than a database migration in A6b1.

## Chosen storage contract (A6b1, internal only)

Create a new research storage entry point for server-owned validated
(WAV bytes, initial GP bytes, canonical A6a ledger bytes). It must
revalidate decode_ledger before publication. Reimport the GP using the
existing adapter; do not accept an externally supplied score or arbitrary
file paths. Use fixed names original.gp, evidence/original.wav,
evidence/partial-draft-ledger.json. Include a small immutable provenance
record in revision-zero state and history: schema, ledger SHA-256,
recording SHA-256, initial GP SHA-256, explicit provisional origin.
Do not duplicate the ledger into every history state. Current note IDs
are not ledger observation IDs. No mapping across edits in A6b1.

Build in an isolated same-volume staging location beneath the project
root, not in a visible project directory. Reuse or narrowly refactor
the existing initialization logic; validate all bytes, commit/close
SQLite and verify the staged bundle before publishing. Stage directories
must not participate in ordinary project list or cleanup; check path
bounds, symlinks/junctions and collision behavior. A same-volume rename
is the visibility boundary, with no overwrite of an existing project
and the store lock held during publication. Never claim that rename alone
guarantees power-loss durability. Define file and directory fsync policy
where supported, interrupted staging recovery and Windows limitations
before promising crash durability.

Any failure before publication: no new visible project; preserve unrelated
projects and original input. Only remove staging owned by this attempt
after verified containment; if cleanup fails report the orphan, do not
silently delete unrelated folders. After publication, response loss is an
ambiguous outcome, not permission to create duplicates. A future API must
provide a stable request identity, status lookup and replay rules.

The recording in evidence/original.wav is not a ready media asset.
A6b1 does not introduce a job or alter playback. In A6b2 the existing
media pipeline may attach a verified copy of those exact bytes (bounded
extra storage <= 11 MiB). Avoid destructive movement of evidence and
never use an unrelated ready asset as original. If preparation fails,
the saved draft and source survive; label the recording not prepared
and permit explicit recovery. No additional user file chooser.
Evaluate later whether safe shared storage is worthwhile.

## Backup and reopen

Use the same immutable origin digests on a restored copy; bind the
project association by the containing validated project state, not by
rewriting canonical ledger bytes. Restore changes the project ID, not
the initial GP or source identity. Validate the evidence metadata in
current state and every history snapshot, require fixed files and exact
digests, revalidate ledger against GP/WAV before publishing restore.
Existing non-ledger projects remain valid. If evidence is missing or
corrupt on reopen, keep score accessible and report evidence unavailable;
never replace with an empty ledger or say all notes are confirmed.
Corrupt declared bundles in imported backups are refused before
publication. Do not claim protection from a malicious local operator
able to rewrite every file and checksum. No signature/authentication
or verified acoustic provenance is provided by these hashes.

## Test-first acceptance sequence

A6b1 RED: valid staged publication, restart/reopen, no visible partial
project during injected failures after each write, invalid ledger/audio/
GP rejection, no overwrite, ordinary GP creation unchanged, and original
bytes preserved. Exercise actual SQLite and filesystem, real GP fixture.
Revision-zero metadata must survive edits, undo/redo and backup/restore;
test missing evidence, changed digest, wrong history metadata and cache
cleanup preserving evidence. Explicitly test Windows path and rename
semantics in CI; no false claim of crash/power-loss testing.
No changes to existing write authority or accepted proposals.
Add bounded read-only evidence status projection; no huge ledger in
normal GET /projects response. No API or frontend in A6b1.

A6b2 (after A6b1 GREEN): maintain a bounded server-owned preview bundle
with opaque request identity, expiry and explicit open/commit action.
Compare alternatives (recompute on explicit open vs bounded server
preview) using measured latency and memory. Browser sends identity,
not trusted GP/ledger JSON. No preview project writes. Keep existing
Host/Origin/session protections and processing lock, test duplicate
click, expired preview, wrong identity, lost response and media failure.
Do not introduce new open endpoint until identity/recovery semantics
are specified. Do not expose this research feature as generally reliable.

## Product UX contract

One action to open a provisional draft, one visible progress state,
and score-centered review. "N unresolved observations" counts actual
excluded observations, not missing true notes; separate from unknown
unrecognized sound. Display text/icon status for ready, preparing,
unavailable and retryable media; no color-only state or success before
storage publication. If the evidence is unavailable, allow ordinary
score work, do not hide the user's music or re-run analysis automatically.
Keep technical hashes and JSON behind details. No acceptance claim until
measured musician task-time and correction quality.

Design choices: fixed immutable source copy instead of third untracked
browser write; staged publication instead of extending the existing
two-request workflow; internal storage first instead of new public API.
Tradeoff: bounded duplication of WAV bytes and extra GP validation.
These are proposed constraints, not completed implementation or
independent security review. A6a and product pilot outcomes remain gates.

## A6a observed gate and stabilization integration

A6a at e1933d786b884af04527af71daa8e4dfa8251b18: research CI
49076905096 passed 27/27 tests and all 24 frozen GuitarSet recordings.
1724 observations (1634 retained, 90 excluded); every per-track count
preserved; total ledger bytes 2222881, maximum 149099. Workstation
49076905124 passed 212 Python tests per OS and 31 browser tests.
A second Workstation run 49077003286 at the same SHA failed the known
saved-analysis-own-recording E2E test (30 passed); Windows passed.
A5 remains research-only; no independent user or generalization claim.
Integrate the exact four files from the previously verified revision-sync
fix 66ed6ca22872071c7725256283a12b0bad44c78c, after checking all four
preimages equal the common A5 base. This is a research-branch-only
content integration, not an upstream merge. Combined CI pending.

## A6b1 RED contract

Internal functions create_draft_project(store, wav, gp, ledger, name)
and evidence_status(store, project_id). Metadata key draft_evidence
contains schema partial-draft-origin-a6b.v1, provisional=true, and
audio_sha256/gp_sha256/ledger_sha256. Status available reports counts
only; unavailable omits counts; not_applicable denotes ordinary GP.
All statuses have write_authority=false. No public endpoint.
Test-only stub and 16 parameterized scenarios exercise actual GP
rendering, SQLite, bytes, restart, ordinary project, edit/undo/redo,
cache cleanup, backup/restore, missing and changed evidence, and
prepublication filesystem failures. The injected Path.write_bytes
failure is after the real write; publication implementation must use
that bounded write seam for these three files. Restore tests deliberately
recompute the outer archive manifest to demonstrate that it cannot
substitute for the immutable origin binding. Do not weaken existing
tests. Subsequent slices must add explicit rename/ID collision,
SQLite-write failure, history mismatch and interrupted staging recovery
checks; power-loss durability remains unverified. No actual persistent
publication implementation yet.

## A6b1 implementation candidate

Combined CI 49077681138 passed 212 Python tests per OS and 32 browser
tests. RED 49077741987: Ubuntu 212 passed, 16 failed on the stub,
Windows cancelled. Adapter passed.

Reuse Projects.create inside an isolated .draft-stage-* root, so ordinary
project initialization is unchanged. Store provenance in the single
initial project/history rows before visibility, re-read and verify the
three fixed files against canonical ledger and metadata, close SQLite
and fsync owned files. Rename the nested UUID directory under the
original store lock after checking the destination does not exist.
This lock covers a single Projects instance, not concurrent independent
processes or a hostile local filesystem actor; no cross-process
no-replace guarantee claimed. Directory fsync and power-loss guarantees
are deferred. On prepublication failure remove only the owned stage
after containment and identity checks; after publication, cleanup
failure is logged without misreporting the successful create. Abrupt
process death can leave an orphan stage; it is not automatically
published or deleted. No recovery scanner yet.

Read-only evidence_status distinguishes not_applicable, available
(counts only), and unavailable. Revalidates the actual initial files
rather than current score; ordinary score access is unchanged.
Restore validates origin consistency across every history row and
revalidates the package before final publication, even if the archive
manifest is internally consistent. Existing backup export remains
unchanged, and may preserve damaged evidence for recovery. No new
public HTTP API, playback preparation, request replay, schema
migration or UI. Remaining tests: actual rename/ID collisions,
SQLite-write failures, corrupted history, interrupted stage recovery,
cross-process interference, power loss, and worst-case ledger size.
Candidate has not passed GREEN yet.

## A6b1 follow-up fault probes (test only)

Add seven scenarios without changing the candidate implementation:
rename failure, destination UUID collision, staged SQLite creation
failure, restart with abandoned nested stage, restore with a divergent
history origin, and restore with all origin fields equally malformed
(null/list). The latter two distinguish shape validation from equality:
matching invalid metadata must raise ValueError rather than leak an
AttributeError. This is a static finding until RED is observed. The
backup fixtures recompute the archive manifest, not any trusted source.
No changes to prior acceptance assertions. The orphan fixture proves
only invisibility and cache-cleanup preservation, not automatic recovery
or a real process interruption. A filesystem error injection is not a
power-loss test. Pinned original implementation CI is separately tracked.

## A6b1 observed GREEN and fault-probe RED

Implementation 3e3331856c34f9ee0bb974dea2b24c5ae7ef912e:
Workstation 49079148633 passed on Ubuntu and Windows, each with 228
Python tests; Ubuntu 32 browser tests passed. Adapter 49079148576 passed.
Follow-up 75612a9cdce3b7aaca54ac9d01412e73a11c9959:
Workstation 49079394858 Ubuntu 233 passed, two failed exactly as predicted
(all_null/all_list: AttributeError on historical draft_evidence.get).
Windows cancelled, adapter passed. Five other fault probes passed.
Fix: reject malformed declared current origin before comparing history
or accessing its fields. No test changed, no checks removed. History
comparison and full bundle validation still required. This prevents
the observed uncontrolled exception, not arbitrary corruption or
forgery. Corrected full CI pending.
