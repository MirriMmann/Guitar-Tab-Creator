# A2 — recording-first workflow with original audio

A1 base 11d124a909b0e0ec62f0e22bed79a39b6b608bd3: workstation CI 48998139265,
174 Python on each OS, 30 browser tests, adapter CI 48998139243 passed.
D4c remains rejected (F1 .56846 vs .71480).

After an explicit open-draft action, create exactly one new GP project,
then submit the same in-memory File selected for the preview to the
existing project media endpoint, using the returned project ID.
No additional file chooser, no server-side preview cache, no API
or DSP change. Use existing media job lifecycle and source persistence.
If source filename has no WAV suffix, use recording.wav for attachment.
If project creation fails, stay in preview. If attachment fails after
project creation, open the saved draft and explain that audio needs
manual attachment/check of media state. Never delete or automatically
recreate a project; two requests are not an atomic transaction.
Response loss after a committed import remains ambiguous; no automatic retry.
Prevent other navigation/drop actions during the short create/attach
operation via existing busy state; preserve ordinary import behavior.
Explicit user action remains the publication boundary. Source upload
uses the existing same-origin local session and byte-preserving storage.
No new dependencies or paths. User can cancel existing media job.
No automatic synchronization beyond existing zero offset/scale defaults.
No audio accuracy improvement claimed.

Tests: actual preview without library write, explicit creation, same
recording bytes from stored source endpoint, ready state and reload;
injected attachment failure with preserved draft and recovery message.
No independent visual/security audit; hosted Playwright only.

Implementation candidate: two existing POSTs with explicit returned ID; on
partial failure, attempt read-only status recovery and distinguish confirmed
empty assets from uncertain attachment state. Busy prevents library buttons
and drop navigation during creation. No automatic retry or rollback. Test-only
revision 017de75b29868f3c9c9932b6744a7794855680ed. Backend code unchanged; full CI pending.
