import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { differences, loadGp, semanticSnapshot } from '../packages/gp-adapter/src/adapter.mjs';

const root = new URL('../', import.meta.url);
const folder = new URL('tests/fixtures/stage0/gp7-7.5.2.1609/', root);
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

// Replays comparison of recorded native-app outputs. It does not launch GP7
// and must never be described as a fresh independent application test in CI.
export async function verifyGp7Resaves() {
  const manifest = JSON.parse(await readFile(new URL('manifest.json', folder), 'utf8'));
  const cases = [];
  for (const file of manifest.files) {
    const source = await readFile(new URL(`../${file.sourceFile}`, folder));
    const native = await readFile(new URL(file.nativeFile, folder));
    assert.equal(sha256(source), file.sourceSha256);
    assert.equal(sha256(native), file.nativeSha256);
    const changes = differences(semanticSnapshot(loadGp(source)), semanticSnapshot(loadGp(native)));
    assert.deepEqual(changes, [], `${file.sourceFile}: native GP7 re-save differs`);
    cases.push({ ...file, checkedSemanticDifferences: changes.length });
  }
  return {
    application: manifest.application, version: manifest.version, platform: manifest.platform,
    observationDate: manifest.date, provenance: manifest.provenance,
    opening: manifest.opening, warning: manifest.warning, visualCheck: manifest.visualCheck,
    transport: manifest.transport, listening: manifest.listening, mobile: manifest.mobile,
    cases, status: 'recorded GP7 opening and native re-save verified; listening/mobile pending',
  };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  try {
    const report = await verifyGp7Resaves();
    const output = new URL('artifacts/gp7/', root);
    await mkdir(output, { recursive: true });
    await writeFile(new URL('verification.json', output), `${JSON.stringify(report, null, 2)}\n`);
    console.log(JSON.stringify(report, null, 2));
  } catch (error) { console.error(error); process.exitCode = 1; }
}
