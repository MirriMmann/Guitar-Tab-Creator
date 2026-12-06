import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { cpus, platform, release } from 'node:os';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import {
  differences, exportGp, loadGp, notesOf, probeExportGp, semanticSnapshot, settings,
} from '../packages/gp-adapter/src/adapter.mjs';
import { createBendScore, createComplexBendScore, createReferenceScore } from '../packages/gp-adapter/test/reference-score.mjs';
import { fixturePath, manifest, root, verifyFixture } from './fetch-fixtures.mjs';
import { verifyGp7Resaves } from './verify-gp7-resave.mjs';

const output = new URL('artifacts/stage0/', root);
const hash = (bytes) => createHash('sha256').update(bytes).digest('hex');
const knownLosses = new Map([
  ['guitarpro5/bends.gp5', /\.bend\./],
  ['guitarpro5/effects.gp5', /\.(bend|whammy|automations)\./],
]);

async function main() {
  await mkdir(output, { recursive: true });
  const packageInfo = JSON.parse(await readFile(new URL('node_modules/@coderline/alphatab/package.json', root), 'utf8'));
  const lock = JSON.parse(await readFile(new URL('package-lock.json', root), 'utf8'));
  const report = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    environment: { node: process.version, platform: platform(), osRelease: release(), cpu: cpus()[0]?.model, alphaTab: packageInfo.version },
    dependencyIntegrity: lock.packages['node_modules/@coderline/alphatab'].integrity,
    comparison: 'Declared fields in semanticSnapshot; not full lossless GP support. Empty voices ignored; empty text normalized; duplicate/collinear bend points normalized; coordinates rounded to 1e-9.',
    independentApplications: {
      desktopGuitarPro: await verifyGp7Resaves(),
      mobileGuitarPro: 'pending', songsterrPrivateImport: 'not tested',
    },
    localCases: [],
    upstream: { repository: manifest.repository, ref: manifest.ref, cases: [] },
  };
  const reference = createReferenceScore();
  const referenceBytes = exportGp(reference);
  await writeFile(new URL('reference.gp', output), referenceBytes);
  report.localCases.push({ name: 'reference', status: 'preserved', tracks: 2, bars: 7, notes: [...notesOf(reference)].length, sha256: hash(referenceBytes) });

  const edited = loadGp(referenceBytes);
  [...notesOf(edited)][0].fret = 3;
  edited.finish(settings());
  assert.deepEqual(semanticSnapshot(edited).tracks[1], semanticSnapshot(reference).tracks[1]);
  const editedBytes = exportGp(edited);
  await writeFile(new URL('edited.gp', output), editedBytes);
  report.localCases.push({ name: 'one-note edit; other track retained', status: 'preserved', sha256: hash(editedBytes) });

  const complex = createComplexBendScore();
  const complexDifferences = differences(semanticSnapshot(complex), semanticSnapshot(loadGp(probeExportGp(complex))));
  assert.ok(complexDifferences.length > 0 && complexDifferences.every((d) => /\.bend\./.test(d.path)));
  assert.throws(() => exportGp(complex));
  report.localCases.push({ name: 'six-point bend', status: 'known loss; checked export blocked', differences: complexDifferences });

  const releaseScore = createBendScore([[0, 0], [30, 4], [60, 0]]);
  const releaseBytes = exportGp(releaseScore);
  await writeFile(new URL('bend-release.gp', output), releaseBytes);
  report.localCases.push({ name: 'bend-release', status: 'preserved', sha256: hash(releaseBytes) });
  const asymmetricScore = createBendScore([[0, 0], [20, 2], [40, 4], [60, 0]]);
  assert.throws(() => exportGp(asymmetricScore));
  report.localCases.push({ name: 'unequal middle heights in four-point bend', status: 'known loss; checked export blocked' });

  for (const file of manifest.files) {
    let bytes;
    try { bytes = await readFile(fixturePath(file)); }
    catch (error) {
      if (error.code === 'ENOENT') throw new Error(`Missing ${file.name}; run npm run fixtures:fetch first. No fixtures are skipped.`);
      throw error;
    }
    verifyFixture(bytes, file);
    const score = loadGp(bytes);
    const rawExport = probeExportGp(score);
    const changes = differences(semanticSnapshot(score), semanticSnapshot(loadGp(rawExport)));
    const expectedLoss = knownLosses.get(file.name);
    if (expectedLoss) {
      assert.ok(changes.length > 0, `${file.name}: limitation changed; review and update report`);
      assert.ok(changes.every((d) => expectedLoss.test(d.path)), `${file.name}: unexpected new loss`);
      assert.throws(() => exportGp(score));
    } else {
      assert.deepEqual(changes, [], `${file.name}: new semantic difference`);
      exportGp(score);
    }
    const caseOutput = `${file.name.replaceAll('/', '--')}.gp`;
    // Known-loss results are kept for diagnosis, never labelled approved exports.
    await writeFile(new URL(caseOutput, output), rawExport);
    report.upstream.cases.push({
      name: file.name, inputSha256: hash(bytes), inputGitBlobSha1: file.git_blob_sha1,
      outputSha256: hash(rawExport), tracks: score.tracks.length, notes: [...notesOf(score)].length,
      status: expectedLoss ? 'known differences; checked export blocked' : 'preserved', differences: changes,
    });
    console.log(`${expectedLoss ? 'BLOCKED (known)' : 'PASS'} ${file.name} (${changes.length} differences)`);
  }

  // Exercise the actual CLI failure path with a GP5 input that retains its complex curve.
  const cli = fileURLToPath(new URL('../packages/gp-adapter/src/cli.mjs', import.meta.url));
  const rejectedOutput = new URL(`must-not-exist-${process.pid}.gp`, output);
  assert.equal(existsSync(rejectedOutput), false);
  const rejected = spawnSync(process.execPath, [cli, 'roundtrip', fileURLToPath(fixturePath(manifest.files.find((f) => f.name === 'guitarpro5/bends.gp5'))), fileURLToPath(rejectedOutput)], { encoding: 'utf8' });
  assert.equal(rejected.status, 1);
  assert.match(rejected.stderr, /GP7 export changes/);
  assert.equal(existsSync(rejectedOutput), false);
  report.cliLossGuard = 'passed: nonzero exit, no output created';
  const baseline = JSON.parse(await readFile(new URL('tests/fixtures/stage0/manifest.json', root), 'utf8'));
  for (const file of baseline.files) {
    const bytes = await readFile(new URL(`tests/fixtures/stage0/${file.name}`, root));
    assert.equal(hash(bytes), file.sha256, `Committed sample checksum changed: ${file.name}`);
    const generated = await readFile(new URL(file.name, output));
    assert.deepEqual(semanticSnapshot(loadGp(bytes)), semanticSnapshot(loadGp(generated)), `Committed sample is stale: ${file.name}`);
  }
  report.committedSamples = 'passed: SHA-256 and semantic equivalence to current generator';
  report.summary = {
    preservedUpstreamCases: report.upstream.cases.filter((c) => c.status === 'preserved').length,
    knownDifferenceCases: knownLosses.size,
    automatedProbe: 'passed with explicitly reproduced limitations',
    stage0Acceptance: 'desktop GP7 opening/native re-save checked; listening and mobile verification pending',
  };
  await writeFile(new URL('report.json', output), `${JSON.stringify(report, null, 2)}\n`);
  console.log(`Report: ${fileURLToPath(new URL('report.json', output))}`);
  console.log('Recorded GP7 opening/native re-save checked; listening and mobile acceptance are pending.');
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
