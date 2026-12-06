import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import {
  differences, exportGp, loadGp, notesOf, probeExportGp, semanticSnapshot,
  settings, toAlphaString, toDomainString,
} from '../src/adapter.mjs';
import { createBendScore, createComplexBendScore, createReferenceScore } from './reference-score.mjs';

const roundtrip = (score) => loadGp(exportGp(score));
const leadNotes = (score) => [...notesOf(score)].filter((n) => n.beat.voice.bar.staff.track.index === 0);

test('all six strings retain independently expected open and octave pitches, Drop D and capo', () => {
  const score = roundtrip(createReferenceScore());
  const lead = leadNotes(score);
  assert.deepEqual(lead.slice(0, 4).map((n) => n.realValue), [66, 78, 75, 75]);
  const reference = [...notesOf(score)].filter((n) => n.beat.voice.bar.staff.track.index === 1);
  assert.deepEqual(reference.map((n) => n.realValue), [64, 59, 55, 50, 45, 38, 76, 71, 67, 62, 57, 50]);
  assert.deepEqual(reference.map((n) => toDomainString(n.string)), [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]);
  assert.equal(score.tracks[0].staves[0].capo, 2);
  assert.equal(score.tracks[1].staves[0].capo, 0);
});

test('string conversion validates numbering rather than confusing unknown with open string', () => {
  for (let domain = 1; domain <= 6; domain++) assert.equal(toDomainString(toAlphaString(domain)), domain);
  for (const invalid of [0, 7, -1, null, 1.5]) assert.throws(() => toDomainString(invalid), RangeError);
});

test('half-step and whole-step bend depths remain 100 and 200 cents', () => {
  const notes = leadNotes(roundtrip(createReferenceScore()));
  assert.equal(Math.max(...notes[2].bendPoints.map((p) => p.value * 50)), 100);
  assert.equal(Math.max(...notes[3].bendPoints.map((p) => p.value * 50)), 200);
  assert.equal(notes[2].realValue, 75); // base pitch remains separate from bend
});

test('shift and legato slides retain type and target on the same string', () => {
  const notes = leadNotes(roundtrip(createReferenceScore()));
  for (const [index, type, target] of [[4, 1, 9], [6, 2, 7]]) {
    assert.equal(notes[index].slideOutType, type);
    assert.equal(notes[index].slideTarget.fret, target);
    assert.equal(notes[index].slideTarget.string, notes[index].string);
  }
});

test('ties within and across bars, hammer-on and pull-off preserve linked notes', () => {
  const score = roundtrip(createReferenceScore());
  const staff = score.tracks[0].staves[0];
  const first = (bar, beat) => staff.bars[bar].voices[0].beats[beat].notes[0];
  assert.equal(first(2, 1).tieOrigin, first(2, 0));
  assert.equal(first(5, 0).tieOrigin, first(4, 1));
  assert.equal(first(2, 2).hammerPullDestination, first(2, 3));
  assert.equal(first(3, 0).hammerPullDestination, first(3, 1));
});

test('rhythm, dots, rests, time signature and tempo changes survive', () => {
  const score = roundtrip(createReferenceScore());
  for (const track of score.tracks) for (const staff of track.staves) {
    for (const bar of staff.bars) {
      const duration = bar.voices[0].beats.reduce((sum, beat) => sum + beat.displayDuration, 0);
      assert.equal(duration, bar.index === 6 ? 2880 : 3840);
    }
  }
  assert.equal(score.tempo, 100);
  assert.equal(score.masterBars[6].tempoAutomations[0].value, 120);
  assert.equal(score.masterBars[6].timeSignatureNumerator, 3);
  assert.equal(score.tracks[0].staves[0].bars[6].voices[0].beats[0].dots, 1);
  assert.equal(score.tracks[0].staves[0].bars[5].voices[0].beats[1].isRest, true);
});

test('editing one lead note keeps all checked fields of other tracks and original bytes', () => {
  const original = exportGp(createReferenceScore());
  const copy = new Uint8Array(original);
  const score = loadGp(original);
  const otherTracks = semanticSnapshot(score).tracks.slice(1);
  leadNotes(score)[0].fret = 3;
  score.finish(settings());
  const edited = roundtrip(score);
  assert.equal(leadNotes(edited)[0].fret, 3);
  assert.equal(leadNotes(edited)[0].realValue, 69);
  assert.deepEqual(semanticSnapshot(edited).tracks.slice(1), otherTracks);
  assert.deepEqual(original, copy);
});

test('complex bend loss is reproduced and checked exporter blocks it', () => {
  const score = createComplexBendScore();
  const raw = loadGp(probeExportGp(score));
  assert.equal(leadNotes(score)[2].bendPoints.length, 6);
  assert.equal(leadNotes(raw)[2].hasBend, false);
  assert.throws(() => exportGp(score), (error) => {
    assert.ok(error.differences.some((d) => d.path.includes('.bend')));
    return true;
  });
});

test('bend-release keeps its curve despite duplicate GPIF midpoint representation', () => {
  const score = createBendScore([[0, 0], [30, 4], [60, 0]]);
  const imported = roundtrip(score);
  assert.deepEqual(semanticSnapshot(imported), semanticSnapshot(score));
});

test('four-point bend with unequal middle heights is blocked when exporter flattens it', () => {
  const score = createBendScore([[0, 0], [20, 2], [40, 4], [60, 0]]);
  assert.throws(() => exportGp(score), (error) => error.differences.some((d) => d.path.includes('.bend')));
});

test('invalid input fails; byte detection does not require a filename extension', () => {
  for (const bytes of [new Uint8Array(), Buffer.from('not a score'), Buffer.from('PK\x03\x04broken zip')]) {
    assert.throws(() => loadGp(bytes));
  }
  assert.equal(loadGp(exportGp(createReferenceScore())).tracks.length, 2);
});

test('semantic comparator catches octave, string, slide target, tie and tempo regressions', () => {
  const original = semanticSnapshot(createReferenceScore());
  const corrupt = structuredClone(original);
  const notes = corrupt.tracks[0].staves[0].bars[0].voices[0].beats[0].notes;
  notes[0].midi += 12;
  notes[0].string = 6;
  corrupt.tracks[0].staves[0].bars[1].voices[0].beats[0].notes[0].slideTarget = null;
  corrupt.tracks[0].staves[0].bars[2].voices[0].beats[1].notes[0].tieOrigin = null;
  corrupt.masterBars[0].tempo[0].value = 999;
  assert.equal(differences(original, corrupt).length, 5);
});

test('CLI supports Unicode and spaces, refuses overwrites and rejects unknown commands', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'tab refiner-'));
  const input = join(directory, 'черновик.data');
  const output = join(directory, 'результат.gp');
  const cli = new URL('../src/cli.mjs', import.meta.url);
  const run = (...args) => spawnSync(process.execPath, [fileURLToPath(cli), ...args], { encoding: 'utf8' });
  try {
    await writeFile(input, exportGp(createReferenceScore()));
    assert.equal(run('inspect', input).status, 0);
    assert.equal(run('roundtrip', input, output).status, 0);
    const before = await readFile(output);
    assert.notEqual(run('roundtrip', input, output).status, 0);
    assert.deepEqual(await readFile(output), before);
    assert.notEqual(run('roundtrip', input, input).status, 0);
    assert.notEqual(run('unknown', input).status, 0);
  } finally {
    assert.equal(dirname(resolve(directory)), resolve(tmpdir()));
    await rm(directory, { recursive: true });
  }
});
