// Single-request, stdin/stdout JSON protocol shared by API and CLI. No HTTP here.
import { readFileSync } from 'node:fs';
import { Settings, LogLevel, model, midi } from '@coderline/alphatab';
import { exportGp, loadGp, noteAddress, notesOf, settings, toAlphaString, toDomainString } from './adapter.mjs';

import {renderAudioDraft} from './audio-draft.mjs';

const fraction = (ticks) => {
  let a = Math.abs(ticks), b = 960;
  while (b) [a, b] = [b, a % b];
  return { num: ticks / (a || 960), den: 960 / (a || 960) };
};

function describe(score) {
  const events = [];
  const diagnostics = [];
  const tracks = score.tracks.map((track) => ({
    index: track.index, name: track.name, string_count: track.staves[0]?.tuning.length ?? 0,
    tuning: [...(track.staves[0]?.tuning ?? [])], capo: track.staves[0]?.capo ?? 0,
    editable: track.staves.length === 1 && [4,5,6].includes(track.staves[0].tuning.length) && !track.isPercussion,
  }));
  for (const track of score.tracks) for (const staff of track.staves) for (const bar of staff.bars) {
    for (const voice of bar.voices) {
      if (voice.isEmpty) continue;
      const actual = voice.beats.reduce((sum, beat) => sum + beat.displayDuration, 0);
      const expected = bar.masterBar.timeSignatureNumerator * 3840 / bar.masterBar.timeSignatureDenominator;
      if (actual !== expected && !(bar.masterBar.isAnacrusis && actual <= expected)) {
        diagnostics.push({ type: 'bar_duration', track: track.index, staff: staff.index, bar: bar.index,
          voice: voice.index, actual: fraction(actual), expected: fraction(expected),
          message: `Такт ${bar.index + 1}, голос ${voice.index + 1}: ${actual / 960} из ${expected / 960} четвертей` });
      }
    }
  }
  for (const note of notesOf(score)) {
    const beat = note.beat, bar = beat.voice.bar, staff = bar.staff;
    if (!note.isStringed || ![4,5,6].includes(staff.tuning.length) || staff.index !== 0) continue;
    events.push({ address: noteAddress(note), track: staff.track.index, bar: bar.index,
      voice: beat.voice.index, beat_index: beat.index, note_index: note.index,
      beat_position: fraction(beat.absoluteDisplayStart), duration_beats: fraction(beat.displayDuration),
      duration: beat.duration, dots: beat.dots, string: toDomainString(note.string,staff.tuning.length), fret: note.fret,
      base_midi: note.realValueWithoutHarmonic, sounding_midi: note.realValue,
      bend_points: (note.bendPoints ?? []).map(p => ({ position: p.offset / 60, cents: p.value * 50 })),
      slide_out: note.slideOutType, slide_target: noteAddress(note.slideTarget),
      tie: note.isTieDestination, tie_origin: noteAddress(note.tieOrigin), tie_destination: noteAddress(note.tieDestination),
      hammer: note.isHammerPullOrigin, vibrato: note.vibrato, palm_mute: note.isPalmMute,
    });
  }
  const tempo = score.masterBars.flatMap(bar => bar.tempoAutomations.map(a => ({
    beat: (bar.start + a.ratioPosition * bar.calculateDuration()) / 960, bpm: a.value,
  }))).sort((a, b) => a.beat - b.beat);
  if (!tempo.length || tempo[0].beat > 0) tempo.unshift({ beat: 0, bpm: score.tempo || 120 });
  return { title: score.title, tracks, events, tempo, diagnostics,
    bar_count: score.masterBars.length, score_json: model.JsonConverter.scoreToJson(score) };
}

function patchScore(score, request) {
  const note = [...notesOf(score)].find(n => noteAddress(n) === request.address);
  if (!note) throw new Error('Нота не найдена');
  const patch = request.patch;
  const family = new Set([note]);
  // A tied chain represents one pitch; never silently break it by editing one end.
  for (const item of family) {
    if (item.tieOrigin) family.add(item.tieOrigin);
    if (item.tieDestination) family.add(item.tieDestination);
  }
  if ('string' in patch || 'fret' in patch) for (const item of family) {
    if ('string' in patch) item.string = toAlphaString(patch.string,item.beat.voice.bar.staff.tuning.length);
    if ('fret' in patch) item.fret = patch.fret;
  }
  if ('duration' in patch) note.beat.duration = patch.duration;
  if ('dots' in patch) note.beat.dots = patch.dots;
  if ('bend_points' in patch) {
    note.bendPoints = null;
    note.maxBendPoint = null;
    note.bendType = model.BendType.None;
    for (const p of patch.bend_points) note.addBendPoint(new model.BendPoint(p.position * 60, p.cents / 50));
  }
  for (const [key, field] of Object.entries({ slide_out: 'slideOutType', tie: 'isTieDestination',
    hammer: 'isHammerPullOrigin', vibrato: 'vibrato', palm_mute: 'isPalmMute' })) {
    if (key in patch) note[field] = patch[key];
  }
  // Rebuild indexes affected by changed strings before deriving ties/slides.
  for (const track of score.tracks) for (const staff of track.staves) for (const bar of staff.bars) {
    for (const voice of bar.voices) for (const beat of voice.beats) {
      beat.noteStringLookup.clear();
      for (const n of beat.notes) if (n.isStringed) {
        if (beat.noteStringLookup.has(n.string)) throw new Error('Две ноты аккорда не могут занимать одну струну');
        beat.noteStringLookup.set(n.string, n);
      }
    }
  }
  const rebuilt = model.JsonConverter.jsonToScore(model.JsonConverter.scoreToJson(score), settings());
  const updated = [...notesOf(rebuilt)].find(n => noteAddress(n) === request.address);
  if (patch.slide_out && !updated.slideTarget) throw new Error('Для слайда нужна следующая нота на той же струне');
  if (patch.tie && !updated.tieOrigin) throw new Error('Для лиги нужна предыдущая нота той же высоты на той же струне');
  if (patch.hammer && !updated.hammerPullDestination) throw new Error('Для hammer-on/pull-off нужна следующая нота на той же струне');
  return rebuilt;
}

async function main(request) {
  const options = new Settings();
  options.core.logLevel = LogLevel.None;
  if (request.action === 'import') {
    return describe(loadGp(Buffer.from(request.data, 'base64'), options));
  }
  if (request.action === 'audio_draft') return {data: renderAudioDraft(request)};
  const score = model.JsonConverter.jsonToScore(request.score_json, options);
  if (request.action === 'patch') return describe(patchScore(score, request));
  if (request.action === 'instrument') {
    const staff = score.tracks[request.track]?.staves[0];
    if (!staff || ![4,5,6].includes(staff.tuning.length) || request.tuning.length!==staff.tuning.length) throw new Error('Нужна гитарная или басовая дорожка с 4–6 струнами; число струн при смене строя сохраняется');
    staff.capo = request.capo;
    staff.stringTuning = new model.Tuning('', request.tuning);
    score.finish(options);
    return describe(score);
  }
  if (request.action === 'describe') return describe(score);
  if (request.action === 'export') {
    const data = exportGp(score);
    return { data: Buffer.from(data).toString('base64') };
  }
  if (request.action === 'midi') {
    const file = new midi.MidiFile();
    const generator = new midi.MidiFileGenerator(score, options, new midi.AlphaSynthMidiFileHandler(file, true));
    generator.generate();
    return { data: Buffer.from(file.toBinary()).toString('base64') };
  }
  throw new Error(`Unknown worker command: ${request.action}`);
}

try {
  const request = JSON.parse(readFileSync(0, 'utf8'));
  const result = await main(request);
  process.stdout.write(JSON.stringify({ ok: true, result }));
} catch (error) {
  process.stdout.write(JSON.stringify({ ok: false, error: error.message, differences: error.differences }));
  process.exitCode = 1;
}
