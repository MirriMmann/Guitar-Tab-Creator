import { model, settings, toAlphaString } from '../src/adapter.mjs';

const { Score, Track, Staff, Tuning, MasterBar, Bar, Voice, Beat, Note, BendPoint, Automation, SlideOutType, VibratoType } = model;

function addTrack(score, name, tuning, capo, channel) {
  const track = new Track();
  track.name = name;
  track.shortName = name === 'Lead' ? 'Ld' : 'Ref';
  track.playbackInfo.primaryChannel = channel;
  track.playbackInfo.secondaryChannel = channel + 1;
  track.playbackInfo.program = 25;
  score.addTrack(track);
  const staff = new Staff();
  staff.stringTuning = new Tuning('', tuning);
  staff.capo = capo;
  track.addStaff(staff);
  return staff;
}

function addBar(staff, specifications) {
  const bar = new Bar();
  staff.addBar(bar);
  const voice = new Voice();
  bar.addVoice(voice);
  for (const spec of specifications) {
    const beat = new Beat();
    beat.isEmpty = false;
    beat.duration = spec.duration ?? 4;
    beat.dots = spec.dots ?? 0;
    beat.text = spec.text ?? '';
    voice.addBeat(beat);
    if (spec.rest) continue;
    const note = new Note();
    note.string = toAlphaString(spec.string ?? 1);
    note.fret = spec.fret ?? 0;
    note.isTieDestination = spec.tie ?? false;
    note.slideOutType = spec.slide ?? SlideOutType.None;
    note.isHammerPullOrigin = spec.hammer ?? false;
    note.vibrato = spec.vibrato ?? VibratoType.None;
    for (const [offset, value] of spec.bend ?? []) note.addBendPoint(new BendPoint(offset, value));
    beat.addNote(note);
  }
  return bar;
}

export function createReferenceScore() {
  const score = new Score();
  score.title = 'Guitar Tab Refiner - Stage 0';
  score.subTitle = 'Original compatibility exercise';
  score.artist = 'Guitar Tab Refiner';
  score.music = 'Guitar Tab Refiner';
  score.copyright = 'Original test fixture created for this project';
  for (let i = 0; i < 7; i++) {
    const bar = new MasterBar();
    bar.timeSignatureNumerator = i === 6 ? 3 : 4;
    bar.timeSignatureDenominator = 4;
    if (i === 0 || i === 6) bar.tempoAutomations.push(Automation.buildTempoAutomation(false, 0, i === 0 ? 100 : 120, 2));
    score.addMasterBar(bar);
  }
  const lead = addTrack(score, 'Lead', [64, 59, 55, 50, 45, 40], 2, 0);
  addBar(lead, [
    { fret: 0, text: 'Capo 2: open e = F#4 (MIDI 66)' },
    { fret: 12, text: 'e12 = F#5 (MIDI 78)' },
    { string: 2, fret: 14, bend: [[0, 0], [60, 2]], text: 'Half-step bend: 100 cents' },
    { string: 2, fret: 14, bend: [[0, 0], [60, 4]], text: 'Whole-step bend: 200 cents' },
  ]);
  addBar(lead, [
    { string: 3, fret: 7, slide: SlideOutType.Shift, text: 'Shift slide 7 -> 9' },
    { string: 3, fret: 9 },
    { string: 2, fret: 5, slide: SlideOutType.Legato, text: 'Legato slide 5 -> 7' },
    { string: 2, fret: 7 },
  ]);
  addBar(lead, [
    { fret: 5, text: 'Tie 5 -> 5' }, { fret: 5, tie: true },
    { string: 2, fret: 5, hammer: true, text: 'Hammer-on 5 -> 7' }, { string: 2, fret: 7 },
  ]);
  addBar(lead, [
    { string: 2, fret: 7, hammer: true, text: 'Pull-off 7 -> 5' }, { string: 2, fret: 5 },
    { fret: 7, vibrato: VibratoType.Slight, duration: 2, text: 'Vibrato' },
  ]);
  addBar(lead, [{ fret: 8, duration: 2, dots: 1 }, { fret: 8, text: 'Tie across barline' }]);
  addBar(lead, [{ fret: 8, tie: true }, { rest: true }, { fret: 3, duration: 2 }]);
  addBar(lead, [{ fret: 5, duration: 4, dots: 1 }, { fret: 7, duration: 8 }, { rest: true }]);
  const reference = addTrack(score, 'Reference Drop D', [64, 59, 55, 50, 45, 38], 0, 2);
  for (const fret of [0, 12]) {
    addBar(reference, [1, 2, 3, 4].map((string) => ({ string, fret })));
    addBar(reference, [5, 6].map((string) => ({ string, fret, duration: 2 })));
  }
  for (let i = 4; i < 7; i++) addBar(reference, [{ rest: true, duration: i === 6 ? 2 : 1, dots: i === 6 ? 1 : 0 }]);
  score.finish(settings());
  return score;
}

export function createComplexBendScore() {
  return createBendScore([[0, 0], [12, 2], [24, 4], [36, 2], [48, 4], [60, 0]]);
}

export function createBendScore(points) {
  const score = createReferenceScore();
  const note = score.tracks[0].staves[0].bars[0].voices[0].beats[2].notes[0];
  note.bendPoints = null;
  note.maxBendPoint = null;
  for (const [offset, value] of points) {
    note.addBendPoint(new BendPoint(offset, value));
  }
  score.finish(settings());
  return score;
}
