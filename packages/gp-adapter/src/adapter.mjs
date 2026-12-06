import { isDeepStrictEqual } from 'node:util';
import { Settings, exporter, importer, model } from '@coderline/alphatab';

export const settings = () => new Settings();

// Domain numbering: 1 = highest/thinnest string. alphaTab: 1 = lowest string.
export function toDomainString(alphaString, stringCount = 6) {
  if (!Number.isInteger(alphaString) || alphaString < 1 || alphaString > stringCount) {
    throw new RangeError(`Invalid alphaTab string: ${alphaString}`);
  }
  return stringCount + 1 - alphaString;
}

export const toAlphaString = toDomainString;
export const loadGp = (bytes, options = settings()) => importer.ScoreLoader.loadScoreFromBytes(new Uint8Array(bytes), options);

export function* notesOf(score) {
  for (const track of score.tracks) for (const staff of track.staves) {
    for (const bar of staff.bars) for (const voice of bar.voices) {
      for (const beat of voice.beats) for (const note of beat.notes) yield note;
    }
  }
}

// Positional addresses are for stage-0 comparisons only, never persistent event UUIDs.
export function noteAddress(note) {
  if (!note) return null;
  const beat = note.beat;
  const voice = beat.voice;
  const bar = voice.bar;
  const staff = bar.staff;
  return [staff.track.index, staff.index, bar.index, voice.index, beat.index, note.index].join('/');
}

const pick = (object, keys) => Object.fromEntries(keys.map((key) => [key, object[key] ?? null]));
const automation = (a) => pick(a, ['type', 'value', 'ratioPosition', 'isLinear', 'text']);
// Compare piecewise-linear curves, ignoring duplicate/collinear control points
// and floating-point noise below 1e-9 of a note / cent. Raw curves stay intact.
export function bendSnapshot(points) {
  const result = [];
  for (const point of points ?? []) {
    const p = { position: Number((point.offset / 60).toFixed(9)), cents: Number((point.value * 50).toFixed(9)) };
    const previous = result.at(-1);
    if (previous?.position === p.position && previous.cents === p.cents) continue;
    result.push(p);
    while (result.length >= 3) {
      const [a, b, c] = result.slice(-3);
      const cross = (b.position - a.position) * (c.cents - a.cents) - (c.position - a.position) * (b.cents - a.cents);
      if (a.position < b.position && b.position < c.position && Math.abs(cross) < 1e-6) result.splice(-2, 1);
      else break;
    }
  }
  return result;
}

export function semanticSnapshot(score) {
  return {
    metadata: pick(score, ['title', 'subTitle', 'artist', 'album', 'words', 'music', 'copyright', 'tab', 'instructions', 'notices']),
    masterBars: score.masterBars.map((bar) => ({
      ...pick(bar, ['timeSignatureNumerator', 'timeSignatureDenominator', 'isAnacrusis', 'isFreeTime', 'isRepeatStart', 'repeatCount', 'alternateEndings', 'tripletFeel']),
      tempo: bar.tempoAutomations.map(automation),
    })),
    tracks: score.tracks.map((track) => ({
      name: track.name,
      shortName: track.shortName,
      playback: pick(track.playbackInfo, ['program', 'primaryChannel', 'secondaryChannel', 'volume', 'balance', 'isMute', 'isSolo']),
      staves: track.staves.map((staff) => ({
        ...pick(staff, ['capo', 'transpositionPitch', 'displayTranspositionPitch', 'isPercussion']),
        tuning: [...staff.tuning],
        bars: staff.bars.map((bar) => ({
          ...pick(bar, ['clef', 'clefOttava', 'keySignature', 'keySignatureType']),
          // GP may pad a bar with empty voices; preserve indexes of voices with content.
          voices: bar.voices.filter((v) => !v.isEmpty).map((voice) => ({
            index: voice.index,
            beats: voice.beats.map((beat) => ({
              ...pick(beat, ['duration', 'dots', 'tupletNumerator', 'tupletDenominator', 'isRest', 'isEmpty', 'graceType', 'isLegatoOrigin', 'dynamics']),
              text: beat.text || null,
              startTicks: beat.displayStart,
              durationTicks: beat.displayDuration,
              automations: beat.automations.map(automation),
              whammy: bendSnapshot(beat.whammyBarPoints),
              notes: beat.notes.map((note) => ({
                address: noteAddress(note),
                string: note.isStringed ? toDomainString(note.string, staff.tuning.length) : null,
                fret: note.isStringed ? note.fret : null,
                midi: note.realValue,
                ...pick(note, ['isTieDestination', 'isHammerPullOrigin', 'isSlurDestination', 'slideInType', 'slideOutType', 'vibrato', 'isPalmMute', 'isLetRing', 'isDead', 'isGhost', 'isStaccato', 'harmonicType', 'harmonicValue', 'accentuated', 'dynamics']),
                tieOrigin: noteAddress(note.tieOrigin),
                tieDestination: noteAddress(note.tieDestination),
                slideTarget: noteAddress(note.slideTarget),
                hammerPullDestination: noteAddress(note.hammerPullDestination),
                slurDestination: noteAddress(note.slurDestination),
                bend: bendSnapshot(note.bendPoints),
              })),
            })),
          })),
        })),
      })),
    })),
  };
}

export function differences(expected, actual, path = '$') {
  if (isDeepStrictEqual(expected, actual)) return [];
  if (expected === null || actual === null || typeof expected !== 'object' || typeof actual !== 'object') {
    return [{ path, expected, actual }];
  }
  const keys = new Set([...Object.keys(expected), ...Object.keys(actual)]);
  return [...keys].flatMap((key) => differences(expected[key], actual[key], `${path}.${key}`));
}

export function exportGp(score) {
  // The exporter can silently drop/simplify unsupported constructions. Reject any
  // measured semantic loss rather than claiming a successful conversion.
  const before = semanticSnapshot(score);
  const bytes = new exporter.Gp7Exporter().export(score, settings());
  const after = semanticSnapshot(loadGp(bytes));
  const changes = differences(before, after);
  if (changes.length) {
    const error = new Error(`GP7 export changes ${changes.length} semantic field(s); first: ${changes[0].path}`);
    error.differences = changes;
    throw error;
  }
  return bytes;
}

// Exposed only to the probe so known library limitations can be recorded.
export const probeExportGp = (score) => new exporter.Gp7Exporter().export(score, settings());
export { model };
