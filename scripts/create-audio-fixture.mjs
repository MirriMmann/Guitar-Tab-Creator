// Own deterministic exercise, shared by integration and browser tests.
import {writeFileSync,mkdirSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import {model,settings,exportGp,toAlphaString} from '../packages/gp-adapter/src/adapter.mjs';
const s=new model.Score();s.title='Audio baseline exercise';
const master=new model.MasterBar();master.tempoAutomations.push(model.Automation.buildTempoAutomation(false,0,120,2));s.addMasterBar(master);
const bass=process.argv.includes('--bass');
const tuning=bass?[43,38,33,28]:[64,59,55,50,45,40];
for(const [i,name] of ['Lead','Preserved reference'].entries()){
  const t=new model.Track();t.name=name;t.playbackInfo.primaryChannel=i*2;t.playbackInfo.secondaryChannel=i*2+1;s.addTrack(t);
  const staff=new model.Staff();staff.stringTuning=new model.Tuning('',tuning);t.addStaff(staff);
  const bar=new model.Bar();staff.addBar(bar);const voice=new model.Voice();bar.addVoice(voice);
  for(const fret of (i===0?(process.argv.includes('--expressive')?[0,3,5,7]:[2,3,5,7]):[0,0,0,0])){const beat=new model.Beat();beat.isEmpty=false;beat.duration=4;voice.addBeat(beat);const note=new model.Note();note.string=toAlphaString(i===0?1:tuning.length,tuning.length);note.fret=fret;beat.addNote(note);}
}
s.finish(settings());const target=resolve(process.argv[2]||'artifacts/stage2/audio-draft.gp');mkdirSync(dirname(target),{recursive:true});writeFileSync(target,exportGp(s));
