import {model,settings,exportGp,toAlphaString} from './adapter.mjs';

export function renderAudioDraft(p){
  const integer=(x,a,b)=>Number.isInteger(x)&&x>=a&&x<=b;
  const subdivision=p.subdivision===undefined?16:p.subdivision;
  if(![16,32].includes(subdivision))throw Error('Invalid draft subdivision');
  if(!Array.isArray(p.tuning)||!integer(p.tuning.length,4,6)||p.tuning.some(x=>!integer(x,0,127))
      ||!integer(p.fret_count,1,36)||!integer(p.capo,0,p.fret_count)
      ||!integer(p.bpm,40,240)||!integer(p.bars,1,120)||!Array.isArray(p.notes)||!p.notes.length
      ||p.notes.length>1920)throw Error('Invalid provisional instrument or grid');
  const ticks=Array.from({length:p.bars*subdivision},()=>new Map());
  for(const n of p.notes){
    const f=n.fingering;
    if(!integer(n.start_tick,0,ticks.length-1)||!integer(n.end_tick,n.start_tick+1,ticks.length)
        ||!f||!integer(f.string,1,p.tuning.length)||!integer(f.fret,0,p.fret_count-p.capo)
        ||!integer(n.midi,0,127)||p.tuning[f.string-1]+p.capo+f.fret!==n.midi)throw Error('Invalid provisional note');
    for(let i=n.start_tick;i<n.end_tick;i++){
      if(ticks[i].has(f.string))throw Error('Overlapping provisional notes on one string');
      ticks[i].set(f.string,{...f,tie:i!==n.start_tick});
    }
  }
  const score=new model.Score();score.title='Provisional audio draft - review required';
  const track=new model.Track();track.name='Audio draft';track.playbackInfo.primaryChannel=0;
  track.playbackInfo.secondaryChannel=1;score.addTrack(track);
  const staff=new model.Staff();staff.stringTuning=new model.Tuning('',p.tuning);staff.capo=p.capo;track.addStaff(staff);
  for(let b=0;b<p.bars;b++){
    const master=new model.MasterBar();master.timeSignatureNumerator=4;master.timeSignatureDenominator=4;
    if(b===0)master.tempoAutomations.push(model.Automation.buildTempoAutomation(false,0,p.bpm,2));
    score.addMasterBar(master);
    const bar=new model.Bar();staff.addBar(bar);const voice=new model.Voice();bar.addVoice(voice);
    const barEnd=(b+1)*subdivision;
    for(let i=b*subdivision;i<barEnd;){
      let length=1;
      if(p.compact===true){
        let end=i+1;
        while(end<barEnd && ticks[i].size===ticks[end].size
          && [...ticks[i]].every(([string,n])=>{
            const continuation=ticks[end].get(string);
            return continuation?.tie===true && continuation.fret===n.fret;
          }))end++;
        while(length*2<=end-i && i%(length*2)===0)length*=2;
      }
      const beat=new model.Beat();beat.duration=subdivision/length;beat.isEmpty=false;voice.addBeat(beat);
      for(const f of ticks[i].values()){
        const n=new model.Note();n.string=toAlphaString(f.string,p.tuning.length);
        n.fret=f.fret;n.isTieDestination=f.tie;beat.addNote(n);
      }
      i+=length;
    }
  }
  score.finish(settings());
  return Buffer.from(exportGp(score)).toString('base64');
}
