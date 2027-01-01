import {model,settings,exportGp,toAlphaString} from './adapter.mjs';

const meters = {'4/4':[4,4], '3/4':[3,4], '6/8':[6,8]};

function compactParts(start, end, barStart, subdivision, meter, rest) {
  const symbols=[];
  for (const duration of [1,2,4,8,16,32,64]) {
    for (let dots=0;dots<=2;dots++) {
      const length=subdivision/duration*(2**(dots+1)-1)/2**dots;
      if (Number.isInteger(length)) symbols.push({length,duration,dots});
    }
  }
  symbols.sort((a,b)=>b.length-a.length || a.dots-b.dots);
  const beat=meter==='6/8'?3*subdivision/8:subdivision/4;
  const best=new Map([[end,{cost:0}]]);
  for (let tick=end-1;tick>=start;tick--) {
    let selected;
    for (const symbol of symbols) {
      const next=tick+symbol.length;
      if (!best.has(next)) continue;
      const phase=(tick-barStart)%beat;
      // Prefer clear metric divisions, especially for rests, while using
      // ordinary dotted durations instead of unnecessary tied fragments.
      const crosses=phase!==0 && phase+symbol.length>beat;
      const cost=1+symbol.dots*0.04+(crosses?(rest?0.65:0.18):0)+best.get(next).cost;
      if (!selected || cost<selected.cost) selected={...symbol,cost};
    }
    if (!selected) throw Error('Unrepresentable draft duration');
    best.set(tick,selected);
  }
  const parts=[];
  for (let tick=start;tick<end;) {
    const symbol=best.get(tick);
    parts.push({tick,...symbol});
    tick+=symbol.length;
  }
  return parts;
}

export function renderAudioDraft(p){
  const integer=(x,a,b)=>Number.isInteger(x)&&x>=a&&x<=b;
  const subdivision=p.subdivision===undefined?16:p.subdivision;
  if(![16,32,48,64].includes(subdivision))throw Error('Invalid draft subdivision');
  const meter=p.meter??'4/4', signature=meters[meter], pickup=p.pickup_eighths??0;
  if(!signature||!integer(pickup,0,signature[0]*8/signature[1]-1))throw Error('Invalid draft meter or pickup');
  if(!Array.isArray(p.tuning)||!integer(p.tuning.length,4,6)||p.tuning.some(x=>!integer(x,0,127))
      ||!integer(p.fret_count,1,36)||!integer(p.capo,0,p.fret_count)
      ||!integer(p.bpm,40,240)||!integer(p.bars,1,p.meter===undefined?120:161)||!Array.isArray(p.notes)||!p.notes.length
      ||p.notes.length>1920)throw Error('Invalid provisional instrument or grid');
  const barLength=subdivision*signature[0]/signature[1];
  const lengths=Array.from({length:p.bars},(_,i)=>i===0&&pickup?pickup*subdivision/8:barLength);
  const ticks=Array.from({length:lengths.reduce((a,b)=>a+b,0)},()=>new Map());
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
  const triplets=new Set();
  if(subdivision===48){
    if(!p.compact||pickup||!Array.isArray(p.triplet_ticks)||!p.triplet_ticks.length)
      throw Error('Expected complete triplet beats');
    for(const start of p.triplet_ticks){
      if(!integer(start,0,ticks.length-12)||start%12)throw Error('Invalid triplet position');
      for(let j=start;j<start+12;j+=4){
        if(![...ticks[j].values()].some(n=>!n.tie))throw Error('Missing triplet attack');
        triplets.add(j);
      }
    }
  }
  const score=new model.Score();score.title='Provisional audio draft - review required';
  const track=new model.Track();track.name='Audio draft';track.playbackInfo.primaryChannel=0;
  track.playbackInfo.secondaryChannel=1;
  if(p.tuning.length===4 && Math.min(...p.tuning)<36){
    track.playbackInfo.program=33;
  }
  score.addTrack(track);
  const staff=new model.Staff();staff.stringTuning=new model.Tuning('',p.tuning);staff.capo=p.capo;track.addStaff(staff);
  let barStart=0;
  for(let b=0;b<p.bars;b++){
    const master=new model.MasterBar();master.timeSignatureNumerator=signature[0];master.timeSignatureDenominator=signature[1];
    master.isAnacrusis=b===0&&pickup>0;
    if(b===0)master.tempoAutomations.push(model.Automation.buildTempoAutomation(false,0,p.bpm,2));
    score.addMasterBar(master);
    const bar=new model.Bar();staff.addBar(bar);const voice=new model.Voice();bar.addVoice(voice);
    const barEnd=barStart+lengths[b];
    for(let i=barStart;i<barEnd;){
      let end=i+1;
      if(p.compact===true){
        while(end<barEnd && !triplets.has(end) && ticks[i].size===ticks[end].size
          && [...ticks[i]].every(([string,n])=>{
            const continuation=ticks[end].get(string);
            return continuation?.tie===true && continuation.fret===n.fret;
          }))end++;
      }
      let parts;
      if(triplets.has(i)){
        if(end!==i+4)throw Error('Incomplete triplet slot');
        parts=[{tick:i,duration:8,dots:0,triplet:true}];
      }else if(subdivision===48){
        if(i%3||end%3)throw Error('Off-grid binary duration');
        parts=compactParts(i/3,end/3,barStart/3,16,meter,!ticks[i].size)
          .map(part=>({...part,tick:part.tick*3}));
      }else{
        parts=p.compact===true?compactParts(i,end,barStart,subdivision,meter,!ticks[i].size):
          [{tick:i,duration:subdivision,dots:0}];
      }
      for(const part of parts){
        const beat=new model.Beat();beat.duration=part.duration;beat.dots=part.dots;beat.isEmpty=false;voice.addBeat(beat);
        if(part.triplet){beat.tupletNumerator=3;beat.tupletDenominator=2;}
        for(const f of ticks[part.tick].values()){
          const n=new model.Note();n.string=toAlphaString(f.string,p.tuning.length);
          n.fret=f.fret;n.isTieDestination=f.tie;beat.addNote(n);
        }
      }
      i=end;
    }
    barStart=barEnd;
  }
  score.finish(settings());
  return Buffer.from(exportGp(score)).toString('base64');
}
