import { Icon } from './Brand';
import { SourceArt } from './Studio';
import {useEffect,useRef,useState} from 'react';
import {FragmentReview,type Fragment} from './FragmentReview';
import {Score,type TabApi} from './Score';
import {API,api,jsonPost,pitch,seconds,timeBeat,type Project,type RecognitionModels,type Meter} from './types';

type Position={midi:number;string:number;fret:number};
export type PhraseChoice=Position&{observation_id:string};
export type PhraseDecision={observation_id:string;choice:Position|null;omit?:boolean;fragment?:number;fragment_indices?:number[]};
export type PhrasePoint={
  observation_id:string; onset_us:number; offset_us:number; selected:Position|null;
  reasons:('pitch'|'hand_position'|'missing'|'model_weak')[]; alternatives:Position[];
};
export type RhythmSelection={bpm:number|null;meter:Meter|'auto';pickup_eighths:number|null};
export type TimingMetrics={onset_mae_ms:number;offset_mae_ms:number;duration_mae_ms:number;internal_rest_count:number;max_onset_error_ms:number};
export type PhrasePreviewData={
  score_json:string;gp_base64:string;preview_id?:string;note_count:number;excluded_count:number;bar_count:number;
  subdivision:number;bpm:number;tempo_source:'estimated'|'manual'|'fallback'|'project';
  meter?:Meter;pickup_eighths?:number;meter_source?:'default'|'estimated'|'manual'|'project';
  local_clock?:boolean;triplet_count?:number;
  leading_silence_us?:number;timing_metrics?:TimingMetrics;tempo_ambiguous?:boolean;
  tempo_candidates?:{bpm:number;onset_fit_ms:number;cost:number;subdivision:number}[];
  meter_candidates?:{meter:Meter;pickup_eighths:number;accent_db:number;supporting_bars:number}[];
  requested_rhythm?:RhythmSelection;rhythm_editable?:boolean;
  excluded_summary?:Record<string,number>;duration_shortened_count?:number;
  anchors:Project['anchors'];addresses:Record<string,number>;event_timing?:Record<string,{onset_us:number;offset_us:number}>;review_points:PhrasePoint[];
  fragments?:Fragment[];fragment_decisions?:Record<string,number>;
  version:string;reviewed:string[];choices:PhraseChoice[];omitted?:string[];project_revision?:number;project?:Project;
  start_us:number;end_us:number;track_index:number;tempo:Project['score']['tempo'];
  can_apply?:boolean;apply_error?:string|null;replaced_count?:number;target_track?:string;
  models?:RecognitionModels;recognition?:string;
};
type CameraEvidence={
  status:'pending'|'applied'|'anchor'|'audio';reason?:string;detector?:string;
  supported?:number;attacks?:number;outside_us?:number[];coverage?:number;
  proposal?:{anchor:number;numbers:number[];points:number[][][];width:number;height:number;pts_us:number};
  calibration?:{frets:{fret:number}[]};
};
type PreparedVideo=PhrasePreviewData&{vision?:CameraEvidence;status:'prepared';preview_id:string;name:string;tuning:string;requested_bpm:number|null};
type PublishedVideo={status:'committed';preview_id:string;project_id:string;version:string};
type VideoResult=PreparedVideo|PublishedVideo;

export function phraseClock(preview:PhrasePreviewData){
  return {anchors:preview.anchors,score:{tempo:preview.tempo||[{beat:0,bpm:preview.bpm}]}};
}
export const phraseStart=(preview:PhrasePreviewData)=>preview.start_us??preview.anchors[0]?.time_us??0;
export const phraseEnd=(preview:PhrasePreviewData)=>preview.end_us??preview.anchors.at(-1)?.time_us??0;

export function PhraseScore({preview,time,onSeek,onApi}:{preview:PhrasePreviewData;time:number;onSeek:(time:number)=>void;onApi?:(api:TabApi|null)=>void}){
  const [score,setScore]=useState<TabApi|null>(null);
  const [error,setError]=useState('');
  useEffect(()=>{
    if(!score||onApi)return;
    const update=()=>{score.tickPosition=Math.max(0,Math.round(timeBeat(Math.min(time,phraseEnd(preview)/1e6),phraseClock(preview))*960));};
    update();
    score.playerReady.on(update);
    return()=>score.playerReady.off(update);
  },[score,preview,time,onApi]);
  const tempo=preview.tempo_source==='estimated'?'оценка по записи':preview.tempo_source==='manual'?'задано вручную':
    preview.tempo_source==='project'?'сетка проекта':'временный темп';
  return <>
    <div className="phraseSummary" role="status">
      <span>{preview.note_count} нот · {preview.bar_count} такт(а) · {preview.meter??'4/4'} · {preview.bpm} BPM ({tempo}) · {preview.triplet_count ? `триольных групп — ${preview.triplet_count}` : `1/${preview.subdivision}`}{preview.local_clock&&' · учтены отклонения темпа'}{!!preview.pickup_eighths&&` · затакт ${preview.pickup_eighths}/8`}</span>
      <span>Начало в записи {seconds(phraseStart(preview))} с{preview.excluded_count>0&&` · пропущено наблюдений: ${preview.excluded_count}`}</span>
      {!!preview.leading_silence_us&&preview.leading_silence_us!==phraseStart(preview)&&<span>До первой включённой атаки {seconds(preview.leading_silence_us)} с</span>}
      {preview.timing_metrics&&<span>Среднее округление атак {preview.timing_metrics.onset_mae_ms.toFixed(0)} мс · окончаний {preview.timing_metrics.offset_mae_ms.toFixed(0)} мс</span>}
      {!!preview.duration_shortened_count&&<span>Длительности ограничены следующей атакой у {preview.duration_shortened_count} нот</span>}
      {preview.models?.audio?.status==='ready'&&<span>Basic Pitch · {preview.recognition==='polyphonic'?'аккорды и двойные ноты':'одиночные ноты'}</span>}
      {preview.models?.audio?.status==='unavailable'&&<span>{preview.models.audio.reason||'Локальная модель недоступна'}. Использован классический анализ.</span>}
    </div>
    {error&&<p role="alert">{error}</p>}
    <div className="scoreScroll">
      <Score scoreJson={preview.score_json} track={preview.track_index??0} showRhythm onApi={instance=>{setScore(instance);onApi?.(instance);}} onError={setError}
        onNote={address=>{const onset=preview.addresses[address]??preview.event_timing?.[address]?.onset_us;if(onset!==undefined)onSeek(onset/1e6);}}/>
    </div>
  </>;
}

export function PhraseRhythm({preview,onChange,disabled=false}:{
  preview:PhrasePreviewData;onChange:(selection:RhythmSelection)=>Promise<void>;disabled?:boolean;
}){
  const requested=preview.requested_rhythm;
  const [bpm,setBpm]=useState(requested?.bpm==null?'':String(requested.bpm));
  const [meter,setMeter]=useState<RhythmSelection['meter']>(requested?.meter??'auto');
  const [pickup,setPickup]=useState(requested?.pickup_eighths==null?'':String(requested.pickup_eighths));
  const [saving,setSaving]=useState(false),[error,setError]=useState('');
  useEffect(()=>{
    setBpm(requested?.bpm==null?'':String(requested.bpm));
    setMeter(requested?.meter??'auto');
    setPickup(requested?.pickup_eighths==null?'':String(requested.pickup_eighths));
  },[requested?.bpm,requested?.meter,requested?.pickup_eighths]);
  if(preview.rhythm_editable===false)return <p className="phraseRhythmNotice">Сохранена общая сетка проекта. Общий ритм моноголосной партии можно уточнить во вкладке «Ритм».</p>;
  const locked=disabled||saving;
  const maxPickup=meter==='3/4'||meter==='6/8'?5:7;
  const valid=(!bpm||Number.isInteger(Number(bpm))&&Number(bpm)>=40&&Number(bpm)<=240)&&
    (!pickup||Number.isInteger(Number(pickup))&&Number(pickup)>=0&&Number(pickup)<=maxPickup);
  const apply=async()=>{
    if(locked||!valid)return;
    setSaving(true);setError('');
    try{await onChange({bpm:bpm?Number(bpm):null,meter,pickup_eighths:pickup===''?null:Number(pickup)});}
    catch(e){setError((e as Error).message);}finally{setSaving(false);}
  };
  return <details className="phraseRhythm">
    <summary>Темп, размер и затакт</summary>
    <div className="phraseRhythmBody">
      {preview.tempo_source==='fallback'?<small>Для оценки темпа мало атак. Сейчас используется {preview.bpm} BPM.</small>:
        preview.tempo_ambiguous&&<small>Интервалы между атаками допускают несколько вариантов темпа.</small>}
      {!!preview.tempo_candidates?.length&&<label>Варианты темпа<select name="tempo_candidate" aria-label="Варианты темпа" value="" disabled={locked} onChange={e=>setBpm(e.target.value)}>
        <option value="" disabled>Выбрать BPM по атакам</option>
        {preview.tempo_candidates.map(c=><option key={c.bpm} value={c.bpm}>{c.bpm} BPM · отклонение {c.onset_fit_ms.toFixed(0)} мс</option>)}
      </select></label>}
      <div className="formGrid rhythmChoiceFields">
        <label>Темп партии (BPM)<input name="bpm" type="number" min={40} max={240} step={1} placeholder="Автооценка" value={bpm} disabled={locked} onChange={e=>setBpm(e.target.value)}/></label>
        <label>Размер партии<select name="meter" value={meter} disabled={locked} onChange={e=>{setMeter(e.target.value as RhythmSelection['meter']);setPickup('');}}>
          <option value="auto">Автоматически</option><option value="4/4">4/4</option><option value="3/4">3/4</option><option value="6/8">6/8</option>
        </select></label>
        <label>Затакт в восьмых<input name="pickup_eighths" type="number" min={0} max={maxPickup} step={1} placeholder="Автооценка" value={pickup} disabled={locked} onChange={e=>setPickup(e.target.value)}/></label>
      </div>
      {!!preview.meter_candidates?.length&&<small>По акцентам {preview.meter_candidates.map(c=>`${c.meter}${c.pickup_eighths?` с затактом ${c.pickup_eighths}/8`:''} (${c.supporting_bars} такт.)`).join(' · ')}</small>}
      {preview.meter_source==='default'&&<small>Пока используется 4/4. Для определения размера нужно несколько тактов с выраженными акцентами.</small>}
      <small>BPM относится к четверти и в размере 6/8. Затакт 0 означает полный первый такт. При пересчёте сохраняются выбранные ноты и времена записи.</small>
      <button type="button" className="secondary" disabled={locked||!valid} onClick={()=>void apply()}>{saving?'Обновляем ритм…':'Обновить ритм'}</button>
      {error&&<p role="alert">{error}</p>}
    </div>
  </details>;
}

function positionLabel(position:Position){
  return `${pitch(position.midi)} · ${position.string} струна · ${position.fret===0?'открытая':`${position.fret} лад`}`;
}

const exclusionLabels:Record<string,string>={outside_or_empty:'вне участка или нет длительности',unknown:'не определена нота',noise:'шум',
  unconfirmed_attack:'атака не подтверждена',model_unconfirmed:'не подтверждена составляющая аккорда',
  model_rejected:'отброшен кандидат модели',model_candidate:'слабое свидетельство модели',omitted:'исключено вручную'};
const reasonLabels={pitch:'Высота неоднозначна',hand_position:'Положение руки расходится с выбранным ладом',
  missing:'Слышна атака, для неё не выбрана нота',model_weak:'Модель выделила слабую составляющую аккорда'};

export function PhraseReview({preview,onSeek,onListen,onChange,disabled=false}:{
  preview:PhrasePreviewData;onSeek:(time:number)=>void;
  onListen:(point:PhrasePoint|Fragment)=>void;onChange:(decision:PhraseDecision)=>Promise<void>;disabled?:boolean;
}){
  const reviewed=preview.reviewed||[],choices=preview.choices||[];
  const savingRef=useRef(false);
  const [current,setCurrent]=useState('');
  const [showReviewed,setShowReviewed]=useState(false);
  const [selected,setSelected]=useState('');
  const [saving,setSaving]=useState(false);
  const [error,setError]=useState('');
  const points=preview.review_points||[];
  const pending=points.filter(p=>!reviewed.includes(p.observation_id));
  const queue=showReviewed?points:pending;
  const index=Math.max(0,queue.findIndex(p=>p.observation_id===current));
  const point=queue[index];
  const locked=disabled||saving;
  const adjustment=choices.find(c=>c.observation_id===point?.observation_id);
  const isOmitted=!!point&&!!preview.omitted?.includes(point.observation_id);
  const choose=(next:PhrasePoint)=>{
    setCurrent(next.observation_id);setSelected('');setError('');onSeek(next.onset_us/1e6);
  };
  const submit=async(decision:PhraseDecision)=>{
    if(locked||savingRef.current)return;
    savingRef.current=true;setSaving(true);setError('');
    try{
      await onChange(decision);
      setSelected('');
    }catch(e){setError((e as Error).message);}
    finally{savingRef.current=false;setSaving(false);}
  };
  const decide=(alternative?:Position,omit=false)=>submit({observation_id:point.observation_id,choice:alternative||null,...(omit?{omit:true}:{})});
  return <section className="phraseReview" aria-label="Спорные места партии">
    <div className="phraseReviewHeading">
      <strong>Спорные места</strong>
      <span role="status">Проверить {pending.length} из {points.length}</span>
      {!!reviewed.length&&<button type="button" className="secondary" disabled={locked} aria-pressed={showReviewed}
        onClick={()=>{setShowReviewed(!showReviewed);setSelected('');setError('');}}>{showReviewed?'Только оставшиеся':'Показать проверенные'}</button>}
    </div>
    {!point?<small>{points.length?'Все выделенные места просмотрены.':'Анализ не выделил спорных мест.'}</small>:<>
      <div className="phraseReviewActions">
        <button type="button" disabled={locked||index===0} onClick={()=>choose(queue[index-1])}>Предыдущее место</button>
        <button type="button" disabled={locked} onClick={()=>onSeek(point.onset_us/1e6)}>К атаке {seconds(point.onset_us)} с</button>
        <button type="button" disabled={locked||index+1>=queue.length} onClick={()=>choose(queue[index+1])}>Следующее место</button>
        <button type="button" className="secondary" disabled={locked} onClick={()=>onListen(point)}>Прослушать место</button>
      </div>
      <small>{point.reasons.map(reason=>reasonLabels[reason]).join(' · ')}</small>
      {isOmitted?<strong>Нота исключена</strong>:(adjustment||point.selected)&&<strong>{positionLabel((adjustment||point.selected)!)}</strong>}
      <div className="phraseReviewActions">
        {!!point.alternatives.length&&<>
          <label>Вариант<select name="note_choice" aria-label="Вариант в предпросмотре" value={selected} disabled={locked} onChange={e=>setSelected(e.target.value)}>
            <option value="">Выбрать высоту и аппликатуру</option>
            {point.alternatives.map((option,i)=><option key={i} value={i}>{positionLabel(option)}</option>)}
          </select></label>
          <button type="button" className="primary" disabled={locked||selected===''}
            onClick={()=>void decide(point.alternatives[Number(selected)])}>{point.selected?'Заменить в предпросмотре':'Добавить ноту'}</button>
        </>}
        {point.selected&&!isOmitted&&<button type="button" className="secondary" disabled={locked} onClick={()=>void decide(undefined,true)}>Убрать ноту</button>}
        <button type="button" className="secondary" disabled={locked}
          onClick={()=>void decide()}>{isOmitted?'Вернуть ноту':adjustment?'Вернуть исходный вариант':point.selected?'Оставить вариант':'Отметить просмотренным'}</button>
      </div>
    </>}
    <FragmentReview preview={preview} locked={locked} listen={onListen}
      save={(observation_id,fragment,fragment_indices)=>void submit({observation_id,choice:null,fragment,fragment_indices})}/>
    {!!preview.excluded_count&&<small>Вне табулатуры осталось наблюдений: {preview.excluded_count}. Их можно сверить по исходной записи.</small>}
    {!!preview.excluded_summary&&Object.keys(preview.excluded_summary).length>0&&<small>Причины исключений · {Object.entries(preview.excluded_summary).map(([reason,count])=>`${exclusionLabels[reason]??reason} (${count})`).join(' · ')}</small>}
    {saving&&<small role="status">Обновляем табулатуру…</small>}
    {error&&<p role="alert">{error}</p>}
  </section>;
}

const videoRecoveryKey='recordingPreviewPending';

function CameraResult({value,src,locked,onNumber,onSeek}:{
  value:CameraEvidence;src:string;locked:boolean;onNumber:(n:number)=>void;onSeek:(t:number)=>void
}){
  const [number,setNumber]=useState('');
  const proposal=value.proposal;
  const frets=value.calibration?.frets;
  if(value.status==='pending')return <small role="status">Готов звуковой вариант. Проверяем гриф и положение руки…</small>;
  if(value.status==='anchor'&&proposal){
    const [a,b]=proposal.points[proposal.numbers.indexOf(proposal.anchor)];
    const min=proposal.anchor,max=24-proposal.numbers[proposal.numbers.length-1]+min;
    return <div>
      <strong>Уточните один лад</strong>
      <p>Какой номер у оранжевой перегородки? Считайте от порожка, даже если стоит каподастр. Можно продолжить по звуку.</p>
      <svg width="100%" viewBox={`0 0 ${proposal.width} ${proposal.height}`} role="img" aria-label="Кадр с выделенной ладовой перегородкой">
        <image href={src} width={proposal.width} height={proposal.height}/>
        <line x1={a[0]*proposal.width} y1={a[1]*proposal.height} x2={b[0]*proposal.width} y2={b[1]*proposal.height} stroke="#ff9b20" strokeWidth={6}/>
      </svg>
      <div className="inline">
        <label>Номер лада<select disabled={locked} value={number} onChange={e=>setNumber(e.target.value)}>
          <option value="">Выберите</option>
          {Array.from({length:max-min+1},(_,i)=><option key={i} value={min+i}>{min+i}</option>)}
        </select></label>
        <button disabled={locked||!number} onClick={()=>onNumber(Number(number))}>Привязать лад</button>
      </div>
    </div>;
  }
  return <div>
    <strong>{value.status==='applied'?'Звук и видео':'По звуку'}</strong>
    {frets&&<p>Лады {frets[0].fret}–{frets[frets.length-1].fret} · сетка на {Math.round(100*(value.coverage||0))}% выбранных кадров · рука у {value.supported} из {value.attacks} атак ({value.detector==='mediapipe'?'MediaPipe':'классический анализ'})</p>}
    {value.reason&&<p>{value.reason}</p>}
    {!!value.outside_us?.length&&<details><summary>Рука за пределами сетки</summary>
      {value.outside_us.map(t=><button className="secondary" key={t} onClick={()=>onSeek(t/1e6)}>{(t/1e6).toFixed(2)} с</button>)}
    </details>}
  </div>;
}

export function VideoPhrasePreview({disabled,onOpen}:{disabled:boolean;onOpen:(id:string)=>Promise<void>}){
  const [identifier,setIdentifier]=useState(()=>localStorage.getItem(videoRecoveryKey)||'');
  const [expanded,setExpanded]=useState(!!identifier);
  const [file,setFile]=useState<File|null>(null);
  const [tuning,setTuning]=useState('standard');
  const [bpm,setBpm]=useState('');
  const [models,setModels]=useState<{audio:boolean;hand:boolean;reasons?:{audio?:string;hand?:string}}>({audio:false,hand:false}),[localModels,setLocalModels]=useState(()=>localStorage.getItem('localRecognitionModels')==='true');
  const [camera,setCamera]=useState(true);
  const [reverse,setReverse]=useState(false);
  const [capo,setCapo]=useState(0);
  const [recognition,setRecognition]=useState('auto');
  useEffect(()=>{let disposed=false;void api<{audio:boolean;hand:boolean}>('/local-models').then(v=>{if(!disposed)setModels(v);}).catch(()=>{});return()=>{disposed=true;};},[]);
  const [result,setResult]=useState<VideoResult|null>(null);
  const [time,setTime]=useState(0);
  const [pending,setPending]=useState(!!identifier);
  const [error,setError]=useState('');
  const active=useRef(false);
  const player=useRef<HTMLVideoElement>(null);
  const excerptEnd=useRef<number|null>(null);
  const preview=result?.status==='prepared'?result:null;
  const route=(id:string)=>`/recording-preview/${encodeURIComponent(id)}`;
  useEffect(()=>{
    if(!identifier||result?.preview_id===identifier)return;
    const controller=new AbortController();
    setPending(true);
    api<VideoResult>(route(identifier),{signal:controller.signal}).then(value=>{
      if(controller.signal.aborted)return;
      setResult(value);
      if(value.status==='prepared'){setTuning(value.tuning);setBpm(value.requested_bpm===null?'':String(value.requested_bpm));}
    }).catch(e=>{
      if(!controller.signal.aborted)setError((e as Error).message);
    }).finally(()=>{if(!controller.signal.aborted)setPending(false);});
    return()=>controller.abort();
  },[identifier]);
  // The audio preview renders before the effect that starts camera refinement.
  // Keep edits and publication locked across that render, including on reload.
  const cameraPending=preview?.vision?.status==='pending';
  const locked=disabled||pending||(cameraPending&&!error);
  const refine=async(value:PreparedVideo,number?:number)=>{
    if(active.current)return;
    active.current=true;setPending(true);setError('');
    const path=route(value.preview_id);
    try{
      setResult(await api<PreparedVideo>(path+'/camera',jsonPost({expected_version:value.version,number})));
    }catch(e){
      try{setResult(await api<VideoResult>(path));}catch{/* Keep the saved audio version. */}
      setError((e as Error).message);
    }finally{active.current=false;setPending(false);}
  };
  useEffect(()=>{
    if(preview?.vision?.status==='pending')void refine(preview);
  },[preview?.preview_id,preview?.vision?.status]);
  const prepare=async()=>{
    if(!file||locked||active.current)return;
    active.current=true;setPending(true);setError('');setTime(0);
    try{
      if(file.size>128*1024*1024)throw Error('MP4 больше 128 МиБ');
      const query=new URLSearchParams({tuning,name:file.name,camera:String(camera),capo:String(capo),reverse_strings:String(reverse),local_models:String(localModels&&(models.audio||camera&&models.hand)),recognition:localModels&&models.audio?recognition:'auto'});
      if(bpm)query.set('bpm',bpm);
      const uploaded=await api<PreparedVideo>(`/recording-preview?${query}`,{
        method:'POST',headers:{'Content-Type':'video/mp4'},body:file,
      });
      localStorage.setItem(videoRecoveryKey,uploaded.preview_id);
      setResult(uploaded);setIdentifier(uploaded.preview_id);
    }catch(e){setError((e as Error).message);}
    finally{active.current=false;setPending(false);}
  };
  const changeRhythm=async(selection:RhythmSelection)=>{
    if(!preview||active.current||locked)throw Error('Дождитесь сохранения');
    active.current=true;setPending(true);
    const path=route(preview.preview_id);
    const request=jsonPost({...selection,expected_version:preview.version,idempotency_key:crypto.randomUUID()});
    try{
      let saved:PreparedVideo;
      try{saved=await api<PreparedVideo>(path+'/rhythm',request);}
      catch(e){
        const status=(e as {status?:number}).status;
        if(status!==undefined&&status<500)throw e;
        saved=await api<PreparedVideo>(path+'/rhythm',request);
      }
      setResult(saved);
    }catch(e){
      if((e as {status?:number}).status===409)setResult(await api<VideoResult>(path));
      throw e;
    }finally{active.current=false;setPending(false);}
  };
  const decide=async(decision:PhraseDecision)=>{
    if(!preview||active.current||locked)throw Error('Дождитесь сохранения');
    active.current=true;setPending(true);
    const path=route(preview.preview_id);
    try{
      setResult(await api<PreparedVideo>(path,jsonPost({
        ...decision,expected_version:preview.version,idempotency_key:crypto.randomUUID(),
      })));
    }catch(e){
      try{
        const saved=await api<VideoResult>(path);setResult(saved);
        if(saved.status==='prepared'&&decision.fragment!==undefined&&Number(saved.version)===Number(preview.version)+1){
          const actual=saved.fragment_decisions?.[decision.observation_id]??-1;
          const group=saved.fragments?.find(g=>g.observation_id===decision.observation_id);
          if(group&&actual===decision.fragment&&group.original.every((n,i)=>
            saved.choices.some(c=>c.observation_id===n.observation_id)===(actual>0&&(decision.fragment_indices?.includes(i)??true))))return;
        }
        if(saved.status==='prepared'&&saved.reviewed.includes(decision.observation_id)){
          const choice=saved.choices.find(c=>c.observation_id===decision.observation_id);
          const omitted=!!saved.omitted?.includes(decision.observation_id);
          if(decision.omit?omitted:!omitted&&(decision.choice?choice?.midi===decision.choice.midi&&choice.string===decision.choice.string&&choice.fret===decision.choice.fret:!choice))return;
        }
      }catch{/* Keep the operation ID for a retry. */}
      throw e;
    }finally{active.current=false;setPending(false);}
  };
  const seek=(t:number)=>{
    excerptEnd.current=null;
    if(player.current){player.current.currentTime=t;setTime(t);}
  };
  const listen=(point:PhrasePoint|Fragment)=>{
    if(!player.current)return;
    seek(Math.max(0,point.onset_us/1e6-.18));excerptEnd.current=point.offset_us/1e6+.12;
    void player.current.play().catch(e=>setError((e as Error).message));
  };
  const open=async()=>{
    if(!result||locked||active.current)return;
    active.current=true;setPending(true);setError('');
    try{
      let receipt:VideoResult=result;
      if(result.status==='prepared'){
        try{receipt=await api<PublishedVideo>(route(result.preview_id)+'/commit',jsonPost({version:result.version}));}
        catch(e){
          receipt=await api<VideoResult>(route(result.preview_id));
          setResult(receipt);
          if(receipt.status!=='committed')throw e;
        }
      }
      if(receipt.status!=='committed'||receipt.project_id!==identifier)throw Error('Не удалось подтвердить сохранение партии');
      await onOpen(receipt.project_id);
      localStorage.removeItem(videoRecoveryKey);setIdentifier('');setResult(null);
    }catch(e){setError((e as Error).message);}
    finally{active.current=false;setPending(false);}
  };
  const reset=async()=>{
    if(locked||active.current)return;
    active.current=true;setPending(true);setError('');
    try{
      if(identifier){
        try{
          const current=await api<VideoResult>(route(identifier));
          if(current.status==='committed'){setResult(current);throw Error('Партия уже сохранена. Откройте её в проекте.');}
          const response=await fetch(API+route(identifier),{method:'DELETE'});
          if(!response.ok&&response.status!==404)throw Error('Не удалось удалить предпросмотр');
        }catch(e){if((e as {status?:number}).status!==404)throw e;}
      }
      localStorage.removeItem(videoRecoveryKey);setIdentifier('');setResult(null);setFile(null);setTime(0);
    }catch(e){setError((e as Error).message);}
    finally{active.current=false;setPending(false);}
  };
  return <section className="audioDraft videoSource" aria-label="Табулатура из видео">
    <button className="sourceTile" aria-label="Создать из видео" aria-expanded={expanded} disabled={locked} onClick={()=>setExpanded(!expanded)}><SourceArt kind="video"/><span><strong>Создать из видео</strong><small>MP4 · звук и положение руки</small></span><Icon name="arrow"/></button>
    {expanded&&<div className="audioDraftBody"><h2>Создать из видео</h2>
      {!identifier&&<>
        <label>Запись MP4<input type="file" accept=".mp4,video/mp4" disabled={locked} onChange={e=>{setFile(e.target.files?.[0]||null);setError('');}}/></label>
        <small>До 120 секунд и 128 МиБ. Сначала появится таб по звуку.</small>
        <div className="captureOptions"><label className="check"><input type="checkbox" checked={camera} disabled={locked} onChange={e=>setCamera(e.target.checked)}/>Уточнить аппликатуру по видео</label>
        {camera&&<label className="check"><input type="checkbox" checked={reverse} disabled={locked} onChange={e=>setReverse(e.target.checked)}/>Тонкая струна сверху</label>}
        <label className="check"><input type="checkbox" aria-label="Локальная модель для видео" checked={localModels&&(models.audio||camera&&models.hand)} disabled={locked||!(models.audio||camera&&models.hand)} onChange={e=>{setLocalModels(e.target.checked);localStorage.setItem('localRecognitionModels',String(e.target.checked));if(!e.target.checked)setRecognition('auto');}}/>{[models.audio&&"Basic Pitch",camera&&models.hand&&"MediaPipe"].filter(Boolean).join(" + ")||"Локальные модели"}</label>
        </div>
        {camera&&!models.hand&&<small>MediaPipe недоступна. Область руки оценит классический алгоритм.</small>}
        {!models.audio&&<small>Модель Basic Pitch недоступна. {models.reasons?.audio} · Доступно распознавание одиночных нот.</small>}
        {localModels&&models.audio&&<label>Тип исполнения<select aria-label="Тип исполнения видео" value={recognition} disabled={locked} onChange={e=>setRecognition(e.target.value)}><option value="auto">Автоматически</option><option value="mono">Одиночные ноты</option><option value="chords">Аккорды и двойные ноты</option></select></label>}
        <div className="audioDraftFields">
          <label>Строй<select value={tuning} disabled={locked} onChange={e=>setTuning(e.target.value)}>
            <option value="standard">Стандартный E</option><option value="half-step">На полтона ниже</option><option value="drop-d">Drop D</option><option value="bass-standard">Бас · стандартный EADG</option>
          </select></label>
          <label>Каподастр<select disabled={locked} value={capo} onChange={e=>setCapo(Number(e.target.value))}>
            {Array.from({length:13},(_,i)=><option key={i} value={i}>{i||'Нет'}</option>)}
          </select></label>
          <label>Темп (BPM)<input type="number" min={40} max={240} step={1} value={bpm} placeholder="Автооценка" disabled={locked} onChange={e=>setBpm(e.target.value)}/></label>
        </div>
        <button className="primary" disabled={locked||!file||!!bpm&&(!Number.isInteger(Number(bpm))||Number(bpm)<40||Number(bpm)>240)} onClick={()=>void prepare()}>Собрать табулатуру</button>
      </>}
       {pending&&!cameraPending&&<small role="status">{identifier?'Сохраняем или восстанавливаем партию…':'Анализируем запись…'}</small>}
      {error&&<p role="alert">{error}</p>}
      {preview&&<>
        {cameraPending&&error?<small role="status">Проверка видео прервалась. Доступен звуковой вариант.</small>
          :preview.vision&&<CameraResult value={preview.vision} src={API+route(preview.preview_id)+'/neck.jpg'} locked={locked} onSeek={seek} onNumber={n=>void refine(preview,n)}/>}
        <small role="status">{preview.name} · решения проверки сохранены</small>
        <video className="phraseVideo" aria-label="Видео для сверки партии" ref={player} controls src={API+route(preview.preview_id)+'/source'}
          onTimeUpdate={e=>{
            const element=e.currentTarget;
            if(excerptEnd.current!==null&&element.currentTime>=excerptEnd.current){element.pause();excerptEnd.current=null;}
            setTime(element.currentTime);
          }}/>
        <PhraseScore preview={preview} time={time} onSeek={seek}/>
        <PhraseRhythm preview={preview} onChange={changeRhythm} disabled={locked}/>
        <PhraseReview key={preview.preview_id} preview={preview} onSeek={seek} onListen={listen} onChange={decide} disabled={locked}/>
      </>}
      {result&&<button className="primary" disabled={locked} onClick={()=>void open()}>{preview?'Открыть партию в проекте':'Открыть сохранённый проект'}</button>}
      {identifier&&result?.status!=='committed'&&<button className="secondary" disabled={locked} onClick={()=>void reset()}>Удалить предпросмотр и начать заново</button>}
    </div>}
  </section>;
}
