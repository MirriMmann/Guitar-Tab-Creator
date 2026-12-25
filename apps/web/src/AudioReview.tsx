import {useEffect, useMemo, useRef, useState} from 'react';
import {API,api,jsonPost,pitch,seconds} from './types';
import type {Asset,Job,Project,RecognitionModels} from './types';
import {HandRanges} from './HandRanges';
import {useNeckTracking} from './NeckGeometry';
import {TechniqueCandidate} from './TechniqueCandidate';
import type {TechniqueProposal} from './TechniqueCandidate';
import {Synchronization} from './Synchronization';
import type {SyncDiagnostics} from './Synchronization';
import {PitchEvidence,fingeringText} from './PitchEvidence';
import {EvidenceInspector} from './EvidenceInspector';
import type {PerformanceView} from './EvidenceInspector';
import type {PitchChoice,PitchHypothesis} from './PitchEvidence';
import {frameAt,reviewExcerpt} from './ReviewExcerpt';
import type {ReviewPlayback} from './ReviewExcerpt';

const gapLabels = {
  possible_missing_draft:'Возможный пропуск в черновике',
  possible_extra_draft:'Возможная лишняя нота в черновике',
  uncertain_audio:'Звук без уверенной атаки',
  outside_alignment:'Звук вне сопоставленного фрагмента',
  ambiguous_gap:'Атака без соответствия',
  uncertain_draft:'Нота без соответствия',
  protected_draft:'Закреплённая нота без соответствия',
} as const;

type NoteGap={
  status:keyof typeof gapLabels;
  start_us?:number;
  end_us?:number;
  midi?:number;
};

type Proposal={target_anchors?:{beat:{num:number;den:number};time_us:number}[];observation_ids?:string[];gap?:NoteGap;visual_evidence?:{reason:string;weight:number};id:string;kind:string;event_id:string|null;time_us:number;status:string;reason:string;actionable:boolean;manual_reviewable?:boolean;blocked_by_locks?:boolean;pitch_hypotheses?:PitchHypothesis[];accepted_midi?:number;pitch_status:string;target_midi?:number;target_onset_us?:number;target_offset_us?:number;member_ids?:string[];accepted_patch?:{base_midi?:number;string?:number;fret?:number;onset_us?:number;offset_us?:number};target_beat?:{num:number;den:number};before?:{base_midi:number;string:number;fret:number;onset_us:number;offset_us?:number};alternatives:PitchChoice[]}&Partial<TechniqueProposal>;
type Frame={time_us:number;midi:number|null;raw_midi:number|null};
type Candidate={
  kind:string;midi?:number;string?:number;fret?:number;cost:number;
  pitch_source?:'audio'|'draft_only';
  components?:{audio?:number;visual?:number;draft?:number;contact?:number};
};
type VisualContact={status:'unknown'|'possible';occluded_strings:number[];candidates?:{string:number;physical_fret:number}[];time_us?:number};
type Fusion={mode?:string;video_asset_id?:string;automatic_hand?:{summary:{frames:number;visible_frames:number;contact_confirmed_frames:number;contact_possible_frames?:number};cache_hit:boolean};visual_segments:number;segments:{event_id:string;onset_us:number;path_conflict:boolean;visual:{reason:string;weight:number;window?:'attack'|'sustain';conflict?:boolean;contact?:VisualContact};candidates:Candidate[]}[];paths:{cost:number;steps:{candidate_index:number;transition_cost?:number}[]}[]};
type RecordingPhrase={
  status:string;recognition?:string;
  notes:{observation_id:string;source_event_id:string|null;onset_us:number;midi:number;string:number;fret:number}[];
  excluded:{observation_id:string;reason:string}[];
};
type Analysis={models?:RecognitionModels;video_status?:{status:string;reason?:string};transcription?:RecordingPhrase;range?:{start_us:number;end_us:number};id:string;project_id:string;asset_id:string;performance_view?:PerformanceView;stale:boolean;input_revision:number;warnings:string[];config:{local_models?:boolean;profile:string;alignment:string;fmin:number;fmax:number;a4:number};fusion?:Fusion;proposals:Proposal[];matches:{event_id:string;onset_us:number;offset_us:number;midi:number}[];features:{frames:Frame[];start_us:number;step_us:number;spectrogram:number[][];spectrogram_step_us:number;tuning_cents:number|null;cache_hit:boolean;preprocess:{pitch_scale:number};channel:{selected:number|string};warnings:string[]};alignment:{matched:number;unmatched:number;observations:number;synchronization?:SyncDiagnostics}};
const labels:Record<string,string>={pitch:'Высота',fingering:'Аппликатура',timing:'Начало в записи',sync_anchor:'Якорь первой атаки',sync_map:'Привязка всей фразы',unmatched:'Нет соответствия',extra_audio:'Дополнительный звук',technique:'Техника'};

function backgroundGap(p:Proposal){
  return p.gap?.status==='outside_alignment'||p.gap?.status==='uncertain_audio';
}

type ReviewSpot={
  id:string;eventId?:string;timeUs:number;endUs?:number;proposals:Proposal[];
  match?:Analysis['matches'][number];segment?:Fusion['segments'][number];
};

function disputedSpots(analysis:Analysis){
  const byId=new Map<string,Proposal[]>();
  for(const proposal of analysis.proposals){
    if(backgroundGap(proposal))continue;
    const observation=proposal.observation_ids?.[0];
    const id=proposal.event_id?`note:${proposal.event_id}`:observation?`sound:${observation}`:`proposal:${proposal.id}`;
    const previous=byId.get(id);
    if(previous)previous.push(proposal);else byId.set(id,[proposal]);
  }
  const segments=new Map(analysis.fusion?.segments.map(segment=>[segment.event_id,segment]));
  const matches=new Map(analysis.matches.map(match=>[match.event_id,match]));
  const conflict=(segment:ReviewSpot['segment'])=>!!(segment?.path_conflict||segment?.visual.conflict);
  const spots:ReviewSpot[]=[];
  for(const [id,group] of byId){
    const eventId=group[0].event_id||undefined,segment=eventId?segments.get(eventId):undefined;
    const match=eventId?matches.get(eventId):undefined;
    const proposals=group.filter(p=>p.status==='pending');
    const difficult=group.some(p=>p.kind==='sync_map'||!p.actionable||p.blocked_by_locks||
      p.alternatives.some(c=>c.requires_pitch_confirmation)||p.kind==='pitch'&&p.pitch_status!=='strong_audio');
    if(!proposals.length||!(difficult||conflict(segment)))continue;
    spots.push({id,eventId,proposals,segment,match,timeUs:match?.onset_us??proposals[0].time_us,
      endUs:match?.offset_us??proposals[0].gap?.end_us??proposals[0].target_offset_us});
  }
  for(const [eventId,segment] of segments){
    if(!conflict(segment)||byId.has(`note:${eventId}`))continue;
    const match=matches.get(eventId);
    spots.push({id:`note:${eventId}`,eventId,match,segment,proposals:[],timeUs:segment.onset_us,endUs:match?.offset_us});
  }
  return spots.sort((a,b)=>a.timeUs-b.timeUs);
}

export function AudioReview({project,asset,job,busy,revisionPending,time,onJob,onCommand,onSeek,onError,guided,onExitGuided,selectedEventId,picture,reviewPlayback,onPlayReview,onStopReview,onPhraseAnalysis,phrasePreviewReady,onOpenGeometry}:{
  selectedEventId:string;guided:boolean;phrasePreviewReady:boolean;onExitGuided:()=>void;project:Project;asset:Asset|undefined;
  job:Job|null;busy:boolean;revisionPending:boolean;time:number;onJob:(job:Job)=>void;
  onCommand:(kind:string,payload:unknown)=>Promise<Project|undefined>;onSeek:(time:number,eventId?:string)=>void;
  onError:(message:string)=>void;picture:Asset|undefined;reviewPlayback:ReviewPlayback|null;
  onPlayReview:(excerpt:ReviewPlayback)=>Promise<void>;onStopReview:()=>void;onPhraseAnalysis:(id:string)=>void;onOpenGeometry:()=>void;
}){
  const [result,setResult]=useState<Analysis|null>(null),[profile,setProfile]=useState('mono-clean'),[mode,setMode]=useState('order'),[channel,setChannel]=useState('auto'),[speedPitch,setSpeedPitch]=useState('preserved');
  const [filter,setFilter]=useState(guided?'disputed':'pending'),[running,setRunning]=useState(false),[history,setHistory]=useState<{id:string;created_at:string}[]>([]);
  const [techniques,setTechniques]=useState(false);
  const [focused,setFocused]=useState(guided),[advanced,setAdvanced]=useState(false),[diagnosticsOpen,setDiagnosticsOpen]=useState(false);
  const [cursor,setCursor]=useState<{analysisId:string;proposalId:string;index:number}|null>(null);
  const [seen,setSeen]=useState<{analysisId:string;ids:string[]}>();
  const [repeat,setRepeat]=useState(false);
  const [draftReview,setDraftReview]=useState(false);
  const changeFilter=(next:string)=>{onStopReview();setFilter(next);setCursor(null);};
  const [fusionMode,setFusionMode]=useState('auto'),[videoId,setVideoId]=useState('');
  const [models,setModels]=useState<{audio:boolean;hand:boolean;reasons?:{audio?:string;hand?:string}}>({audio:false,hand:false}),[localModels,setLocalModels]=useState(()=>localStorage.getItem('localRecognitionModels')==='true');
  const [recognition,setRecognition]=useState('auto');
  useEffect(()=>{let disposed=false;void api<{audio:boolean;hand:boolean}>('/local-models').then(v=>{if(!disposed)setModels(v);}).catch(()=>{});return()=>{disposed=true;};},[]);
  const videos=project.assets.filter(a=>a.has_video&&a.status==='ready'),video=videos.find(a=>a.id===videoId)||videos.find(a=>a.id===picture?.id)||videos.find(a=>a.id===asset?.id)||videos[0];
  const neck=useNeckTracking(project,video,job,onError);
  const currentProject=useRef(project.id),request=useRef(0);currentProject.current=project.id;
  const load=async(id:string)=>{const order=++request.current;try{const value=await api<Analysis>(`/projects/${project.id}/analyses/${id}?performance=true`);if(currentProject.current===project.id&&order===request.current)setResult(value);}catch(e){if(currentProject.current===project.id)onError(String(e));}};
  useEffect(()=>{let disposed=false;request.current++;setResult(null);setHistory([]);setCursor(null);api<typeof history>(`/projects/${project.id}/analyses`).then(list=>{if(disposed)return;setHistory(list);if(list.length)void load(list.at(-1)!.id);}).catch(e=>{if(!disposed)onError(String(e));});return()=>{disposed=true;};},[project.id]);
  useEffect(()=>{setFocused(guided);setFilter(guided?'disputed':'pending');setCursor(null);setAdvanced(false);setDiagnosticsOpen(false);},[project.id,guided]);
  useEffect(()=>{if(result)void load(result.id);},[project.revision]);
  useEffect(()=>{if(job?.analysis_id&&job.status==='completed'){void load(job.analysis_id);api<typeof history>(`/projects/${project.id}/analyses`).then(setHistory).catch(()=>{});}},[job?.id,job?.status]);
  const active=!!job&&['queued','running'].includes(job.status);
  // A valid historical analysis can belong to another locally selected recording.
  const sameRecording=!!result&&result.project_id===project.id&&!!asset&&result.asset_id===asset.id;
  const phraseId=sameRecording&&!result?.stale&&result?.transcription?.status==='provisional'&&result.transcription.notes.length?result.id:'';
  useEffect(()=>{onPhraseAnalysis(phraseId);return()=>onPhraseAnalysis('');},[phraseId,onPhraseAnalysis]);
  useEffect(()=>setDraftReview(false),[phraseId,guided]);
  const showDraftReview=!guided||!phrasePreviewReady||draftReview;
  const disputed=useMemo(()=>result&&sameRecording?disputedSpots(result):[],[result,sameRecording]);
  const remainingDisputes=disputed.filter(spot=>seen?.analysisId!==result?.id||!seen?.ids.includes(spot.id));
  const analyzedAsset=project.assets.find(a=>a.id===result?.asset_id);
  const proposals=sameRecording?result!.proposals:[];
  const pending=proposals.filter(p=>p.status==='pending');
  const background=pending.filter(backgroundGap).length;
  const actionable=pending.filter(p=>p.actionable);
  const manual=pending.filter(p=>!p.actionable&&p.manual_reviewable);
  const blocked=pending.filter(p=>!p.actionable&&!p.manual_reviewable);
  const accepted=proposals.filter(p=>p.status==='accepted');
  const rejected=proposals.filter(p=>p.status==='rejected');
  const visible=proposals.filter(p=>filter==='all'||(filter==='pending'&&p.status==='pending'&&!backgroundGap(p))||(filter==='actionable'&&p.status==='pending'&&p.actionable)||(filter==='manual'&&p.status==='pending'&&!p.actionable&&p.manual_reviewable)||(filter==='blocked'&&p.status==='pending'&&!p.actionable&&!p.manual_reviewable)||(filter==='decided'&&(p.status==='accepted'||p.status==='rejected'))||(filter==='structure'&&(p.kind==='extra_audio'||p.kind==='unmatched'))||p.kind===filter);
  const normalSpots:ReviewSpot[]=visible.map(p=>({
    id:p.id,eventId:p.event_id||undefined,timeUs:p.time_us,endUs:p.gap?.end_us??p.target_offset_us,
    proposals:[p],
  }));
  const queue=filter==='disputed'?remainingDisputes:normalSpots;
  const currentIndex=(()=>{
    if(!queue.length)return -1;
    if(!cursor||cursor.analysisId!==result?.id)return 0;
    const same=queue.findIndex(spot=>spot.id===cursor.proposalId);
    return same>=0?same:Math.min(cursor.index,queue.length-1);
  })();
  const currentSpot=queue[currentIndex];
  const shown=focused?(currentSpot?[currentSpot]:[]):queue;
  const previewKey=focused&&currentSpot&&result&&!result.stale?`${result.id}:${currentSpot.id}`:null;
  useEffect(()=>onStopReview,[onStopReview,previewKey]);
  const chooseSpot=(index:number)=>{
    const spot=queue[index];if(!spot||!result)return;
    setCursor({analysisId:result.id,proposalId:spot.id,index});
    onSeek(spot.timeUs/1e6,spot.eventId);
  };
  const seekContext=()=>{
    if(!currentSpot||!result)return;
    const t=currentSpot.timeUs;
    const floor=Math.max(0,Math.min(t,result.features.start_us));
    onSeek(Math.max(floor,t-250000)/1e6,currentSpot.eventId);
  };
  const activeMatch=currentSpot?.match??result?.matches.find(match=>match.event_id===currentSpot?.eventId);
  const excerpt=currentSpot&&result&&asset&&sameRecording&&!result.stale
    ?reviewExcerpt(asset,activeMatch?.onset_us??currentSpot.timeUs,activeMatch?.offset_us??currentSpot.endUs,{
      startUs:result.range?.start_us??result.features.start_us,
      endUs:result.range?.end_us??Math.max(project.range.end_us,result.features.start_us),
    }):null;
  const isListening=!!previewKey&&reviewPlayback?.key===previewKey;
  const playSpot=()=>{
    if(isListening){onStopReview();return;}
    if(!asset||!excerpt||!previewKey)return;
    void onPlayReview({...excerpt,key:previewKey,projectId:project.id,assetId:asset.id,repeat,eventId:currentSpot?.eventId});
  };
  const dismissSpot=(spot:ReviewSpot)=>{
    if(!result)return;
    onStopReview();
    setSeen(previous=>({analysisId:result.id,ids:[...(previous?.analysisId===result.id?previous.ids:[]),spot.id]}));
  };
  const start=async()=>{if(!asset||revisionPending)return;setRunning(true);try{onJob(await api<Job>(`/projects/${project.id}/analyze`,jsonPost({asset_id:asset.id,expected_revision:project.revision,idempotency_key:crypto.randomUUID(),config:{profile,alignment:mode,channel,speed_pitch:speedPitch,fusion:fusionMode,tracking_id:fusionMode!=='off'?neck.result?.id:null,video_asset_id:video?.id??null,local_models:localModels&&(models.audio||models.hand),recognition:localModels&&models.audio?recognition:'auto',techniques}})));}catch(e){onError((e as Error).message);}finally{setRunning(false);}};
  return <section className="audioReview settingsPanel"><span className="eyebrow accent">ЗВУК + ЧЕРНОВИК</span><h3>Аудиосверка</h3><p>Анализ выбранного участка. Результат объединяет услышанные ноты и доступные видеосвидетельства. Спорные места можно проверить в предпросмотре партии.</p>
    {guided&&<section className="guidedFlow" aria-label="Пошаговая сверка"><div className="guidedHeading"><strong>Пошаговая сверка</strong><button type="button" className="secondary" onClick={onExitGuided}>Обычный режим</button></div><p role="status">{!asset?'Добавьте запись со звуком.':active||running?'Идёт анализ участка.':!result?'Проверьте тип записи и черновика, затем запустите анализ.':!sameRecording?'Выберите запись этого анализа во вкладке «Файлы» или запустите новый анализ.':result.stale?'Запись или черновик изменились. Повторите анализ.':phrasePreviewReady&&!draftReview?'Проверьте спорные места под распознанной партией.':pending.length||remainingDisputes.length?'Прослушайте спорные места по одному. Решение остаётся за вами.':'Проверка предложений завершена. Прослушайте результат перед экспортом.'}</p></section>}
    <div className="formGrid"><label>Запись<select aria-label="Профиль аудио" value={profile} onChange={e=>setProfile(e.target.value)}><option value="mono-clean">Гитара / бас без фонограммы</option><option value="mix">С фонограммой</option></select></label><label>Черновик<select aria-label="Режим выравнивания" value={mode} onChange={e=>setMode(e.target.value)}><option value="order">Доверять порядку нот</option><option value="rhythm">Ритм примерно верный</option></select></label></div>
    <label className="check"><input type="checkbox" aria-label="Локальные модели" checked={localModels&&(models.audio||models.hand)} disabled={!models.audio&&!models.hand||active||busy} onChange={e=>{setLocalModels(e.target.checked);localStorage.setItem('localRecognitionModels',String(e.target.checked));if(!e.target.checked)setRecognition('auto');}}/>Локальные модели (Basic Pitch / MediaPipe)</label>
    {(!models.audio||!models.hand)&&<small>{models.audio?'Доступна звуковая модель Basic Pitch.':models.hand?'Доступна модель руки MediaPipe.':'Локальные модели недоступны. Используется классический анализ.'}</small>}
    {!models.audio&&models.reasons?.audio&&<small>Basic Pitch · {models.reasons.audio}</small>}
    {!models.hand&&models.reasons?.hand&&<small>MediaPipe · {models.reasons.hand}</small>}
    {localModels&&models.audio&&<label>Тип исполнения<select aria-label="Тип исполнения" value={recognition} onChange={e=>setRecognition(e.target.value)}><option value="auto">Автоматически</option><option value="mono">Одиночные ноты</option><option value="chords">Аккорды и двойные ноты</option></select></label>}
    {guided&&<><button type="button" className="secondary full guidedDisclosure" aria-expanded={advanced} onClick={()=>setAdvanced(!advanced)}>Дополнительные параметры</button><small className="guidedConfig">Канал: {({auto:'автовыбор',left:'левый / моно',right:'правый',sum:'сумма'} as Record<string,string>)[channel]} · Высота: {({preserved:'сохранена',changed:'менялась',unknown:'неизвестно'} as Record<string,string>)[speedPitch]} · {techniques?'с техниками':'без техник'} · {fusionMode==='auto'?'автоматическая область (эксперимент)':fusionMode==='manual'?'ручная область руки':'звук + черновик'}</small></>}
    {(!guided||advanced)&&<><div className="formGrid"><label>Канал<select aria-label="Канал анализа" value={channel} onChange={e=>setChannel(e.target.value)}><option value="auto">Автовыбор</option><option value="left">Левый / моно</option><option value="right">Правый</option><option value="sum">Сумма каналов</option></select></label><label>Высота при замедлении<select aria-label="Высота при замедлении" value={speedPitch} onChange={e=>setSpeedPitch(e.target.value)}><option value="preserved">Сохранялась</option><option value="changed">Менялась со скоростью</option><option value="unknown">Неизвестно</option></select></label></div>
    <label className="check"><input aria-label="Кандидаты техник" type="checkbox" checked={techniques} onChange={e=>setTechniques(e.target.checked)}/>Измерять бенды, слайды и вибрато</label>
    <label>Источники<select aria-label="Источники анализа" value={fusionMode} onChange={e=>setFusionMode(e.target.value)}><option value="off">Звук + черновик</option><option value="manual">Звук + видео + черновик · ручная область</option><option value="auto">Звук + видео + черновик · автоматически</option></select></label></>}
    {fusionMode!=='off'&&<><label>Видео для руки<select aria-label="Видео для руки" value={video?.id||''} onChange={e=>setVideoId(e.target.value)}>{videos.map(v=><option key={v.id} value={v.id}>{v.name}</option>)}</select></label>{!!neck.history.length&&<label>Трекинг для объединения<select aria-label="Трекинг для объединения" value={neck.result?.id||''} onChange={e=>neck.select(e.target.value)}>{neck.history.map((h,i)=><option key={h.id} value={h.id}>Запуск {i+1}</option>)}</select></label>}
      {(!neck.result||neck.result.stale)&&<p className="analysisWarning">{fusionMode==='auto'?'При наличии разметки трекинг запустится автоматически. Звуковой результат доступен и без разметки.':'Для ручной области нужен актуальный трекинг.'} {video&&<button type="button" className="secondary" onClick={onOpenGeometry}>Разметить гриф</button>}</p>}
      {fusionMode==='auto'&&<small role="status">Трекинг выбранного видео создаётся автоматически или берётся из готовых результатов. При потере руки остаётся звуковая оценка.</small>}{fusionMode==='manual'&&video&&<HandRanges project={project} asset={video} busy={busy||active} time={time} onCommand={onCommand} onSeek={onSeek} onError={onError}/>}
    </>}
    {revisionPending&&<p className="analysisWarning" role="status">Данные проекта ещё обновляются. Если анализ недоступен, нажмите «Обновить проект».</p>}
    <small>Участок {seconds(project.range.start_us)}–{seconds(project.range.end_us)} с · {asset?.name||'Добавьте запись со звуком'}</small><button className="primary full" disabled={!asset||busy||revisionPending||active||running||fusionMode==='manual'&&(!neck.result||neck.result.stale)} onClick={()=>void start()}>Анализировать участок</button>
    {result&&sameRecording&&result.video_status?.reason&&<p className="analysisWarning">{result.video_status.reason} {video&&result.video_status.status==='needs_calibration'&&<button type="button" className="secondary" onClick={onOpenGeometry}>Разметить гриф</button>}</p>}
    {profile==='mix'&&<p className="analysisWarning">Фонограмма может маскировать гитару. Результаты требуют проверки; выделение инструмента не выполняется.</p>}
    {!!history.length&&<label>Сохранённый анализ<select aria-label="Сохранённый анализ" value={result?.id||''} onChange={e=>void load(e.target.value)}>{history.map((h,i)=><option key={h.id} value={h.id}>Запуск {i+1} · {new Date(h.created_at).toLocaleTimeString()}</option>)}</select></label>}
    {result&&!sameRecording&&<p className="analysisWarning" role="status">Анализ относится к другой записи: {analyzedAsset?.name||'источник недоступен'}. Выберите её во вкладке «Файлы» или запустите новый анализ текущей записи. Предложения и переходы к звуку пока скрыты.</p>}
    {result&&sameRecording&&<><div className="analysisSummary"><strong>{result.alignment.matched} сопоставлено</strong><span>{result.alignment.unmatched} без соответствия · канал {String(result.features.channel.selected)}{result.features.cache_hit?' · из кэша':''}</span><span>Источники результата: {result.fusion?.mode==='auto'?'звук + видео · автоматическая область':result.fusion?'звук + видео · ручная область':'звук + черновик'}</span>{result.models?.audio?.status==='ready'&&<span>Basic Pitch · {result.transcription?.recognition==='polyphonic'?'аккорды и двойные ноты':'одиночные ноты'}{result.models.audio.cache_hit?' · из кэша':''}</span>}{result.models?.hand?.status==='ready'&&<span>MediaPipe · {result.models.hand.summary?`рука видна на ${result.models.hand.summary.visible_frames} из ${result.models.hand.summary.frames} кадров`:'положение руки'}{result.models.hand.cache_hit?' · из кэша':''}</span>}
      {result.models?.audio?.reason&&<span>Basic Pitch · {result.models.audio.reason}</span>}
      {result.models?.hand?.reason&&<span>MediaPipe · {result.models.hand.reason}</span>}
      {result.config.local_models===false&&<span>Локальные модели выключены</span>}</div>
      {result.stale&&<p className="analysisWarning" role="status">Входы изменились после анализа. Повторите анализ перед принятием правок.</p>}
      <EvidenceInspector project={project} selectedEventId={selectedEventId} analysis={result} onSeek={onSeek}/>
      {result.alignment.synchronization&&<Synchronization data={result.alignment.synchronization} onSeek={t=>onSeek(t)}/>}
      {guided&&<button type="button" className="secondary full guidedDisclosure" aria-expanded={diagnosticsOpen} onClick={()=>setDiagnosticsOpen(!diagnosticsOpen)}>Подробности анализа</button>}
      {(!guided||diagnosticsOpen)&&<>{result.transcription?.status==='provisional'&&<RecordingPhraseDetails phrase={result.transcription} onSeek={onSeek}/>}{result.fusion&&<FingeringPaths fusion={result.fusion} onSeek={onSeek}/>}
      <AudioPlot analysis={result} time={time} onSeek={onSeek}/>
      <small>Линия — непрерывная высота · фон — спектр. Щелчок переводит запись к этому времени.</small></>}
      {result.features.tuning_cents!==null&&<small>Отклонение устойчивых участков от полутона: {result.features.tuning_cents.toFixed(1)} цента. Это не определение строя всех струн.</small>}
      {result.warnings.filter(w=>w!==result.alignment.synchronization?.fallback_reason).map((w,i)=><p className="analysisWarning" key={i}>{w}</p>)}
      {guided&&phrasePreviewReady&&<button type="button" className="secondary full" aria-expanded={draftReview}
        onClick={()=>{onStopReview();setDraftReview(!draftReview);}}>Предложения для черновика</button>}
      <div hidden={!showDraftReview}>
      <section className="reviewOverview" aria-label="Сводка проверки">
        <strong>Проверка предложений</strong>
        <div className="reviewCounts">
          <button type="button" aria-pressed={filter==='actionable'} onClick={()=>changeFilter('actionable')}><b>{actionable.length}</b><span>Доступны для принятия</span></button>
          <button type="button" aria-pressed={filter==='manual'} onClick={()=>changeFilter('manual')}><b>{manual.length}</b><span>Ручное подтверждение</span></button>
          <button type="button" aria-pressed={filter==='blocked'} onClick={()=>changeFilter('blocked')}><b>{blocked.length}</b><span>Заблокированы</span></button>
          <button type="button" aria-pressed={filter==='decided'} onClick={()=>changeFilter('decided')}><b>{accepted.length+rejected.length}</b><span>Проверены</span></button>
        </div>
        <small>Принято: {accepted.length} · отклонено: {rejected.length} · ожидают решения: {pending.length}</small>
        <small>{result.stale?'Анализ устарел; ни одно предложение сейчас нельзя принять.':'Доступность принятия не означает доказанную правильность. Проверьте запись и выберите аппликатуру.'}</small>
      </section>
      {!!background&&<small>Звуки без уверенной атаки и звуки вне сопоставленного фрагмента ({background}) доступны в категории «Пропуски и лишние ноты».</small>}
      <label>Показать<select aria-label="Фильтр предложений" value={filter} onChange={e=>changeFilter(e.target.value)}><option value="disputed">Спорные места ({remainingDisputes.length})</option><option value="pending">Требуют проверки</option><option value="actionable">Доступны для принятия</option><option value="manual">Ручное подтверждение</option><option value="blocked">Заблокированы</option><option value="decided">Принятые и отклонённые</option><option value="pitch">Высота</option><option value="fingering">Аппликатура</option><option value="timing">Время</option><option value="technique">Техники</option><option value="structure">Пропуски и лишние ноты</option><option value="all">Все, включая решения</option></select></label>
      <section className="reviewNavigator" aria-label="Навигация по предложениям">
        <label className="check"><input type="checkbox" checked={focused} onChange={e=>setFocused(e.target.checked)}/>Проверять по одному</label>
        {focused&&<>
          <div className="reviewNavRow">
            <button type="button" disabled={currentIndex<=0} aria-label="Предыдущее предложение" onClick={()=>chooseSpot(currentIndex-1)}>‹ Назад</button>
            <span role="status">{currentIndex<0?'Нет предложений':`${currentIndex+1} из ${queue.length}`}</span>
            <button type="button" disabled={currentIndex<0||currentIndex>=queue.length-1} aria-label="Следующее предложение" onClick={()=>chooseSpot(currentIndex+1)}>Далее ›</button>
          </div>
          {currentSpot&&<>
            <div className="reviewNavRow">
              <button type="button" onClick={()=>chooseSpot(currentIndex)}>К предложению</button>
              <button type="button" onClick={seekContext}>Перед атакой</button>
            </div>
            {excerpt&&<div className="reviewListening" aria-label="Прослушивание спорного места" role="group">
              <button type="button" className="secondary" disabled={busy||revisionPending} onClick={playSpot}>{isListening?'Остановить фрагмент':'Прослушать фрагмент'}</button>
              <label className="check"><input type="checkbox" checked={repeat} disabled={isListening} onChange={e=>setRepeat(e.target.checked)}/>Повторять фрагмент</label>
              <small>{seconds(excerpt.startUs)}–{seconds(excerpt.endUs)} с · оригинал</small>
            </div>}
          </>}
        </>}
      </section>
      <small className="reviewVisibleCount" role="status">{filter==='disputed'?`Показано мест: ${shown.length} из ${queue.length}`:`Показано: ${shown.length} из ${proposals.length}`}</small>
      <div className="proposalList">{shown.map(spot=><div className="reviewSpot" key={`${result.id}:${spot.id}`}>
        {filter==='disputed'&&<SpotEvidence spot={spot} analysis={result} project={project} picture={picture} onDismiss={()=>dismissSpot(spot)}/>}
        {spot.proposals.map(p=><ProposalCard key={`${p.id}-${project.revision}`} proposal={p} visual={spot.segment?.visual??result.fusion?.segments.find(s=>s.event_id===p.event_id)?.visual} disabled={busy||revisionPending||result.stale}
          onSeek={()=>{
            setCursor({analysisId:result.id,proposalId:spot.id,index:queue.indexOf(spot)});
            onSeek(p.time_us/1e6,p.event_id||undefined);
          }}
          onSeekAt={onSeek}
          onReview={async(decision,choice)=>{onStopReview();const updated=await onCommand('review',{analysis_id:result.id,proposal_id:p.id,decision,choice});if(updated)void load(result.id);}}/>)}
      </div>)}
        {!shown.length&&(filter==='disputed'
          ?<><p role="status">В очереди спорных мест пусто.</p>
            {pending.some(p=>!backgroundGap(p))&&<button type="button" className="secondary" onClick={()=>changeFilter('pending')}>К остальным предложениям</button>}</>
          :!proposals.length?<p>Расхождений не найдено. Это не подтверждение правильности всей партии.</p>:<p role="status">В этой категории нет предложений.</p>)}
      </div>
      </div>
    </>}
  </section>;
}

function RecordingPhraseDetails({phrase,onSeek}:{phrase:RecordingPhrase;onSeek:(time:number)=>void}){
  const free=phrase.notes.filter(note=>note.source_event_id===null).length;
  return <details>
    <summary>Фраза из записи · {phrase.notes.length} нот</summary>
    <small>Атаки без соответствия в черновике: {free}. Исключённые наблюдения: {phrase.excluded.length}. Предварительный результат анализа.</small>
    <div className="pathSegments">{phrase.notes.map(note=><button key={note.observation_id} className="secondary" type="button" onClick={()=>onSeek(note.onset_us/1e6)}>
      {seconds(note.onset_us)} с · {pitch(note.midi)} · {fingeringText(note)}
    </button>)}</div>
  </details>;
}

function SpotEvidence({spot,analysis,project,picture,onDismiss}:{spot:ReviewSpot;analysis:Analysis;project:Project;picture:Asset|undefined;onDismiss:()=>void}){
  const [showFrame,setShowFrame]=useState(false);
  const recorded=spot.match?.midi??spot.proposals.find(p=>p.gap?.midi!==undefined)?.gap?.midi;
  const draft=spot.proposals.find(p=>p.before)?.before??project.events.find(event=>event.id===spot.eventId);
  const linkedVideo=project.assets.find(asset=>asset.id===analysis.fusion?.video_asset_id&&asset.has_video&&asset.status==='ready');
  const frameAsset=linkedVideo??picture;
  const visual=spot.segment?.visual??spot.proposals.find(p=>p.visual_evidence)?.visual_evidence;
  const contact=linkedVideo?spot.segment?.visual.contact:undefined;
  const showContact=contact?.status==='possible'&&contact.time_us!==undefined;
  const pts=frameAsset&&!analysis.stale?frameAt(frameAsset, showContact?contact.time_us!:spot.timeUs):undefined;
  return <section className="spotEvidence" aria-label="Свидетельства спорного места">
    <strong>{seconds(spot.timeUs)} с · {spot.proposals.length?'Предложения по этому месту':'Конфликт источников'}</strong>
    <dl>
      {draft&&<><dt>Черновик</dt><dd>{pitch(draft.base_midi)} · {fingeringText(draft)}</dd></>}
      <dt>Запись</dt><dd>{recorded===undefined?'Высота не установлена':pitch(Math.round(recorded))}</dd>
      {visual&&<><dt>Видео</dt><dd>{visual.reason}</dd></>}
    </dl>
    {spot.segment?.path_conflict&&<small>Путь аппликатуры расходится с основной высотой из звука.</small>}
    {spot.segment?.visual.conflict&&<small>Основная высота не согласуется с видимой областью руки.</small>}
    {pts!==undefined&&frameAsset&&<>
      <button type="button" className="secondary" aria-expanded={showFrame} onClick={()=>setShowFrame(!showFrame)}>{showFrame?'Скрыть исходный кадр':'Показать исходный кадр'}</button>
      {showFrame&&<figure>
        <img alt={showContact?'Кадр возможного прижатия':'Кадр у спорного места'} src={`${API}/projects/${project.id}/assets/${frameAsset.id}/frame?time_us=${pts}`}/>
        <figcaption>{frameAsset.name} · {seconds(Math.round(frameAsset.offset_us+pts*frameAsset.scale))} с{showContact?' · возможное прижатие':''}</figcaption>
      </figure>}
    </>}
    {!spot.proposals.length&&<button type="button" className="secondary" onClick={onDismiss}>Отметить место просмотренным</button>}
  </section>;
}

function ProposalCard({proposal:p,visual,disabled,onSeek,onSeekAt,onReview}:{proposal:Proposal;visual?:Fusion['segments'][number]['visual'];disabled:boolean;onSeek:()=>void;onSeekAt?:(time:number)=>void;onReview:(decision:string,choice?:PitchChoice|string)=>Promise<void>}){
  const [choice,setChoice]=useState(''),[confirmed,setConfirmed]=useState(false);
  const selected=p.alternatives[Number(choice)];
  const pitchKind=p.kind==='pitch'||p.kind==='fingering',reviewable=p.actionable||!!p.manual_reviewable;
  if(p.gap){
    return <GapCard proposal={p} gap={p.gap} disabled={disabled} onSeek={onSeek} onDismiss={()=>void onReview('reject')}/>;
  }
  return <article className={`proposalCard ${p.status}`} data-kind={p.kind}><div className="proposalHeading"><strong>{labels[p.kind]||p.kind}</strong><button className="secondary" onClick={onSeek}>{seconds(p.time_us)} с ↗</button></div>
    {pitchKind&&p.before&&<h4>{pitch(p.before.base_midi)} → {p.accepted_midi!==undefined||choice!==''||p.target_midi!==undefined?pitch(p.accepted_midi??(choice!==''?selected?.midi:undefined)??p.target_midi!):'выберите вариант'}</h4>}
    {p.kind==='timing'&&p.before&&<h4>{seconds(p.before.onset_us)} → {seconds(p.target_onset_us!)} с</h4>}
    {p.kind==='sync_anchor'&&<h4>Первая нота → {seconds(p.target_onset_us!)} с</h4>}
    {pitchKind&&p.before&&<small className="reviewBefore">Черновик: {p.before.string} струна · {p.before.fret} лад</small>}
    <span className="miniTag">{p.status==='accepted'?'ПРИНЯТО ВРУЧНУЮ':p.status==='rejected'?'ОТКЛОНЕНО':choice!==''&&selected?.requires_pitch_confirmation?(p.kind==='fingering'?'АППЛИКАТУРА НЕ ПОДТВЕРЖДЕНА':'НЕОДНОЗНАЧНАЯ ВЫСОТА'):p.pitch_status==='strong_audio'?'УСТОЙЧИВАЯ ВЫСОТА':p.pitch_status==='insufficient'?'НЕДОСТАТОЧНО ДАННЫХ':'ЕСТЬ АЛЬТЕРНАТИВЫ'}</span><p>{p.reason}</p>
    {p.kind==='sync_map'&&p.target_anchors?<div className="proposalChange">
      <strong>{p.target_anchors.length} точек по записи</strong>
      <small>{seconds(p.target_anchors[0].time_us)}–{seconds(p.target_anchors.at(-1)!.time_us)} с. Сохраняется привязка курсора, BPM и длительности GP сохраняются.</small>
      <details><summary>Проверить точки</summary>{p.target_anchors.map(a=><button key={a.time_us} type="button" onClick={()=>onSeekAt?.(a.time_us/1e6)}>Доля {a.beat.num/a.beat.den} · {seconds(a.time_us)} с</button>)}</details>
    </div>:<ProposalChange proposal={p} selected={choice!==''?selected:undefined} visual={visual}/>}
    {p.kind==='technique'&&p.measurement&&<TechniqueCandidate proposal={p as Proposal&TechniqueProposal} disabled={disabled||!p.actionable||p.status!=='pending'} onReview={onReview}/>}
    {p.pitch_hypotheses&&<PitchEvidence hypotheses={p.pitch_hypotheses} locked={!!p.blocked_by_locks}/>}
    {pitchKind&&reviewable&&p.status==='pending'&&<><label>Подтвердите высоту и аппликатуру<select aria-label="Аппликатура предложения" value={choice} onChange={e=>{setChoice(e.target.value);setConfirmed(false);}}><option value="">Выберите высоту, струну и лад</option>{p.alternatives.map((a,i)=><option key={i} value={i}>{pitch(a.midi)} · {fingeringText(a)}{a.requires_pitch_confirmation?(p.kind==='fingering'?' · проверить аппликатуру':' · неоднозначная высота'):''}</option>)}</select><small>По звуку конкретная струна не установлена. Другие высоты требуют отдельного подтверждения.</small></label>
      {choice!==''&&selected&&<p className="pitchReviewPreview">Будет записано: {pitch(selected.midi)} · {fingeringText(selected)}. Времена и ритм GP сохраняются.</p>}
      {choice!==''&&selected?.requires_pitch_confirmation&&<label className="check pitchConfirmation"><input type="checkbox" aria-label={p.kind==='fingering'?'Подтверждение аппликатуры':'Подтверждение неоднозначной высоты'} checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/>{p.kind==='fingering'?'Я проверил запись и подтверждаю выбранные струну и лад. Прижатие автоматически не установлено.':'Я прослушал запись и подтверждаю выбранную высоту и струну. Октава автоматически не подтверждена.'}</label>}
    </>}
    {p.status==='pending'&&<div className="inline">{p.kind!=='technique'&&<button className="primary" disabled={disabled||!reviewable||p.kind==='technique'||pitchKind&&(choice===''||!!selected?.requires_pitch_confirmation&&!confirmed)} onClick={()=>void onReview('accept',pitchKind?{...selected,confirm_pitch:confirmed}:undefined)}>{p.kind==='sync_anchor'?'Сохранить якорь начала':p.kind==='sync_map'?'Сохранить привязку фразы':'Принять'}</button>}<button className="secondary" disabled={disabled} onClick={()=>void onReview('reject')}>Отклонить</button></div>}
  </article>;
}

function GapCard({proposal:p,gap,disabled,onSeek,onDismiss}:{proposal:Proposal;gap:NoteGap;disabled:boolean;onSeek:()=>void;onDismiss:()=>void}){
  const candidate=gap.status==='possible_missing_draft'||gap.status==='possible_extra_draft';
  const expected=gap.start_us!==undefined&&gap.end_us!==undefined;
  return <article className={`proposalCard ${p.status}`} data-kind={p.kind} data-gap={gap.status}>
    <div className="proposalHeading">
      <strong>{gapLabels[gap.status]}</strong>
      <button className="secondary" onClick={onSeek}>{seconds(p.time_us)} с ↗</button>
    </div>
    {p.status==='rejected'&&<span className="miniTag">ПРОВЕРЕНО</span>}
    {gap.midi!==undefined&&<h4>{pitch(Math.round(gap.midi))}</h4>}
    {p.before&&<small>Черновик: {pitch(p.before.base_midi)} · {p.before.string} струна · {p.before.fret} лад</small>}
    {expected
      ?<small>{p.before?'Ожидаемое окно':'Окно звука'}: {seconds(gap.start_us!)}–{seconds(gap.end_us!)} с</small>
      :p.before&&<small>Кнопка ведёт ко времени черновика.</small>}
    <p>{p.reason}</p>
    {!!p.alternatives.length&&<div className="proposalChange">
      <strong>Возможная аппликатура</strong>
      <small>{p.alternatives.map(fingeringText).join(' · ')}</small>
      {p.visual_evidence&&<small>{p.visual_evidence.reason}</small>}
    </div>}
    {candidate&&<small>Подсказка для сверки состава партии. Ритм и ноты в GP сохраняются.</small>}
    {p.status==='pending'&&<button type="button" className="secondary" disabled={disabled} onClick={onDismiss}>Отметить проверенным</button>}
  </article>;
}

function ProposalChange({proposal:p,selected,visual}:{proposal:Proposal;selected?:PitchChoice;visual?:Fusion['segments'][number]['visual']}){
  const before=p.before,changed=p.kind==='pitch'||p.kind==='fingering';
  const chosen=p.status==='accepted'?p.accepted_patch:selected;
  const position=(n:{string?:number;fret?:number})=>n.string!==undefined&&n.fret!==undefined?`${n.string} струна · ${n.fret===0?'открытая (0 лад)':n.fret+' лад'}`:'не выбран';
  const moment=(n:number|undefined)=>n===undefined?'нет метки':`${seconds(n)} с`;
  const window=(a:number|undefined,b:number|undefined)=>`${moment(a)} — ${moment(b)}`;
  const pending=p.status==='pending',timing=p.kind==='timing',anchor=p.kind==='sync_anchor',technique=p.kind==='technique';
  const apply=changed||timing||anchor||technique;
  return <section className="proposalChange" aria-label="Изменение после принятия">
    <strong>{p.status==='accepted'?'Применённая правка':p.status==='rejected'?'Отклонённая правка':'После принятия'}</strong>
    <dl>
      {before&&<><dt>Было</dt><dd>{pitch(before.base_midi)} · {position(before)}</dd></>}
      {changed&&<><dt>Будет</dt><dd>{chosen?`${pitch(p.accepted_midi??selected?.midi??p.target_midi!)} · ${position(chosen)}`:pending?'Выберите высоту, струну и лад ниже.':'Вариант не применён.'}</dd></>}
      {before&&<><dt>Начало / конец</dt><dd>{timing?<>{window(before.onset_us,before.offset_us)} → {window(p.target_onset_us,p.target_offset_us)}</>:<>{window(before.onset_us,before.offset_us)}{anchor?' · до пересчёта синхронизации':' · сохраняются'}</>}</dd></>}
      {anchor&&<><dt>Синхронизация</dt><dd>Доля {p.target_beat?`${p.target_beat.num}/${p.target_beat.den}`:'не указана'} → {moment(p.target_onset_us)}. Меняется общая привязка партитуры к записи; нужен новый анализ.</dd></>}
      {technique&&<><dt>Техника GP</dt><dd>По выбранному ниже представлению. Измеренная кривая — свидетельство, обозначение GP — её отдельная аппроксимация.</dd></>}
      <dt>Ритм GP</dt><dd>{apply?'Длительности, точки и темп сохраняются.':'Не меняется: принятие недоступно.'}{timing?' Меняются только метки начала и конца в записи.':''}</dd>
      {!!p.member_ids&&p.member_ids.length>1&&<><dt>Связанные ноты</dt><dd>Общая атака: {p.member_ids.length} нот лиги; правка применяется ко всей группе.</dd></>}
    </dl>
    {!apply&&<p>Это сообщение для ручной проверки. Оно не добавляет и не удаляет ноту автоматически.</p>}
    {changed&&<><small>Аудиооценка основного кандидата: {p.pitch_status==='strong_audio'?'устойчивая аудиооценка':p.pitch_status==='insufficient'?'недостаточно аудиоданных':'есть альтернативы; требуется проверка'}. Струна: {p.status==='accepted'?'выбрана пользователем':'автоматически не подтверждена'}.</small><small>Видео: {visual?visual.reason:'нет связанного свидетельства'}. Контакт пальца автоматически не установлен.</small></>}
    {pending&&p.blocked_by_locks&&<p>Принятие ограничено закреплёнными полями; ограничения показаны у кандидатов.</p>}
    {pending&&!p.actionable&&p.manual_reviewable&&<p>Нужно отдельное ручное подтверждение выбранного варианта.</p>}
    {pending&&!p.actionable&&!p.manual_reviewable&&<p>Принятие заблокировано: {p.reason}</p>}
  </section>;
}

function AudioPlot({analysis:a,time,onSeek}:{analysis:Analysis;time:number;onSeek:(t:number)=>void}){
  const canvas=useRef<HTMLCanvasElement>(null);
  const start=a.features.start_us,end=a.features.frames.at(-1)?.time_us||start+1;
  useEffect(()=>{const el=canvas.current;if(!el)return;const ctx=el.getContext('2d')!;ctx.fillStyle='#0a121b';ctx.fillRect(0,0,600,260);const spec=a.features.spectrogram;spec.forEach((column,x)=>column.forEach((v,y)=>{ctx.fillStyle=`rgba(202,142,73,${Math.min(0.65,v/200)})`;ctx.fillRect(x/spec.length*600,260-(y+1)/80*260,600/spec.length+1,260/80+1);}));
    const lo=69+12*Math.log2(a.config.fmin*a.features.preprocess.pitch_scale/a.config.a4),hi=69+12*Math.log2(a.config.fmax*4*a.features.preprocess.pitch_scale/a.config.a4);
    ctx.fillStyle='#8ea1ad';ctx.font='12px monospace';for(let m=Math.ceil(lo);m<hi;m++){if(m%12===0){const y=260-(m-lo)/(hi-lo)*260;ctx.fillText(pitch(m),3,y);ctx.strokeStyle='#ffffff15';ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(600,y);ctx.stroke();}}
    ctx.lineWidth=2;ctx.strokeStyle='#a5e5d3';ctx.beginPath();let pen=false;a.features.frames.forEach(f=>{if(f.midi===null){pen=false;return;}const x=(f.time_us-start)/(end-start)*600,y=260-(f.midi-lo)/(hi-lo)*260;if(pen)ctx.lineTo(x,y);else ctx.moveTo(x,y);pen=true;});ctx.stroke();
      const x=(time*1e6-start)/(end-start)*600;if(x>=0&&x<=600){ctx.strokeStyle='#ffffff';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,260);ctx.stroke();}
  },[a,time]);
  return <canvas className="audioPlot" ref={canvas} width={600} height={260} aria-label="Траектория высоты и спектрограмма" onClick={e=>{const r=e.currentTarget.getBoundingClientRect();onSeek((start+(e.clientX-r.left)/r.width*(end-start))/1e6);}}/>;
}

function VisualContactDetails({contact,onSeek}:{contact:VisualContact;onSeek:(t:number)=>void}){
  const time=contact.time_us;
  if(contact.status==='possible'&&contact.candidates?.length&&time!==undefined){
    const positions=contact.candidates.map(c=>`${c.string} струна · ${c.physical_fret} физ. лад`).join(', ');
    return <small>Возможное прижатие — {positions}. <button className="secondary" type="button" onClick={()=>onSeek(time/1e6)}>Кадр {seconds(time)} с</button></small>;
  }
  return <small>Перекрытие линий струн: {contact.occluded_strings.join(', ')||'не выделено'}.</small>;
}

function FingeringPaths({fusion:f,onSeek}:{fusion:Fusion;onSeek:(t:number)=>void}){
  const [selected,setSelected]=useState('0');
  const path=f.paths[Number(selected)]||f.paths[0];
  return <details className="fingeringPaths" open>
    <summary>Пути аппликатуры · видео {f.visual_segments}/{f.segments.length}</summary>
    {f.automatic_hand&&<p role="status">
      Автоматическая область: {f.automatic_hand.summary.visible_frames}/{f.automatic_hand.summary.frames} выбранных кадров{f.automatic_hand.cache_hit?' · из кэша':''}.
      {' '}Возможное прижатие: {f.automatic_hand.summary.contact_possible_frames??0} кадров. Контакт пальца не подтверждён.
    </p>}
    <label>Вариант пути<select aria-label="Вариант пути" value={selected} onChange={e=>setSelected(e.target.value)}>
      {f.paths.map((p,i)=><option key={i} value={i}>Путь {i+1} · стоимость {p.cost.toFixed(2)}</option>)}
    </select></label>
    <div className="pathSegments">{f.segments.map((segment,i)=>{
      const step=path?.steps[i];
      const candidate=segment.candidates[step?.candidate_index??0];
      return <article key={segment.event_id}>
        <button className="secondary" onClick={()=>onSeek(segment.onset_us/1e6)}>
          {seconds(segment.onset_us)} с · {candidate.kind==='note'?`${candidate.string} струна · ${candidate.fret} лад · ${pitch(candidate.midi!)}`:candidate.kind==='noise'?'Шум':'Неизвестно'}
        </button>
        <small>{segment.visual.reason}</small>
        {segment.visual.conflict&&<small className="analysisWarning">
          Для основной аудиовысоты нет аппликатуры в видимой области. Проверьте запись и варианты вручную.
        </small>}
        {segment.visual.contact&&<VisualContactDetails contact={segment.visual.contact} onSeek={onSeek}/>}
        {segment.path_conflict&&<small className="analysisWarning">
          Путь расходится с основной аудиовысотой. Для изменения ноты нужен ручной выбор.
        </small>}
        <details>
          <summary>Кандидаты и стоимость</summary>
          {segment.candidates.map((option,j)=>{
            const costs=option.components;
            return <div key={j}>
              {option.kind==='note'?`${option.string}/${option.fret} · ${pitch(option.midi!)}`:option.kind}
              {' '}· {option.cost.toFixed(2)}
              {option.pitch_source==='draft_only'&&' · высота только из черновика'}
              {costs?.audio!==undefined&&<small>
                Звук {costs.audio.toFixed(2)} · положение руки {(costs.visual??0).toFixed(2)} · черновик {(costs.draft??0).toFixed(2)}
                {!!costs.contact&&` · возможное прижатие ${costs.contact.toFixed(2)}`}
                {j===step?.candidate_index&&step.transition_cost!==undefined&&` · переход ${step.transition_cost.toFixed(2)}`}
              </small>}
            </div>;
          })}
        </details>
      </article>;
    })}</div>
  </details>;
}
