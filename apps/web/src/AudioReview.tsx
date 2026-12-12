import {useEffect, useRef, useState} from 'react';
import {api,jsonPost,pitch,seconds} from './types';
import type {Asset,Job,Project} from './types';
import {HandRanges} from './HandRanges';
import {useNeckTracking} from './NeckGeometry';
import {TechniqueCandidate} from './TechniqueCandidate';
import type {TechniqueProposal} from './TechniqueCandidate';
import {Synchronization} from './Synchronization';
import type {SyncDiagnostics} from './Synchronization';
import {PitchEvidence,fingeringText} from './PitchEvidence';
import type {PitchChoice,PitchHypothesis} from './PitchEvidence';

type Proposal={id:string;kind:string;event_id:string|null;time_us:number;status:string;reason:string;actionable:boolean;manual_reviewable?:boolean;blocked_by_locks?:boolean;pitch_hypotheses?:PitchHypothesis[];accepted_midi?:number;pitch_status:string;target_midi?:number;target_onset_us?:number;target_beat?:{num:number;den:number};before?:{base_midi:number;string:number;fret:number;onset_us:number};alternatives:PitchChoice[]}&Partial<TechniqueProposal>;
type Frame={time_us:number;midi:number|null;raw_midi:number|null};
type Candidate={kind:string;midi?:number;string?:number;fret?:number;cost:number};
type Fusion={mode?:string;automatic_hand?:{summary:{frames:number;visible_frames:number;contact_confirmed_frames:number};cache_hit:boolean};visual_segments:number;segments:{event_id:string;onset_us:number;path_conflict:boolean;visual:{reason:string;weight:number;conflict?:boolean;contact?:{status:string;occluded_strings:number[]}};candidates:Candidate[]}[];paths:{cost:number;steps:{candidate_index:number}[]}[]};
type Analysis={id:string;stale:boolean;input_revision:number;warnings:string[];config:{profile:string;alignment:string;fmin:number;fmax:number;a4:number};fusion?:Fusion;proposals:Proposal[];matches:{event_id:string;onset_us:number;offset_us:number;midi:number}[];features:{frames:Frame[];start_us:number;step_us:number;spectrogram:number[][];spectrogram_step_us:number;tuning_cents:number|null;cache_hit:boolean;preprocess:{pitch_scale:number};channel:{selected:number|string};warnings:string[]};alignment:{matched:number;unmatched:number;observations:number;synchronization?:SyncDiagnostics}};
const labels:Record<string,string>={pitch:'Высота',fingering:'Аппликатура',timing:'Начало в записи',sync_anchor:'Якорь первой атаки',unmatched:'Нет соответствия',extra_audio:'Дополнительный звук',technique:'Техника'};

export function AudioReview({project,asset,job,busy,time,onJob,onCommand,onSeek,onError}:{project:Project;asset:Asset|undefined;job:Job|null;busy:boolean;time:number;onJob:(job:Job)=>void;onCommand:(kind:string,payload:unknown)=>Promise<Project|undefined>;onSeek:(time:number,eventId?:string)=>void;onError:(message:string)=>void}){
  const [result,setResult]=useState<Analysis|null>(null),[profile,setProfile]=useState('mono-clean'),[mode,setMode]=useState('order'),[channel,setChannel]=useState('auto'),[speedPitch,setSpeedPitch]=useState('preserved');
  const [filter,setFilter]=useState('pending'),[running,setRunning]=useState(false),[history,setHistory]=useState<{id:string;created_at:string}[]>([]);
  const [techniques,setTechniques]=useState(false);
  const [fusionMode,setFusionMode]=useState('off'),[videoId,setVideoId]=useState('');
  const videos=project.assets.filter(a=>a.has_video&&a.status==='ready'),video=videos.find(a=>a.id===videoId)||videos[0];
  const neck=useNeckTracking(project,video,job,onError);
  const currentProject=useRef(project.id),request=useRef(0);currentProject.current=project.id;
  const load=async(id:string)=>{const order=++request.current;try{const value=await api<Analysis>(`/projects/${project.id}/analyses/${id}`);if(currentProject.current===project.id&&order===request.current)setResult(value);}catch(e){if(currentProject.current===project.id)onError(String(e));}};
  useEffect(()=>{let disposed=false;request.current++;setResult(null);setHistory([]);api<typeof history>(`/projects/${project.id}/analyses`).then(list=>{if(disposed)return;setHistory(list);if(list.length)void load(list.at(-1)!.id);}).catch(e=>{if(!disposed)onError(String(e));});return()=>{disposed=true;};},[project.id]);
  useEffect(()=>{if(result)void load(result.id);},[project.revision]);
  useEffect(()=>{if(job?.analysis_id&&job.status==='completed'){void load(job.analysis_id);api<typeof history>(`/projects/${project.id}/analyses`).then(setHistory).catch(()=>{});}},[job?.id,job?.status]);
  const active=!!job&&['queued','running'].includes(job.status);
  const start=async()=>{if(!asset)return;setRunning(true);try{onJob(await api<Job>(`/projects/${project.id}/analyze`,jsonPost({asset_id:asset.id,expected_revision:project.revision,idempotency_key:crypto.randomUUID(),config:{profile,alignment:mode,channel,speed_pitch:speedPitch,fusion:fusionMode,tracking_id:fusionMode!=='off'?neck.result?.id:null,techniques}})));}catch(e){onError((e as Error).message);}finally{setRunning(false);}};
  return <section className="audioReview settingsPanel"><span className="eyebrow accent">ЗВУК + ЧЕРНОВИК</span><h3>Аудиосверка</h3><p>Анализ выбранного участка. Предложения применяются после вашего подтверждения; струна и лад требуют отдельного выбора.</p>
    <div className="formGrid"><label>Запись<select aria-label="Профиль аудио" value={profile} onChange={e=>setProfile(e.target.value)}><option value="mono-clean">Гитара / бас без фонограммы</option><option value="mix">С фонограммой</option></select></label><label>Черновик<select aria-label="Режим выравнивания" value={mode} onChange={e=>setMode(e.target.value)}><option value="order">Доверять порядку нот</option><option value="rhythm">Ритм примерно верный</option></select></label><label>Канал<select aria-label="Канал анализа" value={channel} onChange={e=>setChannel(e.target.value)}><option value="auto">Автовыбор</option><option value="left">Левый / моно</option><option value="right">Правый</option><option value="sum">Сумма каналов</option></select></label><label>Высота при замедлении<select aria-label="Высота при замедлении" value={speedPitch} onChange={e=>setSpeedPitch(e.target.value)}><option value="preserved">Сохранялась</option><option value="changed">Менялась со скоростью</option><option value="unknown">Неизвестно</option></select></label></div>
    <label className="check"><input aria-label="Кандидаты техник" type="checkbox" checked={techniques} onChange={e=>setTechniques(e.target.checked)}/>Измерять бенды, слайды и вибрато</label>
    <label>Источники<select aria-label="Источники анализа" value={fusionMode} onChange={e=>setFusionMode(e.target.value)}><option value="off">Звук + черновик</option><option value="manual">Звук + видео + черновик · ручная область</option><option value="auto">Звук + видео + черновик · автоматическая область (эксперимент)</option></select></label>
    {fusionMode!=='off'&&<><label>Видео для руки<select aria-label="Видео для руки" value={video?.id||''} onChange={e=>setVideoId(e.target.value)}>{videos.map(v=><option key={v.id} value={v.id}>{v.name}</option>)}</select></label>{!!neck.history.length&&<label>Трекинг для объединения<select aria-label="Трекинг для объединения" value={neck.result?.id||''} onChange={e=>neck.select(e.target.value)}>{neck.history.map((h,i)=><option key={h.id} value={h.id}>Запуск {i+1}</option>)}</select></label>}
      {(!neck.result||neck.result.stale)&&<p className="analysisWarning">Сначала разметьте и отследите область руки во вкладке «Гриф». Нужен актуальный трекинг.</p>}
      {fusionMode==='auto'&&<p className="analysisWarning" role="status">Экспериментальная область руки по цвету. Неподвижная рука может быть видна; перчатки, свет и похожий фон могут дать неизвестный или ошибочный результат. Струна и прижатие не подтверждены.</p>}{fusionMode==='manual'&&video&&<HandRanges project={project} asset={video} busy={busy||active} time={time} onCommand={onCommand} onSeek={onSeek} onError={onError}/>}
    </>}
    <small>Участок {seconds(project.range.start_us)}–{seconds(project.range.end_us)} с · {asset?.name||'Добавьте запись со звуком'}</small><button className="primary full" disabled={!asset||busy||active||running||fusionMode!=='off'&&(!neck.result||neck.result.stale)} onClick={()=>void start()}>Анализировать участок</button>
    {profile==='mix'&&<p className="analysisWarning">Фонограмма может маскировать гитару. Результаты требуют проверки; выделение инструмента не выполняется.</p>}
    {!!history.length&&<label>Сохранённый анализ<select aria-label="Сохранённый анализ" value={result?.id||''} onChange={e=>void load(e.target.value)}>{history.map((h,i)=><option key={h.id} value={h.id}>Запуск {i+1} · {new Date(h.created_at).toLocaleTimeString()}</option>)}</select></label>}
    {result&&<><div className="analysisSummary"><strong>{result.alignment.matched} сопоставлено</strong><span>{result.alignment.unmatched} без соответствия · канал {String(result.features.channel.selected)}{result.features.cache_hit?' · из кэша':''}</span><span>Источники результата: {result.fusion?.mode==='auto'?'звук + видео · автоматическая область':result.fusion?'звук + видео · ручная область':'звук + черновик'}</span></div>
      {result.stale&&<p className="analysisWarning" role="status">Входы изменились после анализа. Повторите анализ перед принятием правок.</p>}
      {result.alignment.synchronization&&<Synchronization data={result.alignment.synchronization} onSeek={t=>onSeek(t)}/>}
      {result.fusion&&<FingeringPaths fusion={result.fusion} onSeek={onSeek}/>}
      <AudioPlot analysis={result} time={time} onSeek={onSeek}/>
      <small>Линия — непрерывная высота · фон — спектр. Щелчок переводит запись к этому времени.</small>
      {result.features.tuning_cents!==null&&<small>Отклонение устойчивых участков от полутона: {result.features.tuning_cents.toFixed(1)} цента. Это не определение строя всех струн.</small>}
      {result.warnings.filter(w=>w!==result.alignment.synchronization?.fallback_reason).map((w,i)=><p className="analysisWarning" key={i}>{w}</p>)}
      <label>Показать<select aria-label="Фильтр предложений" value={filter} onChange={e=>setFilter(e.target.value)}><option value="pending">Требуют проверки</option><option value="pitch">Высота</option><option value="fingering">Аппликатура</option><option value="timing">Время</option><option value="technique">Техники</option><option value="all">Все, включая решения</option></select></label>
      <div className="proposalList">{result.proposals.filter(p=>filter==='all'||filter==='pending'&&p.status==='pending'||p.kind===filter).map(p=><ProposalCard key={`${p.id}-${project.revision}`} proposal={p} disabled={busy||result.stale} onSeek={()=>onSeek(p.time_us/1e6,p.event_id||undefined)} onReview={async(decision,choice)=>{const updated=await onCommand('review',{analysis_id:result.id,proposal_id:p.id,decision,choice});if(updated)void load(result.id);}}/>)}{!result.proposals.length&&<p>Расхождений не найдено. Это не подтверждение правильности всей партии.</p>}</div>
    </>}
  </section>;
}

function ProposalCard({proposal:p,disabled,onSeek,onReview}:{proposal:Proposal;disabled:boolean;onSeek:()=>void;onReview:(decision:string,choice?:PitchChoice|string)=>Promise<void>}){
  const [choice,setChoice]=useState(''),[confirmed,setConfirmed]=useState(false);
  const selected=p.alternatives[Number(choice)];
  const pitchKind=p.kind==='pitch'||p.kind==='fingering',reviewable=p.actionable||!!p.manual_reviewable;
  return <article className={`proposalCard ${p.status}`} data-kind={p.kind}><div className="proposalHeading"><strong>{labels[p.kind]||p.kind}</strong><button className="secondary" onClick={onSeek}>{seconds(p.time_us)} с ↗</button></div>
    {pitchKind&&p.before&&<h4>{pitch(p.before.base_midi)} → {pitch(p.accepted_midi??(choice!==''?selected?.midi:undefined)??p.target_midi!)}</h4>}
    {p.kind==='timing'&&p.before&&<h4>{seconds(p.before.onset_us)} → {seconds(p.target_onset_us!)} с</h4>}
    {p.kind==='sync_anchor'&&<h4>Первая нота → {seconds(p.target_onset_us!)} с</h4>}
    <span className="miniTag">{p.status==='accepted'?'ПРИНЯТО ВРУЧНУЮ':p.status==='rejected'?'ОТКЛОНЕНО':choice!==''&&selected?.requires_pitch_confirmation?(p.kind==='fingering'?'АППЛИКАТУРА НЕ ПОДТВЕРЖДЕНА':'НЕОДНОЗНАЧНАЯ ВЫСОТА'):p.pitch_status==='strong_audio'?'УСТОЙЧИВАЯ ВЫСОТА':p.pitch_status==='insufficient'?'НЕДОСТАТОЧНО ДАННЫХ':'ЕСТЬ АЛЬТЕРНАТИВЫ'}</span><p>{p.reason}</p>
    {p.kind==='technique'&&p.measurement&&<TechniqueCandidate proposal={p as Proposal&TechniqueProposal} disabled={disabled||!p.actionable||p.status!=='pending'} onReview={onReview}/>}
    {p.pitch_hypotheses&&<PitchEvidence hypotheses={p.pitch_hypotheses} locked={!!p.blocked_by_locks}/>}
    {pitchKind&&reviewable&&p.status==='pending'&&<><label>Подтвердите высоту и аппликатуру<select aria-label="Аппликатура предложения" value={choice} onChange={e=>{setChoice(e.target.value);setConfirmed(false);}}><option value="">Выберите высоту, струну и лад</option>{p.alternatives.map((a,i)=><option key={i} value={i}>{pitch(a.midi)} · {fingeringText(a)}{a.requires_pitch_confirmation?(p.kind==='fingering'?' · проверить аппликатуру':' · неоднозначная высота'):''}</option>)}</select><small>По звуку конкретная струна не установлена. Другие высоты требуют отдельного подтверждения.</small></label>
      {choice!==''&&selected&&<p className="pitchReviewPreview">Будет записано: {pitch(selected.midi)} · {fingeringText(selected)}. Времена и ритм GP сохраняются.</p>}
      {choice!==''&&selected?.requires_pitch_confirmation&&<label className="check pitchConfirmation"><input type="checkbox" aria-label={p.kind==='fingering'?'Подтверждение аппликатуры':'Подтверждение неоднозначной высоты'} checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/>{p.kind==='fingering'?'Я проверил запись и подтверждаю выбранные струну и лад. Прижатие автоматически не установлено.':'Я прослушал запись и подтверждаю выбранную высоту и струну. Октава автоматически не подтверждена.'}</label>}
    </>}
    {p.status==='pending'&&<div className="inline">{p.kind!=='technique'&&<button className="primary" disabled={disabled||!reviewable||p.kind==='technique'||pitchKind&&(choice===''||!!selected?.requires_pitch_confirmation&&!confirmed)} onClick={()=>void onReview('accept',pitchKind?{...selected,confirm_pitch:confirmed}:undefined)}>{p.kind==='sync_anchor'?'Сохранить якорь начала':'Принять'}</button>}<button className="secondary" disabled={disabled} onClick={()=>void onReview('reject')}>Отклонить</button></div>}
  </article>;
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

function FingeringPaths({fusion:f,onSeek}:{fusion:Fusion;onSeek:(t:number)=>void}){
  const [selected,setSelected]=useState('0');
  const path=f.paths[Number(selected)]||f.paths[0];
  return <details className="fingeringPaths" open><summary>Пути аппликатуры · видео {f.visual_segments}/{f.segments.length}</summary>
    {f.automatic_hand&&<p role="status">Автоматическая область: {f.automatic_hand.summary.visible_frames}/{f.automatic_hand.summary.frames} выбранных кадров{f.automatic_hand.cache_hit?' · из кэша':''}. Контакт пальца не подтверждён ни на одном кадре.</p>}<p>Несколько вариантов одной последовательности. Высота, время и техника сохраняют отдельную оценку; стоимость пути — эвристика.</p>
    <label>Вариант пути<select aria-label="Вариант пути" value={selected} onChange={e=>setSelected(e.target.value)}>{f.paths.map((p,i)=><option key={i} value={i}>Путь {i+1} · стоимость {p.cost.toFixed(2)}</option>)}</select></label>
    <div className="pathSegments">{f.segments.map((s,i)=>{const c=s.candidates[path?.steps[i]?.candidate_index??0];return <article key={s.event_id}><button className="secondary" onClick={()=>onSeek(s.onset_us/1e6)}>{seconds(s.onset_us)} с · {c.kind==='note'?`${c.string} струна · ${c.fret} лад · ${pitch(c.midi!)}`:c.kind==='noise'?'Шум':'Неизвестно'}</button><small>{s.visual.reason}</small>{s.visual.conflict&&<small className="analysisWarning">Видео и звук расходятся. Высота и альтернативы сохранены; нужна ручная проверка.</small>}{s.visual.contact&&<small>Возможное перекрытие линий струн: {s.visual.contact.occluded_strings.join(', ')||'не выделено'}. Это не подтверждение прижатия.</small>}{s.path_conflict&&<small className="analysisWarning">Путь расходится с основной аудиовысотой. Высота в предложении сохранена; проверьте источники.</small>}<details><summary>Кандидаты и стоимость</summary>{s.candidates.map((a,j)=><div key={j}>{a.kind==='note'?`${a.string}/${a.fret} · ${pitch(a.midi!)}`:a.kind} · {a.cost.toFixed(2)}</div>)}</details></article>;})}</div>
  </details>;
}
