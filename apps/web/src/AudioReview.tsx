import {useEffect, useRef, useState} from 'react';
import {api,jsonPost,pitch,seconds} from './types';
import type {Asset,Job,Project} from './types';

type Proposal={id:string;kind:string;event_id:string|null;time_us:number;status:string;reason:string;actionable:boolean;pitch_status:string;target_midi?:number;target_onset_us?:number;before?:{base_midi:number;string:number;fret:number;onset_us:number};alternatives:{string:number;fret:number;midi:number}[]};
type Frame={time_us:number;midi:number|null;raw_midi:number|null};
type Analysis={id:string;stale:boolean;input_revision:number;warnings:string[];config:{profile:string;alignment:string;fmin:number;fmax:number;a4:number};proposals:Proposal[];matches:{event_id:string;onset_us:number;offset_us:number;midi:number}[];features:{frames:Frame[];start_us:number;step_us:number;spectrogram:number[][];spectrogram_step_us:number;tuning_cents:number|null;cache_hit:boolean;preprocess:{pitch_scale:number};channel:{selected:number|string};warnings:string[]};alignment:{matched:number;unmatched:number;observations:number}};
const labels:Record<string,string>={pitch:'Высота',timing:'Начало в записи',unmatched:'Нет соответствия',extra_audio:'Дополнительный звук'};

export function AudioReview({project,asset,job,busy,time,onJob,onCommand,onSeek,onError}:{project:Project;asset:Asset|undefined;job:Job|null;busy:boolean;time:number;onJob:(job:Job)=>void;onCommand:(kind:string,payload:unknown)=>Promise<Project|undefined>;onSeek:(time:number,eventId?:string)=>void;onError:(message:string)=>void}){
  const [result,setResult]=useState<Analysis|null>(null),[profile,setProfile]=useState('mono-clean'),[mode,setMode]=useState('order'),[channel,setChannel]=useState('auto'),[speedPitch,setSpeedPitch]=useState('preserved');
  const [filter,setFilter]=useState('pending'),[running,setRunning]=useState(false),[history,setHistory]=useState<{id:string;created_at:string}[]>([]);
  const load=async(id:string)=>{try{setResult(await api<Analysis>(`/projects/${project.id}/analyses/${id}`));}catch(e){onError(String(e));}};
  useEffect(()=>{setResult(null);api<typeof history>(`/projects/${project.id}/analyses`).then(list=>{setHistory(list);if(list.length)void load(list.at(-1)!.id);}).catch(e=>onError(String(e)));},[project.id]);
  useEffect(()=>{if(result)void load(result.id);},[project.revision]);
  useEffect(()=>{if(job?.analysis_id&&job.status==='completed'){void load(job.analysis_id);api<typeof history>(`/projects/${project.id}/analyses`).then(setHistory).catch(()=>{});}},[job?.id,job?.status]);
  const active=!!job&&['queued','running'].includes(job.status);
  const start=async()=>{if(!asset)return;setRunning(true);try{onJob(await api<Job>(`/projects/${project.id}/analyze`,jsonPost({asset_id:asset.id,expected_revision:project.revision,idempotency_key:crypto.randomUUID(),config:{profile,alignment:mode,channel,speed_pitch:speedPitch}})));}catch(e){onError((e as Error).message);}finally{setRunning(false);}};
  return <section className="audioReview settingsPanel"><span className="eyebrow accent">ЗВУК + ЧЕРНОВИК</span><h3>Аудиосверка</h3><p>Анализ выбранного участка. Предложения применяются после вашего подтверждения; струна и лад требуют отдельного выбора.</p>
    <div className="formGrid"><label>Запись<select aria-label="Профиль аудио" value={profile} onChange={e=>setProfile(e.target.value)}><option value="mono-clean">Гитара / бас без фонограммы</option><option value="mix">С фонограммой</option></select></label><label>Черновик<select aria-label="Режим выравнивания" value={mode} onChange={e=>setMode(e.target.value)}><option value="order">Доверять порядку нот</option><option value="rhythm">Ритм примерно верный</option></select></label><label>Канал<select aria-label="Канал анализа" value={channel} onChange={e=>setChannel(e.target.value)}><option value="auto">Автовыбор</option><option value="left">Левый / моно</option><option value="right">Правый</option><option value="sum">Сумма каналов</option></select></label><label>Высота при замедлении<select aria-label="Высота при замедлении" value={speedPitch} onChange={e=>setSpeedPitch(e.target.value)}><option value="preserved">Сохранялась</option><option value="changed">Менялась со скоростью</option><option value="unknown">Неизвестно</option></select></label></div>
    <small>Участок {seconds(project.range.start_us)}–{seconds(project.range.end_us)} с · {asset?.name||'Добавьте запись со звуком'}</small><button className="primary full" disabled={!asset||busy||active||running} onClick={()=>void start()}>Анализировать участок</button>
    {profile==='mix'&&<p className="analysisWarning">Фонограмма может маскировать гитару. Результаты требуют проверки; выделение инструмента не выполняется.</p>}
    {!!history.length&&<label>Сохранённый анализ<select aria-label="Сохранённый анализ" value={result?.id||''} onChange={e=>void load(e.target.value)}>{history.map((h,i)=><option key={h.id} value={h.id}>Запуск {i+1} · {new Date(h.created_at).toLocaleTimeString()}</option>)}</select></label>}
    {result&&<><div className="analysisSummary"><strong>{result.alignment.matched} сопоставлено</strong><span>{result.alignment.unmatched} без соответствия · канал {String(result.features.channel.selected)}{result.features.cache_hit?' · из кэша':''}</span></div>
      {result.stale&&<p className="analysisWarning" role="status">Входы изменились после анализа. Повторите анализ перед принятием правок.</p>}
      <AudioPlot analysis={result} time={time} onSeek={onSeek}/>
      <small>Линия — непрерывная высота · фон — спектр. Щелчок переводит запись к этому времени.</small>
      {result.features.tuning_cents!==null&&<small>Отклонение устойчивых участков от полутона: {result.features.tuning_cents.toFixed(1)} цента. Это не определение строя всех струн.</small>}
      {result.warnings.map((w,i)=><p className="analysisWarning" key={i}>{w}</p>)}
      <label>Показать<select aria-label="Фильтр предложений" value={filter} onChange={e=>setFilter(e.target.value)}><option value="pending">Требуют проверки</option><option value="pitch">Высота</option><option value="timing">Время</option><option value="all">Все, включая решения</option></select></label>
      <div className="proposalList">{result.proposals.filter(p=>filter==='all'||filter==='pending'&&p.status==='pending'||p.kind===filter).map(p=><ProposalCard key={`${p.id}-${project.revision}`} proposal={p} disabled={busy||result.stale} onSeek={()=>onSeek(p.time_us/1e6,p.event_id||undefined)} onReview={async(decision,choice)=>{const updated=await onCommand('review',{analysis_id:result.id,proposal_id:p.id,decision,choice});if(updated)void load(result.id);}}/>)}{!result.proposals.length&&<p>Расхождений не найдено. Это не подтверждение правильности всей партии.</p>}</div>
    </>}
  </section>;
}

function ProposalCard({proposal:p,disabled,onSeek,onReview}:{proposal:Proposal;disabled:boolean;onSeek:()=>void;onReview:(decision:string,choice?:{string:number;fret:number})=>Promise<void>}){
  const [choice,setChoice]=useState('');
  const selected=p.alternatives[Number(choice)];
  return <article className={`proposalCard ${p.status}`} data-kind={p.kind}><div className="proposalHeading"><strong>{labels[p.kind]||p.kind}</strong><button className="secondary" onClick={onSeek}>{seconds(p.time_us)} с ↗</button></div>
    {p.kind==='pitch'&&p.before&&<h4>{pitch(p.before.base_midi)} → {pitch(p.target_midi!)}</h4>}
    {p.kind==='timing'&&p.before&&<h4>{seconds(p.before.onset_us)} → {seconds(p.target_onset_us!)} с</h4>}
    <span className="miniTag">{p.status==='accepted'?'ПРИНЯТО ВРУЧНУЮ':p.status==='rejected'?'ОТКЛОНЕНО':p.pitch_status==='strong_audio'?'УСТОЙЧИВАЯ ВЫСОТА':p.pitch_status==='insufficient'?'НЕДОСТАТОЧНО ДАННЫХ':'ЕСТЬ АЛЬТЕРНАТИВЫ'}</span><p>{p.reason}</p>
    {p.kind==='pitch'&&p.actionable&&p.status==='pending'&&<label>Подтвердите аппликатуру<select aria-label="Аппликатура предложения" value={choice} onChange={e=>setChoice(e.target.value)}><option value="">Выберите струну и лад</option>{p.alternatives.map((a,i)=><option key={i} value={i}>{a.string} струна · {a.fret} лад</option>)}</select><small>По звуку конкретная струна не установлена.</small></label>}
    {p.status==='pending'&&<div className="inline"><button className="primary" disabled={disabled||!p.actionable||p.kind==='pitch'&&choice===''} onClick={()=>void onReview('accept',p.kind==='pitch'?selected:undefined)}>Принять</button><button className="secondary" disabled={disabled} onClick={()=>void onReview('reject')}>Отклонить</button></div>}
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
