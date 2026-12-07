import {useEffect,useRef,useState} from 'react';
import {api,jsonPost,seconds} from './types';
import type {Project} from './types';
import './RhythmPanel.css';

type Grid={bpm:number;origin_us:number;beat_times:{beat:{num:number;den:number};time_us:number}[]};
type Plan={id:string;stale:boolean;warnings:string[];tempo_candidates:{bpm:number;origin_us:number;cost:number}[];variants:{subdivision:number;sustain:string;cost:number;bars:number;actionable:boolean;blocked_reason:string|null;max_onset_error_ms:number|null;events:{event_id:string;onset_us:number;offset_us:number;start_tick:number;end_tick:number;onset_error_ms:number;offset_error_ms:number}[]}[]};
export function RhythmPanel({project,busy,time,onCommand,onSeek,onError}:{project:Project;busy:boolean;time:number;onCommand:(kind:string,payload:unknown)=>Promise<Project|undefined>;onSeek:(t:number)=>void;onError:(message:string)=>void}){
  const saved=project.rhythm_grids?.[String(project.selected_track)];
  const [bpm,setBpm]=useState(String(saved?.bpm??120)),[origin,setOrigin]=useState(seconds(saved?.origin_us??0)),[points,setPoints]=useState(saved?.beat_times.map(p=>`${p.beat.num/p.beat.den}:${seconds(p.time_us)}`).join(' ')||'');
  const [analyses,setAnalyses]=useState<{id:string;created_at:string}[]>([]),[analysis,setAnalysis]=useState(''),[source,setSource]=useState('analysis'),[plan,setPlan]=useState<Plan|null>(null),[variant,setVariant]=useState('0'),[pending,setPending]=useState(false);
  const taps=useRef<number[]>([]),[tapCount,setTapCount]=useState(0);
  const generation=useRef(0),previewPending=useRef(false);
  useEffect(()=>{setBpm(String(saved?.bpm??120));setOrigin(seconds(saved?.origin_us??0));setPoints(saved?.beat_times.map(p=>`${p.beat.num/p.beat.den}:${seconds(p.time_us)}`).join(' ')||'');},[project.id,project.selected_track,JSON.stringify(saved)]);
  const load=async(id:string)=>{if(previewPending.current)return;const request=++generation.current;const result=await api<Plan>(`/projects/${project.id}/rhythm/plans/${id}`);if(request===generation.current&&!previewPending.current)setPlan(result);};
  useEffect(()=>{let disposed=false;setPlan(null);void (async()=>{try{const list=await api<typeof analyses>(`/projects/${project.id}/analyses`);if(disposed)return;setAnalyses(list);setAnalysis(list.at(-1)?.id||'');const plans=await api<{id:string}[]>(`/projects/${project.id}/rhythm/plans`);if(!disposed&&plans.length)await load(plans.at(-1)!.id);}catch(e){if(!disposed)onError(String(e));}})();return()=>{disposed=true;};},[project.id,project.selected_track]);
  useEffect(()=>{if(plan)void load(plan.id).catch(e=>onError(String(e)));},[project.revision]);
  const grid=():Grid=>{if(!bpm.trim()||!origin.trim())throw new Error('Заполните темп и начало сетки');return {bpm:Number(bpm),origin_us:Math.round(Number(origin)*1e6),beat_times:points.trim()?points.trim().split(/\s+/).map(p=>{const pair=p.split(':');if(pair.length!==2||pair.some(v=>!v.trim()||!Number.isFinite(Number(v))))throw new Error('Точки сетки: доля:секунды');const [b,t]=pair.map(Number);return {beat:{num:Math.round(b*1000000),den:1000000},time_us:Math.round(t*1e6)};}):[]};};
  const changed=()=>{generation.current++;setPlan(null);};
  const save=async()=>{const updated=await onCommand('rhythm_grid',grid());return updated;};
  const preview=async()=>{const request=++generation.current;previewPending.current=true;setPending(true);try{const updated=await save();if(!updated)return;const p=await api<Plan>(`/projects/${project.id}/rhythm/preview`,jsonPost({source,analysis_id:source==='analysis'?analysis:null}));if(request===generation.current){setPlan(p);setVariant('0');}}catch(e){onError(String(e));}finally{previewPending.current=false;setPending(false);}};
  const tap=()=>{const now=performance.now();if(taps.current.length&&now-taps.current.at(-1)!>2200)taps.current=[];taps.current.push(now);taps.current=taps.current.slice(-12);setTapCount(taps.current.length);if(taps.current.length>=3){const intervals=taps.current.slice(1).map((v,i)=>v-taps.current[i]).sort((a,b)=>a-b);setBpm((60000/intervals[Math.floor(intervals.length/2)]).toFixed(2));changed();}};
  const v=plan?.variants[Number(variant)];
  return <section className="settingsPanel rhythmPanel"><span className="eyebrow accent">ВРЕМЯ ЗАПИСИ → НОТНЫЙ РИТМ</span><h3>Ритм и темповая сетка</h3><p>Предварительный просмотр всей выбранной моноголосной партии 4/4. Порядок и высота звуков сохраняются; длительные звуки могут быть разбиты лигами.</p>
    <div className="formGrid"><label>Темп, BPM<input aria-label="Темп сетки" type="number" min="30" max="300" step="0.01" value={bpm} onChange={e=>{setBpm(e.target.value);changed();}}/></label><label>Нулевая доля, с<input aria-label="Начало сетки" type="number" step="0.001" value={origin} onChange={e=>{setOrigin(e.target.value);changed();}}/></label></div>
    <div className="inline"><button className="secondary" onClick={tap}>Tap tempo · {tapCount}</button><button className="secondary" onClick={()=>{setOrigin(time.toFixed(3));changed();}}>Начало от курсора</button></div>
    <label>Доли для рубато · доля:секунды<input aria-label="Точки темповой сетки" placeholder="0:1.2 4:3.2 8:5.5" value={points} onChange={e=>{setPoints(e.target.value);changed();}}/></label><small>Первая точка: доля 0 во времени начала сетки. Каждая следующая пара задаёт свой темп. Без точек используется BPM.</small>
    <button className="secondary full" disabled={busy||pending} onClick={()=>void save().catch(e=>onError(String(e)))}>Сохранить сетку</button>
    <label>Времена для восстановления<select aria-label="Источник времён ритма" value={source} onChange={e=>{setSource(e.target.value);changed();}}><option value="analysis">Сопоставления аудиоанализа</option><option value="manual">Ручные времена / текущая партитура</option></select></label>
    {source==='analysis'&&<label>Аудиоанализ<select aria-label="Анализ для ритма" value={analysis} onChange={e=>{setAnalysis(e.target.value);changed();}}>{analyses.map((a,i)=><option value={a.id} key={a.id}>Запуск {i+1} · {new Date(a.created_at).toLocaleTimeString()}</option>)}</select></label>}
    <button className="primary full" disabled={busy||pending||source==='analysis'&&!analysis} onClick={()=>void preview()}>Предпросмотр ритма</button>
    {plan&&<><div className="tempoCandidates">{plan.tempo_candidates.map((c,i)=><button className="secondary" key={i} onClick={()=>{setBpm(String(c.bpm));setOrigin(seconds(c.origin_us));setPoints('');changed();}}>{c.bpm} BPM · фаза {seconds(c.origin_us)} с</button>)}</div>
      {plan.stale&&<p className="analysisWarning">План ритма устарел. Повторите предварительный просмотр.</p>}
      <label>Вариант ритма<select aria-label="Вариант ритма" value={variant} onChange={e=>setVariant(e.target.value)}>{plan.variants.map((a,i)=><option key={i} value={i}>1/{a.subdivision} · {a.sustain==='next'?'до следующей атаки':'по окончанию звука'} · {a.bars} такт.</option>)}</select></label>
      {v&&<><p>Максимальное округление атаки: {v.max_onset_error_ms?.toFixed(1)??'—'} мс. Лиги и паузы расставляются по выбранным длительностям.</p><div className="rhythmEvents">{v.events.map(e=><article key={e.event_id}><button className="secondary" onClick={()=>onSeek(e.onset_us/1e6)}>{seconds(e.onset_us)} с → доля {(e.start_tick/4).toFixed(2)}</button><small>Атака {e.onset_error_ms.toFixed(1)} мс · конец {e.offset_error_ms.toFixed(1)} мс</small></article>)}</div>
      {!v.actionable&&<p className="analysisWarning">{v.blocked_reason}</p>}{plan.warnings.map((w,i)=><p className="analysisWarning" key={i}>{w}</p>)}
      <button className="primary full" disabled={busy||pending||plan.stale||!v.actionable} onClick={()=>void onCommand('rhythm_apply',{plan_id:plan.id,variant:Number(variant)})}>Применить выбранный ритм</button></>}
    </>}
  </section>;
}
