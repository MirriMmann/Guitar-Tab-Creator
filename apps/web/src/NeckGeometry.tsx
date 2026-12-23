import {useEffect,useRef,useState} from 'react';
import './NeckGeometry.css';
import type {CSSProperties,PointerEvent} from 'react';
import {API,api,jsonPost,seconds} from './types';
import type {Asset,Job,Project} from './types';

type Point={x:number;y:number};
type FretLine={fret:number;first:Point;last:Point;role:'fit'|'check'};
export type Calibration={id:string;asset_id:string;track:number;source_pts_us:number;string_count:number;mirrored:boolean;handedness:'right'|'left';frets:FretLine[];string_positions:number[];exclusions:{left:number;top:number;right:number;bottom:number}[]};
type Grid={frets:{fret:number;points:number[][]}[];strings:{string:number;points:number[][]}[]};
type Geometry={matrix:number[][];grid:Grid;fit_rms_px:number;check_errors_px:number[];line_errors?:{fret:number;role:'fit'|'check';errors_px:number[]}[];endpoint_limit_px?:number;warnings:string[];valid:boolean;control_checked:boolean};
export type TrackingFrame={time_us:number;source_pts_us:number;valid_until_us:number;valid:boolean;status:string;reason:string;matrix:number[][]|null;calibration_id?:string;visual_weight:number;plane_taper?:number};
export type Tracking={id:string;asset_id:string;stale:boolean;frames:TrackingFrame[];calibrations:Calibration[];range?:{start_us:number;end_us:number};config?:{sample_fps:number};processed_frames?:number;summary:{frames:number;valid_frames:number;lost_frames:number;coverage:number;source_frames?:number;source_frames_in_range?:number;valid_duration_us?:number;range_duration_us?:number;time_coverage?:number};cache_hit:boolean;warnings:string[]};
type History={id:string;asset_id:string;created_at:string};
export type VisionProject=Project&{vision?:{calibrations:Calibration[]}};

export function useNeckTracking(project:Project|null,asset:Asset|undefined,job:Job|null,onError:(message:string)=>void){
  const [result,setResult]=useState<Tracking|null>(null),[history,setHistory]=useState<History[]>([]);
  const [selected,setSelected]=useState('');
  useEffect(()=>{setSelected('');setResult(null);},[project?.id,asset?.id]);
  useEffect(()=>{if(job?.status==='completed'&&job.project_id===project?.id&&(job.tracking_asset_id||job.asset_id)===asset?.id&&job.tracking_id)setSelected(job.tracking_id);},[job?.tracking_id,project?.id,asset?.id]);
  useEffect(()=>{let disposed=false;if(!project||!asset){setResult(null);return;}
    void (async()=>{try{const list=(await api<History[]>(`/projects/${project.id}/vision/tracks`)).filter(h=>h.asset_id===asset.id);if(disposed)return;setHistory(list);const id=list.some(h=>h.id===selected)?selected:list.at(-1)?.id;if(!id){setResult(null);return;}const r=await api<Tracking>(`/projects/${project.id}/vision/tracks/${id}`);if(!disposed)setResult(r);}catch(e){if(!disposed)onError(String(e));}})();
    return()=>{disposed=true;};
  },[project?.id,asset?.id,project?.revision,job?.id,job?.status,selected]);
  return {result,history,select:setSelected};
}

function transform(h:number[][],x:number,y:number){const d=h[2][0]*x+h[2][1]*y+h[2][2];return [(h[0][0]*x+h[0][1]*y+h[0][2])/d,(h[1][0]*x+h[1][1]*y+h[1][2])/d];}
function makeGrid(h:number[][],c:Calibration,taper=0):Grid{const fs=c.frets.filter(f=>f.role==='fit').map(f=>f.fret),lo=Math.min(...fs),hi=Math.max(...fs),fx=(f:number)=>1-2**(-f/12);return {frets:Array.from({length:hi-lo+1},(_,i)=>({fret:lo+i,points:[transform(h,fx(lo+i),0),transform(h,fx(lo+i),1+taper*fx(lo+i))]})),strings:c.string_positions.map((p,i)=>({string:i+1,points:[transform(h,fx(lo),p*(1+taper*fx(lo))),transform(h,fx(hi),p*(1+taper*fx(hi)))]}))};}
export function frameAt(result:Tracking|null,time:number){return result?.frames.findLast(f=>f.time_us<=time*1e6&&time*1e6<f.valid_until_us);}
function trackingReason(result:Tracking,time:number){
  if(result.range&&(time*1e6<result.range.start_us||time*1e6>=result.range.end_us))return 'Вне выбранного участка';
  if(result.frames.length&&time*1e6<result.frames[0].time_us)return `Первый проверенный кадр — ${seconds(result.frames[0].time_us)} с; до него сетка отключена`;
  return frameAt(result,time)?.reason||'В этом интервале нет проверенной геометрии';
}
function trackingLosses(result:Tracking){
  const losses:{time_us:number;reason:string}[]=[];
  let until=result.range?.start_us??result.frames[0]?.time_us??0;
  result.frames.forEach((f,i)=>{if(f.time_us>until)losses.push({time_us:until,reason:`Нет проверенной геометрии до ${seconds(f.time_us)} с`});if(!f.valid&&(i===0||result.frames[i-1].valid))losses.push(f);until=f.valid_until_us;});
  if(result.range&&until<result.range.end_us)losses.push({time_us:until,reason:`Нет проверенной геометрии до ${seconds(result.range.end_us)} с`});
  return losses;
}
function GridLines({grid,width,height}:{grid:Grid;width:number;height:number}){return <g>{grid.frets.map(f=><g key={f.fret}><line x1={f.points[0][0]*width} y1={f.points[0][1]*height} x2={f.points[1][0]*width} y2={f.points[1][1]*height}/><text x={f.points[0][0]*width} y={f.points[0][1]*height-7}>{f.fret}</text></g>)}{grid.strings.map(s=><line className="stringLine" key={s.string} x1={s.points[0][0]*width} y1={s.points[0][1]*height} x2={s.points[1][0]*width} y2={s.points[1][1]*height}/>)}</g>;}

export function GeometryOverlay({result,time,asset,style,visible,handRanges=[]}:{result:Tracking|null;time:number;asset:Asset;style:CSSProperties;visible:boolean;handRanges?:import('./HandRanges').HandRange[]}){
  if(!visible||!result||result.stale||result.asset_id!==asset.id)return null;
  const frame=frameAt(result,time),calibration=result.calibrations.find(c=>c.id===frame?.calibration_id);
  if(!frame?.valid||!frame.matrix||!calibration)return <span className="gridState lost" role="status">Сетка отключена · {trackingReason(result,time)}</span>;
  const mark=handRanges.find(m=>m.asset_id===asset.id&&m.track===calibration.track&&m.start_pts_us<=(time*1e6-asset.offset_us)/asset.scale&&(time*1e6-asset.offset_us)/asset.scale<m.end_pts_us),fit=calibration.frets.filter(f=>f.role==='fit').map(f=>f.fret);
  const covered=mark&&mark.min_fret>=Math.min(...fit)&&mark.max_fret<=Math.max(...fit);
  const edge=(f:number)=>{const x=1-2**(-f/12);return [transform(frame.matrix!,x,0),transform(frame.matrix!,x,1+(frame.plane_taper||0)*x)];};
  const band=covered&&mark?[...edge(mark.min_fret),...edge(mark.max_fret).reverse()]:null;
  return <><svg className="neckOverlay" viewBox={`0 0 ${asset.width} ${asset.height}`} style={style} aria-label="Сетка грифа">{band&&<polygon aria-label="Ручная область руки" points={band.map(p=>`${p[0]*asset.width},${p[1]*asset.height}`).join(' ')} style={{fill:'#e6b56a35',stroke:'#e6b56a',strokeWidth:2}}/>}<GridLines grid={makeGrid(frame.matrix,calibration,frame.plane_taper||0)} width={asset.width} height={asset.height}/></svg><span className="gridState">{frame.status==='keyframe'?'Ручной ключевой кадр':'Гриф отслеживается'}{mark&&` · рука ${mark.min_fret}–${mark.max_fret}${covered?'':' вне сетки'}`}</span></>;
}

export function NeckPanel({project,asset,time,busy,job,tracking,onJob,onCommand,onError,onSeek,showGrid,onShowGrid}:{project:VisionProject;asset:Asset|undefined;time:number;busy:boolean;job:Job|null;tracking:ReturnType<typeof useNeckTracking>;onJob:(job:Job)=>void;onCommand:(kind:string,payload:unknown)=>Promise<Project|undefined>;onError:(s:string)=>void;onSeek:(time:number)=>void;showGrid:boolean;onShowGrid:(v:boolean)=>void}){
  const [editing,setEditing]=useState<{calibration:Calibration;image:string}|null>(null),[loading,setLoading]=useState(false);
  const keys=(project.vision?.calibrations||[]).filter(c=>c.asset_id===asset?.id&&c.track===project.selected_track);
  const active=!!job&&['queued','running'].includes(job.status);
  const open=async(existing?:Calibration)=>{if(!asset)return;setLoading(true);try{const target=existing?.source_pts_us??Math.max(0,Math.round((time*1e6-asset.offset_us)/asset.scale));const pts=asset.frames_us.find(t=>t>=target)??asset.frames_us.at(-1)!;
    const response=await fetch(`${API}/projects/${project.id}/assets/${asset.id}/frame?time_us=${pts}`);if(!response.ok)throw Error('Не удалось получить исходный кадр');const actual=Number(response.headers.get('X-Frame-PTS-US'));const image=URL.createObjectURL(await response.blob());const count=project.score.tracks.find(t=>t.index===project.selected_track)!.tuning.length;
    setEditing({image,calibration:existing||{id:crypto.randomUUID(),asset_id:asset.id,track:project.selected_track,source_pts_us:actual,string_count:count,mirrored:false,handedness:'right',frets:[],string_positions:Array.from({length:count},(_,i)=>i/(count-1)),exclusions:[]}});
  }catch(e){onError(String(e));}finally{setLoading(false);}};
  const close=()=>{if(editing)URL.revokeObjectURL(editing.image);setEditing(null);};
  useEffect(()=>()=>{if(editing)URL.revokeObjectURL(editing.image);},[editing]);
  const start=async()=>{if(!asset)return;setLoading(true);try{onJob(await api<Job>(`/projects/${project.id}/vision/track`,jsonPost({asset_id:asset.id,expected_revision:project.revision,idempotency_key:crypto.randomUUID()})));}catch(e){onError(String(e));}finally{setLoading(false);}};
  const r=tracking.result,frame=frameAt(r,time);
  return <section className="neckPanel settingsPanel"><span className="eyebrow accent">ГЕОМЕТРИЯ ПО ВИДЕО</span><h3>Гриф и опорные кадры</h3><p>Последовательно отметьте видимые лады, например 0 → 6 → 12 → 21: у каждого сначала конец на тонкой струне, затем на толстой. Все опоры уточняют единую сетку. После потери движения нужен новый опорный кадр.</p>
    <button className="primary full" disabled={!asset||busy||loading||active} onClick={()=>void open()}>Разметить текущий кадр</button>
    {!asset&&<p>Добавьте видео и дождитесь его подготовки.</p>}
    <label className="check"><input type="checkbox" checked={showGrid} onChange={e=>onShowGrid(e.target.checked)}/>Показывать сетку на видео</label>
    <div className="keyframeList">{keys.map(c=><article key={c.id}><button className="secondary" onClick={()=>onSeek((c.source_pts_us*(asset?.scale||1)+(asset?.offset_us||0))/1e6)}>{seconds(c.source_pts_us)} c · PTS</button><span>Лады {c.frets.filter(f=>f.role==='fit').map(f=>f.fret).join(', ')}</span><div className="inline"><button disabled={busy||active} onClick={()=>void open(c)}>Изменить</button><button disabled={busy||active} onClick={()=>void onCommand('calibration',{remove_id:c.id})}>Удалить</button></div></article>)}</div>
    <button className="primary full" disabled={!keys.length||busy||loading||active} onClick={()=>void start()}>Отследить гриф на участке</button>
    {job?.kind==='vision'&&job.project_id===project.id&&job.asset_id===asset?.id&&<div className="trackingJob" role="status"><strong>{job.message}</strong>{active&&job.total_units!=null&&job.stage==='tracking'&&<><progress aria-label="Прогресс трекинга" value={job.completed_units||0} max={job.total_units||1}/><small>{job.completed_units||0}/{job.total_units} выбранных кадров · {Math.round((job.completed_units||0)/Math.max(1,job.total_units)*100)}%</small></>}</div>}
    {!!tracking.history.length&&<label>Результаты<select aria-label="Сохранённый трекинг" value={r?.id||''} onChange={e=>tracking.select(e.target.value)}>{tracking.history.map((h,i)=><option key={h.id} value={h.id}>Запуск {i+1} · {new Date(h.created_at).toLocaleTimeString()}</option>)}</select></label>}
    {r&&<><div className="analysisSummary"><strong>{r.summary.valid_frames}/{r.summary.frames} проверенных кадров с сеткой</strong><span>{(r.summary.coverage*100).toFixed(1)}% проверенных кадров{r.cache_hit?' · результат из кэша':' · новый расчёт'}</span>{r.summary.source_frames!=null&&<span>Исходное видео: {r.summary.source_frames} кадров; на участке: {r.summary.source_frames_in_range}</span>}{r.config&&<span>Выборка: {r.config.sample_fps} кадров/с + ключи и границы{r.processed_frames!=null&&r.processed_frames>r.summary.frames?` · с разгоном от ключа: ${r.processed_frames} кадров`:''}</span>}{r.summary.time_coverage!=null&&<span>Сетка доступна: {seconds(r.summary.valid_duration_us!)} из {seconds(r.summary.range_duration_us!)} с ({(r.summary.time_coverage*100).toFixed(1)}% времени участка)</span>}{r.range&&<span>Участок: {seconds(r.range.start_us)}–{seconds(r.range.end_us)} с</span>}</div><small>Между проверенными кадрами используется последняя геометрия не дольше 150 мс исходного видео. Это не проверка каждого исходного кадра и не оценка точности сетки.</small>{r.stale?<p className="analysisWarning" role="status">Калибровка или видео изменились. Сетка отключена; повторите трекинг.</p>:<><p className={frame?.valid?'trackingGood':'analysisWarning'} role="status">{frame?.valid?'Геометрия доступна на этом кадре':trackingReason(r,time)}</p>{r.frames.length>0&&time*1e6<r.frames[0].time_us&&<button className="secondary full" onClick={()=>onSeek(r.frames[0].time_us/1e6)}>К первому проверенному кадру</button>}</>}
      <h4>Потери и непроверенные интервалы</h4><div className="lossList">{trackingLosses(r).map((f,i)=><button key={`${f.time_us}-${i}`} className="secondary full" onClick={()=>onSeek(f.time_us/1e6)}>{seconds(f.time_us)} с · {f.reason}</button>)}</div><small>После потери перейдите к чёткому кадру и добавьте разметку. Визуальный вклад потерянных и непроверенных интервалов равен нулю.</small></>}
    <small>Сетка пока не определяет нажатую струну или ноту и не изменяет аудиопредложения.</small>
    {editing&&asset&&<CalibrationEditor key={editing.calibration.id} initial={editing.calibration} image={editing.image} asset={asset} project={project} busy={busy} onError={onError} onClose={close} onSave={async c=>{const updated=await onCommand('calibration',c);if(updated)close();else throw Error('Не удалось сохранить кадр. Проверьте ревизию проекта.');}}/>}
  </section>;
}

function CalibrationEditor({initial,image,asset,project,busy,onError,onClose,onSave}:{initial:Calibration;image:string;asset:Asset;project:Project;busy:boolean;onError:(s:string)=>void;onClose:()=>void;onSave:(c:Calibration)=>Promise<void>}){
  const dialog=useRef<HTMLDialogElement>(null),svg=useRef<SVGSVGElement>(null);
  const suggest=(frets:FretLine[])=>[0,6,12,21,project.fret_count,...Array.from({length:project.fret_count+1},(_,i)=>i)].find(f=>f<=project.fret_count&&!frets.some(v=>v.fret===f))??0;
  const [c,setC]=useState(initial),[number,setNumber]=useState(String(suggest(initial.frets))),[stringText,setStringText]=useState(initial.string_positions.join(' '));
  const [mode,setMode]=useState<'fit'|'check'|'mask'>('fit'),[pending,setPending]=useState<Point[]>([]),[geometry,setGeometry]=useState<Geometry|null>(null),[checking,setChecking]=useState(false),[localError,setLocalError]=useState(''),[drag,setDrag]=useState<{line:number;end:'first'|'last'}|null>(null),[previewNonce,setPreviewNonce]=useState(0);
  const generation=useRef(0);
  useEffect(()=>{dialog.current?.showModal();},[]);
  const clearPreview=()=>{generation.current++;setGeometry(null);};
  const edit=(next:Calibration)=>{setC(next);clearPreview();setLocalError('');};
  useEffect(()=>{
    const current=++generation.current,controller=new AbortController();
    setGeometry(null);setChecking(false);
    if(c.frets.filter(f=>f.role==='fit').length<2||drag)return;
    setChecking(true);
    const timer=window.setTimeout(()=>{
      const next={...c,string_positions:stringText.trim().split(/\s+/).map(Number)};
      void api<Geometry>(`/projects/${project.id}/vision/preview`,{...jsonPost(next),signal:controller.signal})
        .then(g=>{if(generation.current===current){setGeometry(g);setLocalError('');}})
        .catch(e=>{if(!controller.signal.aborted&&generation.current===current)setLocalError(String(e));})
        .finally(()=>{if(generation.current===current)setChecking(false);});
    },250);
    return()=>{window.clearTimeout(timer);controller.abort();generation.current++;};
  },[c,stringText,drag,previewNonce,project.id]);
  const point=(e:PointerEvent<SVGSVGElement>)=>{const p=svg.current!.createSVGPoint();p.x=e.clientX;p.y=e.clientY;const v=p.matrixTransform(svg.current!.getScreenCTM()!.inverse());return {x:Math.max(0,Math.min(1,v.x/asset.width)),y:Math.max(0,Math.min(1,v.y/asset.height))};};
  const click=(e:PointerEvent<SVGSVGElement>)=>{if(e.button!==0)return;const p=point(e);const hit=c.frets.flatMap((f,line)=>(['first','last'] as const).map(end=>({line,end,point:f[end]}))).find(v=>Math.hypot((v.point.x-p.x)*asset.width,(v.point.y-p.y)*asset.height)<asset.width*.012);
    if(hit){setDrag({line:hit.line,end:hit.end});e.currentTarget.setPointerCapture(e.pointerId);return;}
    const values=[...pending,p];if(mode==='mask'){if(values.length===2){edit({...c,exclusions:[...c.exclusions,{left:Math.min(values[0].x,p.x),top:Math.min(values[0].y,p.y),right:Math.max(values[0].x,p.x),bottom:Math.max(values[0].y,p.y)}]});setPending([]);}else setPending(values);return;}
    const fret=Number(number);
    if(number.trim()===''||!Number.isInteger(fret)||fret<0||fret>project.fret_count){setLocalError(`Укажите целый номер лада от 0 до ${project.fret_count}`);return;}
    if(c.frets.some(f=>f.fret===fret)){setLocalError(`Лад ${fret} уже отмечен. Перетащите его точки или выберите другой номер`);return;}
    if(c.frets.length>=20){setLocalError('Можно отметить не более 20 ладовых линий');return;}
    if(values.length===2){const frets=[...c.frets,{fret,first:values[0],last:values[1],role:mode}];edit({...c,frets});setPending([]);setNumber(String(suggest(frets)));}else{setLocalError('');setPending(values);}
  };
  const prompts=mode==='mask'?['Первый угол исключаемой области','Противоположный угол области']:[`Лад ${number}: конец у тонкой струны`,`Лад ${number}: конец у толстой струны`];
  return <dialog ref={dialog} className="calibrationDialog" onCancel={e=>{e.preventDefault();onClose();}}><div className="calibrationHeading"><div><span className="eyebrow">ИСХОДНЫЙ КАДР · PTS {seconds(c.source_pts_us)} с</span><h2>Разметка грифа</h2></div><button className="secondary" onClick={onClose} aria-label="Закрыть разметку">✕</button></div>
    <p className="calibrationHelp">Добавляйте видимые лады по очереди, например 0 → 6 → 12 → 21. Каждая опора уточняет общую сетку между крайними отмеченными ладами. Контрольная линия — необязательная независимая проверка.</p>
    <div className="calibrationToolbar"><label>Добавить<select aria-label="Тип разметки" value={mode} onChange={e=>{setMode(e.target.value as typeof mode);setPending([]);}}><option value="fit">Лад для построения сетки</option><option value="check">Независимый контроль</option><option value="mask">Исключаемую область</option></select></label>{mode!=='mask'&&<label>Номер лада<input aria-label="Номер размечаемого лада" type="number" min={0} max={project.fret_count} value={number} onChange={e=>{setNumber(e.target.value);setPending([]);}}/></label>}
      <label className="check"><input type="checkbox" checked={c.mirrored} onChange={e=>edit({...c,mirrored:e.target.checked})}/>Видео зеркальное</label><label>Инструмент<select aria-label="Ориентация инструмента" value={c.handedness} onChange={e=>edit({...c,handedness:e.target.value as Calibration['handedness']})}><option value="right">Праворукий</option><option value="left">Леворукий</option></select></label><button className="secondary" onClick={()=>{edit({...c,frets:[],exclusions:[]});setPending([]);setNumber('0');setMode('fit');}}>Начать разметку заново</button></div>
    <p className="calibrationHelp" role="status">{c.frets.filter(f=>f.role==='fit').length<2?'Для предварительной сетки отметьте минимум два разных лада.':`Сетка строится по ${c.frets.filter(f=>f.role==='fit').length} ладам и автоматически уточняется после изменения точек.`}</p>
    <p className="calibrationPrompt" role="status">{prompts[pending.length]||prompts[0]} · точки можно перетаскивать. Тонкая струна всегда №1; зеркальность не переставляет отмеченные концы.</p>
    {pending.length>0&&<button className="secondary" onClick={()=>setPending([])}>Отменить незавершённую линию</button>}
    <div className="calibrationImage" style={{aspectRatio:`${asset.width}/${asset.height}`}}><img alt="Кадр для разметки грифа" src={image}/><svg ref={svg} viewBox={`0 0 ${asset.width} ${asset.height}`} aria-label="Разметка ладов на кадре" onPointerDown={click} onPointerMove={e=>{if(!drag)return;const p=point(e);edit({...c,frets:c.frets.map((f,i)=>i===drag.line?{...f,[drag.end]:p}:f)});}} onPointerUp={()=>setDrag(null)} onPointerCancel={()=>setDrag(null)}>
      {geometry&&<g className="previewGrid"><GridLines grid={geometry.grid} width={asset.width} height={asset.height}/></g>}
      {c.exclusions.map((r,i)=><rect className="exclusionRect" key={i} x={r.left*asset.width} y={r.top*asset.height} width={(r.right-r.left)*asset.width} height={(r.bottom-r.top)*asset.height}/>)}
      {c.frets.map(f=><g className={f.role==='check'?'checkLine':'fitLine'} key={f.fret}><line x1={f.first.x*asset.width} y1={f.first.y*asset.height} x2={f.last.x*asset.width} y2={f.last.y*asset.height}/>{[f.first,f.last].map((p,i)=><circle key={i} cx={p.x*asset.width} cy={p.y*asset.height} r={asset.width*.006}/>)}<text x={f.first.x*asset.width+10} y={f.first.y*asset.height-10}>{f.fret}{f.role==='check'?' · контроль':''}</text></g>)}
      {pending.map((p,i)=><circle className="pendingPoint" key={i} cx={p.x*asset.width} cy={p.y*asset.height} r={asset.width*.006}/>)}
    </svg></div>
    <div className="calibrationFooter"><div>{localError&&<p className="analysisWarning" role="alert">{localError}</p>}
      <div className="calibrationLines" aria-label="Отмеченные лады">{[...c.frets].sort((a,b)=>a.fret-b.fret).map(f=>{const errors=geometry?.line_errors?.find(v=>v.fret===f.fret);return <div className="calibrationLineRow" key={f.fret} data-fret={f.fret}>
        <strong>Лад {f.fret}</strong><select aria-label={`Назначение лада ${f.fret}`} value={f.role} onChange={e=>{edit({...c,frets:c.frets.map(v=>v.fret===f.fret?{...v,role:e.target.value as FretLine['role']}:v)});setPending([]);}}><option value="fit">Опора сетки</option><option value="check">Независимый контроль</option></select>
        <span className={errors&&Math.max(...errors.errors_px)>(geometry?.endpoint_limit_px??Infinity)?'lineMismatch':''}>{errors?`Тонкая: ${errors.errors_px[0].toFixed(2)} · толстая: ${errors.errors_px[1].toFixed(2)} px`:'Отклонение ещё не рассчитано'}</span>
        <button className="secondary" aria-label={`Удалить лад ${f.fret}`} onClick={()=>{edit({...c,frets:c.frets.filter(v=>v!==f)});setPending([]);}}>×</button>
      </div>;})}</div>
      {c.exclusions.length>0&&<button className="secondary" onClick={()=>edit({...c,exclusions:[]})}>Убрать области исключения</button>}
      <label>Позиции {c.string_count} струн, от 0 до 1<input aria-label="Позиции струн" value={stringText} onChange={e=>{setStringText(e.target.value);clearPreview();}}/></label><small>Равномерные позиции — начальная модель. Уточните промежуточные струны при заметном отклонении.</small>
      {checking&&<p role="status">Уточняем общую сетку…</p>}
      {geometry&&<div className={geometry.valid?'trackingGood':'analysisWarning'} role="status"><strong>{geometry.valid?'Сетка согласована с разметкой':'Сетка расходится с разметкой'}</strong><p>Среднее отклонение опор: {geometry.fit_rms_px.toFixed(2)} px{geometry.endpoint_limit_px!==undefined&&` · предел для конца линии: ${geometry.endpoint_limit_px.toFixed(2)} px`}</p>{!geometry.line_errors&&<p>Для отклонений каждого конца перезапустите сервер после обновления приложения.</p>}{geometry.warnings.map(w=><p key={w}>{w}</p>)}<p>Сетка ограничена крайними опорными ладами. Чтобы продолжить её, добавьте следующий видимый лад.</p></div>}
    </div><div className="inline"><button className="secondary" disabled={c.frets.filter(f=>f.role==='fit').length<2||checking||!!drag} onClick={()=>{clearPreview();setPreviewNonce(v=>v+1);}}>Проверить сетку</button><button className="primary" disabled={!geometry?.valid||busy||checking||pending.length>0||!!drag} onClick={()=>{setLocalError('');void onSave({...c,string_positions:stringText.trim().split(/\s+/).map(Number)}).catch(e=>setLocalError(String(e)));}}>Сохранить ключевой кадр</button></div></div>
  </dialog>;
}
