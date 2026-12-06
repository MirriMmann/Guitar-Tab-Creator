import {useEffect,useState} from 'react';
import type {Asset,Project} from './types';
import {seconds} from './types';
import './HandRanges.css';

export type HandRange={id:string;asset_id:string;track:number;start_pts_us:number;end_pts_us:number;min_fret:number;max_fret:number};
export function HandRanges({project,asset,busy,time,onCommand,onSeek,onError}:{project:Project;asset:Asset;busy:boolean;time:number;onCommand:(kind:string,payload:unknown)=>Promise<Project|undefined>;onSeek:(time:number)=>void;onError:(message:string)=>void}){
  const [editing,setEditing]=useState(''),[start,setStart]=useState('0'),[end,setEnd]=useState('1'),[lo,setLo]=useState('0'),[hi,setHi]=useState('5');
  const master=(pts:number)=>pts*asset.scale+asset.offset_us;
  const marks=(project.vision?.hand_ranges||[]).filter(v=>v.asset_id===asset.id&&v.track===project.selected_track);
  useEffect(()=>{setEditing('');setStart(seconds(Math.max(asset.offset_us,project.range.start_us)));setEnd(seconds(Math.min(master(asset.duration_us),project.range.end_us)));},[project.id,project.selected_track,asset.id]);
  const save=async()=>{const a=(Number(start)*1e6-asset.offset_us)/asset.scale,b=(Number(end)*1e6-asset.offset_us)/asset.scale;
    if(![a,b,Number(lo),Number(hi)].every(Number.isFinite)){onError('Введите время и лады числами');return;}
    const updated=await onCommand('hand_range',{id:editing||crypto.randomUUID(),asset_id:asset.id,track:project.selected_track,start_pts_us:Math.round(a),end_pts_us:Math.round(b),min_fret:Number(lo),max_fret:Number(hi)});if(updated)setEditing('');};
  return <fieldset className="handRanges"><legend>Ручная область руки</legend><p>Отметьте широкий диапазон физических ладов на всём интервале звука. Лады считаются от порожка, включая каподастр. Струна и контакт здесь не отмечаются.</p>
    <div className="formGrid"><label>Начало, с<input aria-label="Рука начало" type="number" step="0.001" value={start} onChange={e=>setStart(e.target.value)}/></label><label>Конец, с<input aria-label="Рука конец" type="number" step="0.001" value={end} onChange={e=>setEnd(e.target.value)}/></label><label>Первый лад<input aria-label="Рука первый лад" type="number" min="0" max={project.fret_count} value={lo} onChange={e=>setLo(e.target.value)}/></label><label>Последний лад<input aria-label="Рука последний лад" type="number" min="0" max={project.fret_count} value={hi} onChange={e=>setHi(e.target.value)}/></label></div>
    <div className="inline"><button className="secondary" disabled={busy} onClick={()=>setStart(time.toFixed(3))}>Начало от курсора</button><button className="primary" disabled={busy} onClick={()=>void save()}>{editing?'Обновить область':'Сохранить область'}</button>{editing&&<button className="secondary" onClick={()=>setEditing('')}>Отмена</button>}</div>
    {marks.map(m=><article key={m.id} className="proposalCard"><button className="secondary" onClick={()=>onSeek(master(m.start_pts_us)/1e6)}>{seconds(master(m.start_pts_us))}–{seconds(master(m.end_pts_us))} с · лады {m.min_fret}–{m.max_fret}</button><div className="inline"><button className="secondary" disabled={busy} onClick={()=>{setEditing(m.id);setStart(seconds(master(m.start_pts_us)));setEnd(seconds(master(m.end_pts_us)));setLo(String(m.min_fret));setHi(String(m.max_fret));}}>Изменить область</button><button className="secondary" disabled={busy} onClick={()=>void onCommand('hand_range',{remove_id:m.id})}>Удалить область</button></div></article>)}
    <small>Отметки сохраняются с историей. При потере сетки, за пределами её ладов или при смене области внутри звука видеовклад равен нулю.</small>
  </fieldset>;
}
