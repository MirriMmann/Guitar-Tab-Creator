import {useState} from 'react';
import {api,jsonPost} from './types';
import './StorageManager.css';

type Entry={id:string;name:string;created_at:string;revision:number;bytes:number;cache_bytes:number;cleanable:boolean};
type Usage={projects:Entry[];cache_bytes:number;free_disk_bytes:number};
type Result={removed_bytes:number;deleted_project_ids:string[];free_disk_bytes:number};
const size=(bytes:number)=>bytes>=1024**3?`${(bytes/1024**3).toFixed(2)} ГБ`:bytes>=1024**2?`${(bytes/1024**2).toFixed(1)} МБ`:bytes>=1024?`${(bytes/1024).toFixed(1)} КБ`:`${bytes} Б`;

export function StorageManager({disabled,onChanged,onError}:{disabled:boolean;onChanged:(ids:string[])=>void;onError:(message:string)=>void}){
  const [usage,setUsage]=useState<Usage|null>(null),[selected,setSelected]=useState<string[]>([]),[busy,setBusy]=useState(false),[confirm,setConfirm]=useState(false),[message,setMessage]=useState('');
  const load=async()=>{setBusy(true);try{setUsage(await api<Usage>('/storage/usage'));setSelected([]);setConfirm(false);}catch(e){onError(String(e));}finally{setBusy(false);}};
  const chosen=usage?.projects.filter(p=>selected.includes(p.id))||[];
  const clean=async(action:'cache'|'projects')=>{setBusy(true);setMessage('');try{
    const result=await api<Result>('/storage/cleanup',jsonPost(action==='cache'?{action}:{action,projects:chosen.map(p=>({id:p.id,revision:p.revision}))}));
    onChanged(result.deleted_project_ids);setConfirm(false);setSelected([]);
    setMessage(`Удалены файлы объёмом ${size(result.removed_bytes)}. Свободно на диске: ${size(result.free_disk_bytes)}.`);
    setUsage(await api<Usage>('/storage/usage'));
  }catch(e){onError(String(e));setConfirm(false);}finally{setBusy(false);}};
  const blocked=busy||disabled;
  return <details className="storageManager"><summary>Очистка места</summary>
    <p>Удалите старые тестовые проекты или пересчитываемый кэш. Очистка работает с хранилищем этого приложения.</p>
    <button className="secondary" disabled={blocked} onClick={()=>void load()}>{usage?'Обновить список и размеры':'Показать проекты и размеры'}</button>
    {usage&&<><p>Свободно: {size(usage.free_disk_bytes)} · кэш: {size(usage.cache_bytes)}</p>
      <button className="secondary" disabled={blocked||!usage.cache_bytes} onClick={()=>void clean('cache')}>Очистить кэш анализа</button>
      <small>Сохранённые ноты, история, результаты анализа и медиа остаются. Следующий анализ заново рассчитает признаки.</small>
      <div className="inline"><button className="secondary" disabled={blocked||!usage.projects.some(p=>p.cleanable)} onClick={()=>{setSelected(usage.projects.filter(p=>p.cleanable).map(p=>p.id));setConfirm(false);}}>Выбрать все проекты</button><button className="secondary" disabled={blocked||!selected.length} onClick={()=>{setSelected([]);setConfirm(false);}}>Снять выбор</button></div>
      <div className="cleanupProjects">{usage.projects.map(p=><label key={p.id}><input type="checkbox" aria-label={`Выбрать проект ${p.name}`} disabled={blocked||!p.cleanable} checked={selected.includes(p.id)} onChange={e=>{setSelected(e.target.checked?[...selected,p.id]:selected.filter(id=>id!==p.id));setConfirm(false);}}/><span>{p.name}<small>{p.cleanable?`${size(p.bytes)} · ${new Date(p.created_at).toLocaleString()}`:'Очистка недоступна: файловая ссылка или ошибка доступа'}</small></span></label>)}</div>
      {!usage.projects.length&&<p>Нет сохранённых проектов.</p>}
      <button className="danger" disabled={blocked||!chosen.length} onClick={()=>setConfirm(true)}>Удалить выбранные проекты ({chosen.length})</button>
      {confirm&&<div className="cleanupConfirm" role="alertdialog" aria-modal="false" aria-label="Подтверждение удаления проектов"><strong>Удалить {chosen.length} проектов без возможности отмены?</strong><ul>{chosen.map(p=><li key={p.id}>{p.name} · {new Date(p.created_at).toLocaleString()}</li>)}</ul><p>Будут удалены копии GP и медиа внутри выбранных проектов, правки и история — {size(chosen.reduce((sum,p)=>sum+p.bytes,0))}. Если проект нужен, сначала скачайте его архив во вкладке «Файлы». Исходные файлы за пределами хранилища приложения не удаляются.</p><div className="inline"><button className="secondary" disabled={blocked} onClick={()=>setConfirm(false)}>Отмена удаления</button><button className="danger" disabled={blocked} onClick={()=>void clean('projects')}>Да, удалить проекты</button></div></div>}
    </>}
    {busy&&<p role="status">Обработка хранилища…</p>}{message&&<p role="status">{message}</p>}
  </details>;
}
