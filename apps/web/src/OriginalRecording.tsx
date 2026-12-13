import {useEffect,useState} from 'react';
import {api,type OriginalMediaStatus,type Project,type Job} from './types';

export function OriginalRecording({project,job,busy,revisionPending,checkVersion,onPrepare,onRefresh}:{project:Project;job:Job|null;busy:boolean;revisionPending:boolean;checkVersion:number;onPrepare:()=>void;onRefresh:()=>void}){
  const [status,setStatus]=useState<OriginalMediaStatus|null>(null);
  const [error,setError]=useState('');
  useEffect(()=>{
    let disposed=false;
    setStatus(null);setError('');
    api<OriginalMediaStatus>('/projects/'+project.id+'/research/original-media').then(result=>{
      if(!disposed)setStatus(result);
    }).catch(e=>{if(!disposed)setError((e as Error).message);});
    return()=>{disposed=true;};
  },[project.id,project.revision,job?.id,job?.status,checkVersion]);
  const state=status?.status;
  const ready=status?.status==='ready'&&!revisionPending&&project.assets.some(a=>a.id===status.asset_id&&a.draft_original_recording===true&&a.status==='ready');
  const active=state==='preparing'||(job?.asset_id===status?.asset_id&&['queued','running'].includes(job?.status||''));
  return <section className="originalRecording" aria-label="Исходная запись черновика">
    <strong>Проект сохранён · предварительная табулатура</strong>
    <p role="status">{ready?'Запись готова к прослушиванию':error?'Не удалось проверить состояние записи':state==='ready'?'Обновите данные проекта перед прослушиванием':active?'Подготовка сохранённой записи…':state==='not_prepared'?'Запись сохранена, воспроизведение ещё не подготовлено':state==='unavailable'?'Подготовка записи недоступна. Табулатуру можно редактировать.':'Проверка исходной записи…'}</p>
    {error&&<small role="alert">{error}</small>}
    {(state==='not_prepared'||state==='unavailable')&&!active&&<button className="secondary" disabled={busy} onClick={onPrepare}>Подготовить сохранённую запись</button>}
    {!ready&&(!!error||state==='ready'||active)&&<button className="secondary" disabled={busy} onClick={onRefresh}>Проверить состояние записи</button>}
  </section>;
}
