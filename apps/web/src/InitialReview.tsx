import {useEffect,useRef,useState} from 'react';
import {api,pitch,seconds,type Asset,type OriginalMediaStatus,type Project} from './types';

type Observation={
  source_id:string;onset_us:number;offset_us:number;measured_midi:number;
  measured_alternatives:number[];disposition:'excluded'|'retained';
  reasons:string[];retained_source_id:string|null;
};
type ReviewPage={
  status:'available';scope:'initial_draft';provisional:true;write_authority:false;
  observations:number;retained:number;excluded:number;review_items:number;
  offset:number;next_offset:number|null;items:Observation[];
};
type Result={key:string;page:ReviewPage|null;media:OriginalMediaStatus|null;error:string};
const reasons:Record<string,string>={
  attack_collision:'Конфликт атак',
  unplayable_pitch:'Высота вне диапазона инструмента',
  outside_grid:'Наблюдение вне ритмической сетки',
  uncertain_observation:'Неопределённое наблюдение',
  duration_shortened:'Сокращённая длительность',
};

// The original WAV and prepared audio use the same source timeline.
export function reviewTarget(asset:Asset|undefined,onset:number):number|null{
  if(!asset||asset.draft_original_recording!==true||asset.status!=='ready'||!asset.has_audio||
    asset.audio_start_us!==0||!Number.isFinite(asset.offset_us)||!Number.isFinite(asset.scale)||
    asset.scale<=0||!Number.isFinite(asset.duration_us)||!Number.isSafeInteger(onset)||
    onset<0||onset>=asset.duration_us)return null;
  const target=(asset.offset_us+asset.scale*onset)/1e6;
  return Number.isFinite(target)&&target>=0?target:null;
}

export function InitialReview({project,sound,busy,revisionPending,soundMode,onSeek}:{project:Project;sound:Asset|undefined;busy:boolean;revisionPending:boolean;soundMode:string;onSeek:(onset:number,assetId:string,signal:AbortSignal)=>Promise<void>}){
  const gesture=useRef<AbortController|null>(null);
  const [seeking,setSeeking]=useState(false),[seekError,setSeekError]=useState('');
  const [expanded,setExpanded]=useState(false);
  const [offset,setOffset]=useState(0),[generation,setGeneration]=useState(0);
  const [result,setResult]=useState<Result|null>(null);
  const key=project.id+':'+project.revision+':'+offset+':'+generation;
  const current=expanded&&result?.key===key?result:null;
  const page=current?.page;
  const item=page?.items[0];
  useEffect(()=>{
    if(!expanded)return;
    const controller=new AbortController();
    let disposed=false;
    Promise.all([
      api<ReviewPage|{status:'unavailable'|'not_applicable'}>('/projects/'+project.id+'/research/initial-review?offset='+offset+'&limit=1',{signal:controller.signal}),
      api<OriginalMediaStatus>('/projects/'+project.id+'/research/original-media',{signal:controller.signal}).catch(()=>null),
    ]).then(([value,media])=>{
        if(disposed)return;
        if(value.status!=='available'||value.scope!=='initial_draft'||value.provisional!==true||value.write_authority!==false||value.offset!==offset){
          setResult({key,page:null,media:null,error:'Музыкальные свидетельства недоступны'});
          return;
        }
        setResult({key,page:value,media,error:''});
      })
      .catch(()=>{
        if(!disposed)setResult({key,page:null,media:null,error:'Музыкальные свидетельства недоступны. Повторите проверку.'});
      });
    return()=>{disposed=true;controller.abort();};
  },[expanded,project.id,offset,key]);
  useEffect(()=>{
    setSeekError('');
    return()=>{gesture.current?.abort();gesture.current=null;};
  },[key,expanded]);
  const refresh=()=>{setOffset(0);setGeneration(n=>n+1);};
  const toggle=()=>{if(!expanded)refresh();setExpanded(!expanded);};
  const media=current?.media;
  const hasOriginal=media?.status==='ready'&&project.assets.some(a=>a.id===media.asset_id&&a.draft_original_recording===true&&a.status==='ready'&&a.has_audio);
  const target=item&&sound&&media?.asset_id===sound.id&&hasOriginal?reviewTarget(sound,item.onset_us):null;
  const canSeek=target!==null&&!busy&&!revisionPending&&!seeking&&soundMode!=='tab';
  const jump=async()=>{
    if(!item||!sound||!canSeek||gesture.current)return;
    const controller=new AbortController();gesture.current=controller;setSeeking(true);setSeekError('');
    try{await onSeek(item.onset_us,sound.id,controller.signal);}
    catch(e){if(!controller.signal.aborted)setSeekError((e as Error).message);}
    finally{if(gesture.current===controller)gesture.current=null;setSeeking(false);}
  };
  return <div className="initialReview">
    <button type="button" className="secondary" aria-expanded={expanded} disabled={seeking} onClick={toggle}>Наблюдения исходного черновика</button>
    {expanded&&<section className="initialReviewBody" aria-label="Проверка исходного черновика">
      <p>Исторические наблюдения. Не связано с текущей нотой.</p>
      <button type="button" className="secondary" disabled={seeking} onClick={refresh}>Обновить наблюдения</button>
      {!current?<p role="status">Проверка музыкальных свидетельств…</p>:current.error?<p role="alert">{current.error}</p>:page&&<>
        <p role="status">Наблюдений: {page.observations} · В черновике: {page.retained} · Исключено: {page.excluded} · К проверке: {page.review_items}</p>
        <small>Отсутствие замечаний не подтверждает точность табулатуры.</small>
        {item?<div className="initialReviewItem">
          <p role="status">Наблюдение {page.offset+1} из {page.review_items}</p>
          <strong>{pitch(Math.round(item.measured_midi))} · {item.disposition==='excluded'?'Исключено из черновика':'Сохранено в черновике'}</strong>
          <p>Исходное время: {seconds(item.onset_us)}–{seconds(item.offset_us)} с</p>
          <p>{item.reasons.map(reason=>reasons[reason]||'Неизвестная причина').join(' · ')}</p>
          {item.measured_alternatives.length>0&&<small>Возможные альтернативы: {item.measured_alternatives.map(pitch).join(', ')}</small>}
          <button type="button" className="primary" disabled={!canSeek} onClick={()=>void jump()}>Перейти к наблюдению</button>
          {seeking&&<small role="status">Проверка исходной записи…</small>}
          {seekError&&<small role="alert">{seekError}</small>}
          {!hasOriginal?<small>Подготовьте исходную запись. Если она уже готова, обновите наблюдения.</small>:media?.asset_id!==sound?.id||soundMode==='tab'?<small>Выберите исходную аудиодорожку и звучание оригинала.</small>:revisionPending||busy?<small>Дождитесь обновления проекта.</small>:target===null?<small>Не удалось подтвердить временную привязку наблюдения.</small>:<small>Переход к записи не изменяет ноты и не запускает воспроизведение.</small>}
        </div>:<p>Нет наблюдений в этой очереди.</p>}
        <div className="initialReviewNav">
          <button type="button" className="secondary" disabled={seeking||page.offset===0} onClick={()=>setOffset(Math.max(0,page.offset-1))}>Предыдущее наблюдение</button>
          <button type="button" className="secondary" disabled={seeking||page.next_offset===null} onClick={()=>{if(page.next_offset!==null)setOffset(page.next_offset);}}>Следующее наблюдение</button>
        </div>
      </>}
    </section>}
  </div>;
}
