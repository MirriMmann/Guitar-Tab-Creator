import {useEffect,useState} from 'react';
import {api,pitch,seconds,type Project} from './types';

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
type Result={key:string;page:ReviewPage|null;error:string};
const reasons:Record<string,string>={
  attack_collision:'Конфликт атак',
  unplayable_pitch:'Высота вне диапазона инструмента',
  outside_grid:'Наблюдение вне ритмической сетки',
  uncertain_observation:'Неопределённое наблюдение',
  duration_shortened:'Сокращённая длительность',
};

export function InitialReview({project}:{project:Project}){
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
    api<ReviewPage|{status:'unavailable'|'not_applicable'}>('/projects/'+project.id+'/research/initial-review?offset='+offset+'&limit=1',{signal:controller.signal})
      .then(value=>{
        if(disposed)return;
        if(value.status!=='available'||value.scope!=='initial_draft'||value.provisional!==true||value.write_authority!==false||value.offset!==offset){
          setResult({key,page:null,error:'Музыкальные свидетельства недоступны'});
          return;
        }
        setResult({key,page:value,error:''});
      })
      .catch(()=>{
        if(!disposed)setResult({key,page:null,error:'Музыкальные свидетельства недоступны. Повторите проверку.'});
      });
    return()=>{disposed=true;controller.abort();};
  },[expanded,project.id,offset,key]);
  const refresh=()=>{setOffset(0);setGeneration(n=>n+1);};
  const toggle=()=>{if(!expanded)refresh();setExpanded(!expanded);};
  const hasOriginal=project.assets.some(a=>a.draft_original_recording===true&&a.status==='ready'&&a.has_audio);
  return <div className="initialReview">
    <button type="button" className="secondary" aria-expanded={expanded} onClick={toggle}>Наблюдения исходного черновика</button>
    {expanded&&<section className="initialReviewBody" aria-label="Проверка исходного черновика">
      <p>Исторические наблюдения. Не связано с текущей нотой.</p>
      <button type="button" className="secondary" onClick={refresh}>Обновить наблюдения</button>
      {!current?<p role="status">Проверка музыкальных свидетельств…</p>:current.error?<p role="alert">{current.error}</p>:page&&<>
        <p role="status">Наблюдений: {page.observations} · В черновике: {page.retained} · Исключено: {page.excluded} · К проверке: {page.review_items}</p>
        <small>Отсутствие замечаний не подтверждает точность табулатуры.</small>
        {item?<div className="initialReviewItem">
          <p role="status">Наблюдение {page.offset+1} из {page.review_items}</p>
          <strong>{pitch(Math.round(item.measured_midi))} · {item.disposition==='excluded'?'Исключено из черновика':'Сохранено в черновике'}</strong>
          <p>Исходное время: {seconds(item.onset_us)}–{seconds(item.offset_us)} с</p>
          <p>{item.reasons.map(reason=>reasons[reason]||'Неизвестная причина').join(' · ')}</p>
          {item.measured_alternatives.length>0&&<small>Возможные альтернативы: {item.measured_alternatives.map(pitch).join(', ')}</small>}
          <button type="button" disabled>Перейти к наблюдению</button>
          <small>{hasOriginal?'Переход к записи пока не проверен и отключён.':'Подготовьте исходную запись. Переход пока отключён.'}</small>
        </div>:<p>Нет наблюдений в этой очереди.</p>}
        <div className="initialReviewNav">
          <button type="button" className="secondary" disabled={page.offset===0} onClick={()=>setOffset(Math.max(0,page.offset-1))}>Предыдущее наблюдение</button>
          <button type="button" className="secondary" disabled={page.next_offset===null} onClick={()=>{if(page.next_offset!==null)setOffset(page.next_offset);}}>Следующее наблюдение</button>
        </div>
      </>}
    </section>}
  </div>;
}
