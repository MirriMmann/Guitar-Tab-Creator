import {useState} from 'react';
import {pitch,seconds} from './types';
import type {PhrasePreviewData} from './PhrasePreview';

type Position={midi:number;string:number;fret:number};
export type Fragment={
  observation_id:string;onset_us:number;offset_us:number;
  original:(Position&{observation_id:string;onset_us:number})[];
  routes:{unstable:boolean;positions:Position[]}[];
};

function label(p:Position){
  return `${p.string} стр. · ${p.fret===0?'откр.':p.fret+' лад'}`;
}

type Props={
  preview:PhrasePreviewData;locked:boolean;
  listen:(f:Fragment)=>void;
  save:(id:string,action:number,indices?:number[])=>void;
};

export function FragmentReview({preview,locked,listen,save}:Props){
  const groups=preview.fragments??[];
  const [index,setIndex]=useState(0);
  const [option,setOption]=useState(0);
  const [excluded,setExcluded]=useState<number[]>([]);
  if(!groups.length)return null;
  const active=Math.min(index,groups.length-1);
  const group=groups[active];
  const id=group.observation_id;
  const decisions=preview.fragment_decisions??{};
  const decision=decisions[id];
  const done=decision!==undefined;
  const routeIndex=done?Math.max(0,decision-1):Math.min(option,group.routes.length-1);
  const route=group.routes[routeIndex];
  const include=(i:number)=>done?preview.choices.some(c=>c.observation_id===group.original[i].observation_id):!excluded.includes(i);
  const indices=group.original.map((_,i)=>i).filter(include);
  const move=(next:number)=>{setIndex(next);setOption(0);setExcluded([]);};
  return <details className="fragmentReview">
    <summary>Варианты аппликатуры · {groups.length}</summary>
    <div className="phraseReviewActions">
      {groups.length>1&&<><button type="button" disabled={locked||active===0} onClick={()=>move(active-1)}>Назад</button>
      <strong>{active+1} из {groups.length}</strong>
      <button type="button" disabled={locked||active+1===groups.length} onClick={()=>move(active+1)}>Далее</button></>}
      <button type="button" disabled={locked} onClick={()=>listen(group)}>Прослушать фрагмент</button>
    </div>
    {!done&&<small>Высота и ритм сохранятся. Сними отметки с нот, которые хочешь оставить.</small>}
    {!done&&group.routes.length>1&&<label>Вариант фрагмента
      <select disabled={locked} value={routeIndex} onChange={e=>{setOption(Number(e.target.value));setExcluded([]);}}>
        {group.routes.map((r,i)=><option key={i} value={i}>{r.positions[0].string>group.original[0].string?'На более толстые струны':'На более тонкие струны'}</option>)}
      </select>
    </label>}
    {!done&&route.unstable&&<small>Выбор струны зависит от точности распознавания руки.</small>}
    <table>
      <thead><tr><th>Нота</th><th>Было</th><th>{done?'Сейчас':'Будет'}</th></tr></thead>
      <tbody>{group.original.map((n,i)=><tr key={n.observation_id}>
        <td><label>{!done&&<input type="checkbox" aria-label={`Изменить ноту ${i+1}`} disabled={locked} checked={include(i)}
          onChange={e=>setExcluded(e.target.checked?excluded.filter(k=>k!==i):[...excluded,i])}/>}
          <span>{pitch(n.midi)} <small>{seconds(n.onset_us)} с</small></span></label></td>
        <td>{label(n)}</td><td>{include(i)?label(route.positions[i]):'Без изменений'}</td>
      </tr>)}</tbody>
    </table>
    <div className="phraseReviewActions">
      {done?<><strong role="status">{decision?'Изменено нот — '+indices.length:'Оставлен исходный вариант'}</strong>
        <button type="button" disabled={locked} onClick={()=>save(id,-1)}>Отменить решение по фрагменту</button></>:<>
        <button type="button" className="primary" disabled={locked||!indices.length} onClick={()=>save(id,routeIndex+1,indices)}>Заменить в предпросмотре ({indices.length})</button>
        <button type="button" disabled={locked} onClick={()=>save(id,0)}>Оставить фрагмент</button></>}
    </div>
  </details>;
}
