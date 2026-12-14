import {useEffect,useRef,useState} from 'react';
import {Score,type TabApi} from './Score';
import {api,jsonPost,pitch,seconds,timeBeat,type Project} from './types';

type Position={midi:number;string:number;fret:number};
export type PhraseChoice=Position&{observation_id:string};
export type PhrasePoint={
  observation_id:string; onset_us:number; offset_us:number; selected:Position|null;
  reasons:('pitch'|'hand_position'|'missing')[]; alternatives:Position[];
};
export type PhrasePreviewData={
  score_json:string;gp_base64:string;preview_id?:string;note_count:number;excluded_count:number;bar_count:number;
  subdivision:number;bpm:number;tempo_source:'estimated'|'manual'|'fallback';
  anchors:Project['anchors'];addresses:Record<string,number>;review_points:PhrasePoint[];
};

export function PhraseScore({preview,time,onSeek}:{preview:PhrasePreviewData;time:number;onSeek:(time:number)=>void}){
  const [score,setScore]=useState<TabApi|null>(null);
  const [error,setError]=useState('');
  useEffect(()=>{
    if(!score)return;
    const update=()=>{
      const clock={anchors:preview.anchors,score:{tempo:[{beat:0,bpm:preview.bpm}]}};
      const end=preview.anchors.at(-1)!.time_us/1e6;
      score.tickPosition=Math.max(0,Math.round(timeBeat(Math.min(time,end),clock)*960));
    };
    update();
    score.playerReady.on(update);
    return()=>score.playerReady.off(update);
  },[score,preview,time]);
  const origin=preview.anchors[0].time_us;
  const tempo=preview.tempo_source==='estimated'?'оценка по записи':preview.tempo_source==='manual'?'задано вручную':'временный темп';
  return <>
    <div className="phraseSummary" role="status">
      <span>{preview.note_count} нот · {preview.bar_count} такт(а) · 4/4 · {preview.bpm} BPM ({tempo})</span>
      <span>Начало в записи {seconds(origin)} с{preview.excluded_count>0&&` · пропущено наблюдений: ${preview.excluded_count}`}</span>
    </div>
    {error&&<p role="alert">{error}</p>}
    <div className="scoreScroll">
      <Score scoreJson={preview.score_json} track={0} showRhythm onApi={setScore} onError={setError}
        onNote={address=>{const onset=preview.addresses[address];if(onset!==undefined)onSeek(onset/1e6);}}/>
    </div>
  </>;
}

function positionLabel(position:Position){
  return `${pitch(position.midi)} · ${position.string} струна · ${position.fret===0?'открытая':`${position.fret} лад`}`;
}

const reasonLabels={pitch:'Высота неоднозначна',hand_position:'Положение руки расходится с выбранным ладом',
  missing:'Слышна атака, для неё не выбрана нота'};

export function PhraseReview({preview,onSeek,onListen,onChange,disabled=false}:{
  preview:PhrasePreviewData;onSeek:(time:number)=>void;
  onListen:(point:PhrasePoint)=>void;onChange:(choices:PhraseChoice[])=>Promise<void>;disabled?:boolean;
}){
  const [reviewed,setReviewed]=useState<string[]>([]);
  const [choices,setChoices]=useState<PhraseChoice[]>([]);
  const [current,setCurrent]=useState('');
  const [showReviewed,setShowReviewed]=useState(false);
  const [selected,setSelected]=useState('');
  const [saving,setSaving]=useState(false);
  const [error,setError]=useState('');
  const points=preview.review_points||[];
  const pending=points.filter(p=>!reviewed.includes(p.observation_id));
  const queue=showReviewed?points:pending;
  const index=Math.max(0,queue.findIndex(p=>p.observation_id===current));
  const point=queue[index];
  const locked=disabled||saving;
  const adjustment=choices.find(c=>c.observation_id===point?.observation_id);
  const choose=(next:PhrasePoint)=>{
    setCurrent(next.observation_id);setSelected('');setError('');onSeek(next.onset_us/1e6);
  };
  const decide=async(alternative?:Position)=>{
    if(!point||locked)return;
    const key=point.observation_id;
    const next=choices.filter(choice=>choice.observation_id!==key);
    if(alternative)next.push({...alternative,observation_id:key});
    setError('');
    if(alternative||adjustment){
      setSaving(true);
      try{await onChange(next);}
      catch(e){setError((e as Error).message);return;}
      finally{setSaving(false);}
      setChoices(next);
    }
    if(!reviewed.includes(key))setReviewed([...reviewed,key]);
    setSelected('');
  };
  return <section className="phraseReview" aria-label="Спорные места партии">
    <div className="phraseReviewHeading">
      <strong>Спорные места</strong>
      <span role="status">Проверить {pending.length} из {points.length}</span>
      {!!reviewed.length&&<button type="button" className="secondary" disabled={locked} aria-pressed={showReviewed}
        onClick={()=>{setShowReviewed(!showReviewed);setSelected('');setError('');}}>{showReviewed?'Только оставшиеся':'Показать проверенные'}</button>}
    </div>
    {!point?<small>{points.length?'Все выделенные места просмотрены.':'Анализ не выделил спорных мест.'}</small>:<>
      <div className="phraseReviewActions">
        <button type="button" disabled={locked||index===0} onClick={()=>choose(queue[index-1])}>Предыдущее место</button>
        <button type="button" disabled={locked} onClick={()=>onSeek(point.onset_us/1e6)}>К атаке {seconds(point.onset_us)} с</button>
        <button type="button" disabled={locked||index+1>=queue.length} onClick={()=>choose(queue[index+1])}>Следующее место</button>
        <button type="button" className="secondary" disabled={locked} onClick={()=>onListen(point)}>Прослушать место</button>
      </div>
      <small>{point.reasons.map(reason=>reasonLabels[reason]).join(' · ')}</small>
      {(adjustment||point.selected)&&<strong>{positionLabel((adjustment||point.selected)!)}</strong>}
      <div className="phraseReviewActions">
        {!!point.alternatives.length&&<>
          <label>Вариант<select aria-label="Вариант в предпросмотре" value={selected} disabled={locked} onChange={e=>setSelected(e.target.value)}>
            <option value="">Выбрать высоту и аппликатуру</option>
            {point.alternatives.map((option,i)=><option key={i} value={i}>{positionLabel(option)}</option>)}
          </select></label>
          <button type="button" className="primary" disabled={locked||selected===''}
            onClick={()=>void decide(point.alternatives[Number(selected)])}>Заменить в предпросмотре</button>
        </>}
        <button type="button" className="secondary" disabled={locked}
          onClick={()=>void decide()}>{adjustment?'Вернуть исходный вариант':point.selected?'Оставить вариант':'Отметить просмотренным'}</button>
      </div>
    </>}
    {!!preview.excluded_count&&<small>Вне табулатуры осталось наблюдений: {preview.excluded_count}. Их можно сверить по исходной записи.</small>}
    {saving&&<small role="status">Обновляем табулатуру…</small>}
    {error&&<p role="alert">{error}</p>}
  </section>;
}

export function VideoPhrasePreview({disabled,onOpen}:{disabled:boolean;onOpen:(gp:File,video:File,origin:number,anchors:Project['anchors'])=>Promise<void>}){
  const [expanded,setExpanded]=useState(false);
  const [file,setFile]=useState<File|null>(null);
  const [tuning,setTuning]=useState('standard');
  const [bpm,setBpm]=useState('');
  const [preview,setPreview]=useState<PhrasePreviewData|null>(null);
  const [url,setUrl]=useState('');
  const [time,setTime]=useState(0);
  const [pending,setPending]=useState(false);
  const [error,setError]=useState('');
  const player=useRef<HTMLVideoElement>(null);
  const excerptEnd=useRef<number|null>(null);
  useEffect(()=>{
    if(!file)return;
    const source=URL.createObjectURL(file);
    setUrl(source);
    return()=>URL.revokeObjectURL(source);
  },[file]);
  const reset=()=>{setPreview(null);setError('');setTime(0);};
  const locked=disabled||pending;
  const loadPreview=async(choices:PhraseChoice[]=[],reuse=true)=>{
    if(!file)throw Error('Выберите MP4');
    if(file.size>128*1024*1024)throw Error('MP4 больше 128 МиБ');
    const query=new URLSearchParams({tuning});
    if(bpm)query.set('bpm',bpm);
    setPending(true);
    try{
      if(reuse&&preview?.preview_id){
        try{
          setPreview(await api<PhrasePreviewData>(`/recording-preview/${preview.preview_id}`,jsonPost(choices)));
          return;
        }catch(e){if((e as {status?:number}).status!==410)throw e;}
      }
      const uploaded=await api<PhrasePreviewData>(`/recording-preview?${query}`,{
        method:'POST',headers:{'Content-Type':'video/mp4'},body:file,
      });
      const rendered=choices.length&&uploaded.preview_id
        ?await api<PhrasePreviewData>(`/recording-preview/${uploaded.preview_id}`,jsonPost(choices)):uploaded;
      setPreview(rendered);
    }finally{setPending(false);}
  };
  const prepare=async()=>{
    if(!file||locked)return;
    reset();
    try{await loadPreview([],false);}
    catch(e){setError((e as Error).message);}
  };
  const seek=(t:number)=>{
    excerptEnd.current=null;
    if(player.current){player.current.currentTime=t;setTime(t);}
  };
  const listen=(point:PhrasePoint)=>{
    if(!player.current)return;
    seek(Math.max(0,point.onset_us/1e6-.18));
    excerptEnd.current=point.offset_us/1e6+.12;
    void player.current.play().catch(e=>setError((e as Error).message));
  };
  const open=async()=>{
    if(!preview||!file||locked)return;
    setPending(true);setError('');
    try{
      const data=Uint8Array.from(atob(preview.gp_base64),c=>c.charCodeAt(0));
      await onOpen(new File([data],file.name.replace(/\.mp4$/i,'')+'.gp'),file,preview.anchors[0].time_us,preview.anchors);
    }catch(e){setError((e as Error).message);}
    finally{setPending(false);}
  };
  return <section className="audioDraft" aria-label="Табулатура из видео">
    <button className="primary large full" aria-expanded={expanded} disabled={locked} onClick={()=>setExpanded(!expanded)}>Создать из видео</button>
    {expanded&&<div className="audioDraftBody">
      <label>Запись MP4<input type="file" accept=".mp4,video/mp4" disabled={locked} onChange={e=>{setFile(e.target.files?.[0]||null);reset();}}/></label>
      <small>До 120 секунд и 128 МиБ. Одиночные ноты распознаются по звуку видео. Кадры можно использовать после калибровки грифа в проекте.</small>
      <div className="audioDraftFields">
        <label>Строй<select value={tuning} disabled={locked} onChange={e=>{setTuning(e.target.value);reset();}}>
          <option value="standard">Стандартный E</option><option value="half-step">На полтона ниже</option><option value="drop-d">Drop D</option>
        </select></label>
        <label>Темп (BPM)<input type="number" min={40} max={240} step={1} value={bpm} placeholder="Автооценка" disabled={locked} onChange={e=>{setBpm(e.target.value);reset();}}/></label>
      </div>
      <button disabled={locked||!file||!!bpm&&(!Number.isInteger(Number(bpm))||Number(bpm)<40||Number(bpm)>240)} onClick={()=>void prepare()}>Собрать табулатуру</button>
      {pending&&<small role="status">{preview?'Создаём проект…':'Анализируем запись…'}</small>}
      {error&&<p role="alert">{error}</p>}
      {preview&&<>
        <video className="phraseVideo" aria-label="Видео для сверки партии" ref={player} controls src={url}
          onTimeUpdate={e=>{
            const element=e.currentTarget;
            if(excerptEnd.current!==null&&element.currentTime>=excerptEnd.current){element.pause();excerptEnd.current=null;}
            setTime(element.currentTime);
          }}/>
        <PhraseScore preview={preview} time={time} onSeek={seek}/>
        <PhraseReview preview={preview} onSeek={seek} onListen={listen} onChange={loadPreview} disabled={locked}/>
        <button className="primary" disabled={locked} onClick={()=>void open()}>Открыть партию в проекте</button>
      </>}
    </div>}
  </section>;
}
