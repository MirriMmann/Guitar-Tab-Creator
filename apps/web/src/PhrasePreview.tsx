import {useEffect,useRef,useState} from 'react';
import {Score,type TabApi} from './Score';
import {api,seconds,timeBeat,type Project} from './types';

export type PhrasePreviewData={
  score_json:string;gp_base64:string;note_count:number;excluded_count:number;bar_count:number;
  subdivision:number;bpm:number;tempo_source:'estimated'|'manual'|'fallback';
  anchors:Project['anchors'];addresses:Record<string,number>;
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
  useEffect(()=>{
    if(!file)return;
    const source=URL.createObjectURL(file);
    setUrl(source);
    return()=>URL.revokeObjectURL(source);
  },[file]);
  const reset=()=>{setPreview(null);setError('');setTime(0);};
  const locked=disabled||pending;
  const prepare=async()=>{
    if(!file||locked)return;
    reset();setPending(true);
    try{
      if(file.size>128*1024*1024)throw Error('MP4 больше 128 МиБ');
      const query=new URLSearchParams({tuning});
      if(bpm)query.set('bpm',bpm);
      setPreview(await api<PhrasePreviewData>(`/recording-preview?${query}`,
        {method:'POST',headers:{'Content-Type':'video/mp4'},body:file}));
    }catch(e){setError((e as Error).message);}
    finally{setPending(false);}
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
        <video className="phraseVideo" aria-label="Видео для сверки партии" ref={player} controls src={url} onTimeUpdate={e=>setTime(e.currentTarget.currentTime)}/>
        <PhraseScore preview={preview} time={time} onSeek={t=>{if(player.current){player.current.currentTime=t;setTime(t);}}}/>
        <button className="primary" disabled={locked} onClick={()=>void open()}>Открыть партию в проекте</button>
      </>}
    </div>}
  </section>;
}
