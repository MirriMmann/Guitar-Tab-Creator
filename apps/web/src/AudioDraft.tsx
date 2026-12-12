import {useRef,useState} from 'react';
import {api} from './types';

type Preview={provisional:boolean;recognizer:string;gp_roundtrip_verified:boolean;gp_base64:string;note_count:number;duration_shortened_count:number};

export function AudioDraft({disabled,onOpen}:{disabled:boolean;onOpen:(gp:File,recording:File)=>Promise<void>}){
  const [expanded,setExpanded]=useState(false),[file,setFile]=useState<File|null>(null);
  const [bpm,setBpm]=useState(''),[tuning,setTuning]=useState('standard');
  const [pending,setPending]=useState(false),[preview,setPreview]=useState<Preview|null>(null),[error,setError]=useState('');
  const active=useRef(false);
  const reset=()=>{setPreview(null);setError('');};
  const locked=disabled||pending;
  const prepare=async()=>{
    if(active.current||!file||locked)return;
    active.current=true;setPending(true);reset();
    try{
      if(file.size>11*1024*1024)throw Error('WAV больше 11 МиБ');
      const result=await api<Preview>(`/audio-draft?bpm=${encodeURIComponent(bpm)}&tuning=${encodeURIComponent(tuning)}`,
        {method:'POST',headers:{'Content-Type':'audio/wav'},body:file});
      if(!result.provisional||!result.gp_roundtrip_verified||!result.gp_base64)throw Error('Не удалось проверить черновик');
      setPreview(result);
    }catch(e){setError((e as Error).message);}
    finally{active.current=false;setPending(false);}
  };
  const open=async()=>{
    if(!preview||!file||active.current||locked)return;
    active.current=true;setPending(true);
    try{
      const bytes=Uint8Array.from(atob(preview.gp_base64),c=>c.charCodeAt(0));
      await onOpen(new File([bytes],'audio-draft.gp',{type:'application/octet-stream'}),file);
    }catch(e){setError((e as Error).message);}
    finally{active.current=false;setPending(false);}
  };
  return <section className="audioDraft" aria-label="Создание табулатуры из записи">
    <button type="button" className="primary large full" aria-expanded={expanded} disabled={locked} onClick={()=>setExpanded(x=>!x)}>Создать из записи</button>
    {expanded&&<div className="audioDraftBody">
      <p>Экспериментальный режим для одиночных нот. Аккорды и техники пока не восстанавливаются.</p>
      <label>Запись WAV<input type="file" accept=".wav,audio/wav" disabled={locked} onChange={e=>{setFile(e.target.files?.[0]||null);reset();}}/></label>
      <small>Mono PCM16 · 44,1 кГц · до 120 секунд</small>
      <div className="audioDraftFields">
        <label>Темп (BPM)<input type="number" min={40} max={240} step={1} value={bpm} placeholder="120" disabled={locked} onChange={e=>{setBpm(e.target.value);reset();}}/></label>
        <label>Строй<select value={tuning} disabled={locked} onChange={e=>{setTuning(e.target.value);reset();}}><option value="standard">Стандартный E</option><option value="half-step">На полтона ниже</option><option value="drop-d">Drop D</option></select></label>
      </div>
      <small>Размер 4/4, сетка 1/16. Аппликатура предварительная.</small>
      <button type="button" disabled={locked||!file||!Number.isInteger(Number(bpm))||Number(bpm)<40||Number(bpm)>240} onClick={()=>void prepare()}>Подготовить черновик</button>
      {pending&&<p role="status">{preview?'Создание проекта и прикрепление записи…':'Обработка записи…'}</p>}
      {error&&<p role="alert">{error}</p>}
      {preview&&<div className="audioDraftResult"><p role="status">Черновик готов · {preview.note_count} нот</p>
        <small>Проверьте высоты и аппликатуру. {preview.duration_shortened_count>0?`Укорочены длительности: ${preview.duration_shortened_count}. `:''}Открытие создаст новый проект и прикрепит эту запись для сверки.</small>
        <button type="button" className="primary" disabled={locked} onClick={()=>void open()}>Открыть черновик</button></div>}
    </div>}
  </section>;
}
