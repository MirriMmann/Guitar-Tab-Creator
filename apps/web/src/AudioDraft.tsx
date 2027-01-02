import { Icon } from './Brand';
import { SourceArt } from './Studio';
import {useRef,useState} from 'react';
import {api,type ResearchPreview} from './types';

type Preview={bpm?:number;origin_us?:number;meter?:string;pickup_eighths?:number;subdivision?:number;provisional:boolean;recognizer:string;gp_roundtrip_verified:boolean;gp_base64:string;note_count:number;duration_shortened_count:number};
const recoveryKey='researchDraftPending';
const audioRecoveryKey='audioRecordingPending';

export function AudioDraft({disabled,onOpen,onResearchOpen,onResumeLegacy}:{disabled:boolean;onOpen:(gp:File,recording:File,originUs:number,operationId:string)=>Promise<void>;onResearchOpen:(id:string,checkFirst:boolean)=>Promise<void>;onResumeLegacy:(id:string)=>Promise<void>}){
  const [recoveryId,setRecoveryId]=useState(()=>sessionStorage.getItem(recoveryKey)||'');
  const [legacyId,setLegacyId]=useState(()=>localStorage.getItem(audioRecoveryKey)||'');
  const [expanded,setExpanded]=useState(!!recoveryId||!!legacyId),[file,setFile]=useState<File|null>(null);
  const [research,setResearch]=useState(!!recoveryId);
  const [bpm,setBpm]=useState(''),[tuning,setTuning]=useState('standard');
  const [pending,setPending]=useState(false),[preview,setPreview]=useState<Preview|null>(null),[error,setError]=useState('');
  const [researchPreview,setResearchPreview]=useState<ResearchPreview|null>(null);
  const active=useRef(false);
  const reset=()=>{setPreview(null);setResearchPreview(null);setError('');};
  const locked=disabled||pending,inputsLocked=locked||!!recoveryId||!!legacyId;
  const prepare=async()=>{
    if(active.current||!file||inputsLocked)return;
    active.current=true;setPending(true);reset();
    try{
      if(file.size>11*1024*1024)throw Error('WAV больше 11 МиБ');
      const query='?tuning='+encodeURIComponent(tuning)+(bpm.trim()?'&bpm='+encodeURIComponent(bpm):'');
      const options={method:'POST',headers:{'Content-Type':'audio/wav'},body:file};
      if(research){
        const result=await api<ResearchPreview>('/research/audio-draft/preview'+query,options);
        if(result.status!=='prepared'||result.provisional!==true||result.write_authority!==false||!result.preview_id)throw Error('Не удалось проверить черновик');
        setResearchPreview(result);
      }else{
        const result=await api<Preview>('/audio-draft'+query,options);
        if(!result.provisional||!result.gp_roundtrip_verified||!result.gp_base64)throw Error('Не удалось проверить черновик');
        setPreview(result);
      }
    }catch(e){setError((e as Error).message);}
    finally{active.current=false;setPending(false);}
  };
  const open=async()=>{
    if(active.current||locked)return;
    const id=recoveryId||researchPreview?.preview_id;
    if(!id&&!legacyId&&(!preview||!file))return;
    active.current=true;setPending(true);setError('');
    try{
      if(id){
        sessionStorage.setItem(recoveryKey,id);
        setRecoveryId(id);
        await onResearchOpen(id,!!recoveryId);
        sessionStorage.removeItem(recoveryKey);setRecoveryId('');
      }else if(preview&&file){
        const operationId=legacyId||crypto.randomUUID();
        localStorage.setItem(audioRecoveryKey,operationId);setLegacyId(operationId);
        const bytes=Uint8Array.from(atob(preview.gp_base64),c=>c.charCodeAt(0));
        await onOpen(new File([bytes],'audio-draft.gp',{type:'application/octet-stream'}),file,preview.origin_us||0,operationId);
        localStorage.removeItem(audioRecoveryKey);setLegacyId('');
      }else if(legacyId){
        await onResumeLegacy(legacyId);
        localStorage.removeItem(audioRecoveryKey);setLegacyId('');
      }
    }catch(e){setError((e as Error).message);}
    finally{active.current=false;setPending(false);}
  };
  const abandon=()=>{
    if(locked||active.current)return;
    if(!window.confirm('Проект мог уже сохраниться. Сначала проверьте список проектов. Прекратить проверку этой операции?'))return;
    sessionStorage.removeItem(recoveryKey);setRecoveryId('');reset();
  };
  return <section className="audioDraft audioSource" aria-label="Создание табулатуры из записи">
    <button type="button" className="sourceTile" aria-label="Создать из записи" aria-expanded={expanded} disabled={locked} onClick={()=>setExpanded(x=>!x)}><SourceArt kind="audio"/><span><strong>Создать из записи</strong><small>WAV · распознавание по звуку</small></span><Icon name="arrow"/></button>
    {expanded&&<div className="audioDraftBody"><h2>Создать из записи</h2>
      <p>Экспериментальный режим для одиночных нот. Аккорды и техники пока не восстанавливаются.</p>
      <label className="researchDraftToggle"><input type="checkbox" checked={research} disabled={inputsLocked} onChange={e=>{setResearch(e.target.checked);reset();}}/>Сохранять музыкальные свидетельства (эксперимент)</label>
      <label>Запись WAV<input type="file" accept=".wav,audio/wav" disabled={inputsLocked} onChange={e=>{setFile(e.target.files?.[0]||null);reset();}}/></label>
      <small>Mono PCM16 · 44,1 кГц · до 120 секунд</small>
      <div className="audioDraftFields">
        <label>Темп (BPM)<input type="number" min={40} max={240} step={1} value={bpm} placeholder="Автооценка" disabled={inputsLocked} onChange={e=>{setBpm(e.target.value);reset();}}/></label>
        <label>Строй<select value={tuning} disabled={inputsLocked} onChange={e=>{setTuning(e.target.value);reset();}}><option value="standard">Стандартный E</option><option value="half-step">На полтона ниже</option><option value="drop-d">Drop D</option><option value="bass-standard">Бас · стандартный EADG</option></select></label>
      </div>
      <small>Начало по первой распознанной ноте. Размер и детализация сетки подбираются по записи. Аппликатура предварительная.</small>
      <button className="primary" type="button" disabled={inputsLocked||!file||!!bpm.trim()&&(!Number.isInteger(Number(bpm))||Number(bpm)<40||Number(bpm)>240)} onClick={()=>void prepare()}>Подготовить черновик</button>
      {pending&&<p role="status">{preview||researchPreview||recoveryId?'Создание проекта и подготовка записи…':'Обработка записи…'}</p>}
      {error&&<p role="alert">{error}</p>}
      {preview&&<div className="audioDraftResult"><p role="status">Черновик готов · {preview.note_count} нот{preview.bpm?` · ${preview.bpm} BPM`:''}{preview.meter&&` · ${preview.meter}`}{!!preview.pickup_eighths&&` · затакт ${preview.pickup_eighths}/8`}{preview.subdivision&&` · 1/${preview.subdivision}`}</p>
        <small>Проверьте высоты и аппликатуру. {preview.duration_shortened_count>0?'Укорочены длительности: '+preview.duration_shortened_count+'. ':''}Открытие создаст новый проект и прикрепит эту запись для сверки.</small>
        <button type="button" className="primary" disabled={locked} onClick={()=>void open()}>Открыть черновик</button></div>}
      {legacyId&&!preview&&<div className="audioDraftResult">
        <p role="status">Сохранение записи требует проверки.</p>
        <button className="primary" disabled={locked} onClick={()=>void open()}>Открыть сохранённый проект</button>
      </div>}
      {legacyId&&<button className="secondary" disabled={locked} onClick={()=>{
        if(window.confirm('Сначала проверьте список проектов. Начать новую операцию сохранения?')){
          localStorage.removeItem(audioRecoveryKey);setLegacyId('');reset();
        }
      }}>Начать новое сохранение</button>}
      {(researchPreview||recoveryId)&&<div className="audioDraftResult">
        {researchPreview&&<><p role="status">Черновик готов</p><p>В черновике: {researchPreview.retained} {researchPreview.retained%100>=11&&researchPreview.retained%100<=14?'нот':researchPreview.retained%10===1?'нота':researchPreview.retained%10>=2&&researchPreview.retained%10<=4?'ноты':'нот'}</p>
          <p>Исключено наблюдений: {researchPreview.excluded}</p><small>Некоторые звуки могли не распознаться.</small>
          <small>Черновик не подтверждён. Открытие сохранит запись, табулатуру и наблюдения.</small></>}
        {recoveryId&&<p role="status">Проверьте результат сохранения перед созданием нового проекта.</p>}
        <button type="button" className="primary" disabled={locked} onClick={()=>void open()}>{recoveryId?'Проверить и открыть черновик':'Открыть черновик'}</button>
        {recoveryId&&<button type="button" className="secondary" disabled={locked} onClick={abandon}>Прекратить проверку</button>}
      </div>}
    </div>}
  </section>;
}
