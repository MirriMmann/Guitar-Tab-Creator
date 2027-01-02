import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Score, type TabApi } from './Score';
import {Workspace} from './Workspace';
import { Waveform } from './Waveform';
import { AudioReview } from './AudioReview';
import {reviewExcerpt,type ReviewPlayback} from './ReviewExcerpt';
import {AudioDraft} from './AudioDraft';
import {PhraseReview,PhraseRhythm,PhraseScore,VideoPhrasePreview,phraseClock,phraseStart,phraseEnd,type PhrasePreviewData,type PhraseDecision,type RhythmSelection} from './PhrasePreview';
import {OriginalRecording} from './OriginalRecording';
import {InitialReview,reviewTarget} from './InitialReview';
import {RhythmPanel} from './RhythmPanel';
import {StorageTools} from './StorageTools';
import {GeometryOverlay,NeckPanel,useNeckTracking} from './NeckGeometry';
import { API, api, assetUrl, beatTime, jsonPost, pitch, seconds, timeBeat, value } from './types';
import type { Asset, DraftReceipt, Event as NoteEvent, Job, OriginalMediaStatus, Project, Track } from './types';
import { BrandLogo, Icon, ThemeButton } from './Brand';
import './style.css';
import './ritsu.css';
import {Library, PanelHeading, SourceArt, ToolRail, type ToolPage} from './Studio';
import './studio.css';

type LocalFile={relative_path:string;name:string;bytes:number;type:string};
const supportedGP=/\.(gp|gp3|gp4|gp5|gpx)$/i;
// A completed media job identifies the minimum project snapshot that includes its result.
function completedMediaRevision(id:string,jobs:Job[]):number{
  return jobs.reduce((revision,j)=>j.project_id===id&&(!j.kind||j.kind==='media')&&j.status==='completed'&&typeof j.project_revision==='number'&&Number.isSafeInteger(j.project_revision)?Math.max(revision,j.project_revision):revision,0);
}
function App(){
  const [project,setProject]=useState<Project|null>(null),[projects,setProjects]=useState<{id:string;name:string;revision:number}[]>([]);
  const [catalog,setCatalog]=useState<LocalFile[]>([]),[selected,setSelected]=useState('');
  const [busy,setBusy]=useState(false),[error,setError]=useState(''),[notice,setNotice]=useState('');
  const [originalCheck,setOriginalCheck]=useState(0);
  const researchAction=useRef(false);
  const [mediaRevisions,setMediaRevisions]=useState<Record<string,number>>({});
  const rememberMediaRevision=useCallback((id:string,jobs:Job[])=>{
    const revision=completedMediaRevision(id,jobs);
    setMediaRevisions(previous=>revision>(previous[id]||0)?{...previous,[id]:revision}:previous);
  },[]);
  const [time,setTime]=useState(0),[playing,setPlaying]=useState(false),[speed,setSpeed]=useState(1),[loop,setLoop]=useState(false);
  const [job,setJob]=useState<Job|null>(null),[original,setOriginal]=useState(false),[originalJson,setOriginalJson]=useState('');
  const [audioId,setAudioId]=useState(''),[videoId,setVideoId]=useState(''),[soundMode,setSoundMode]=useState('original');
  const [precise,setPrecise]=useState(false),[zoom,setZoom]=useState(1),[origin,setOrigin]=useState('50% 50%');
  const [inspectorVisible,setInspectorVisible]=useState(true);
  const [layout,setLayout]=useState<'both'|'recording'|'score'>('both');
  const changeLayout=(mode:typeof layout)=>{
    setLayout(mode);
    if(mode!=='both')requestAnimationFrame(()=>document.getElementById(mode)?.focus());
  };
  const chooseTool=(tool:ToolPage)=>{
    setInspectorVisible(true);
    if(tool==='geometry'&&layout==='score')setLayout('both');
    if(tool==='analysis')setGuidedReview(false);
    setPage(tool);
    const inspector=document.getElementById('review-panel');
    if(inspector)inspector.scrollTop=0;
    if(window.innerWidth<=800)requestAnimationFrame(()=>{
      inspector?.focus({preventScroll:true});
      inspector?.scrollIntoView({block:'start'});
    });
  };
  const [tabApi,setTabApi]=useState<TabApi|null>(null),[page,setPage]=useState<'notes'|'analysis'|'geometry'|'sync'|'media'|'rhythm'>('notes');
  const [guidedReview,setGuidedReview]=useState(false);
  const [phraseAnalysis,setPhraseAnalysis]=useState('');
  const [phrase,setPhrase]=useState<{key:string;preview?:PhrasePreviewData;error?:string}|null>(null);
  const [showPhrase,setShowPhrase]=useState(true);
  const phraseProject=project?.id;
  const phraseKey=`${phraseProject||''}/${phraseAnalysis}`;
  const phraseKeyRef=useRef(phraseKey);phraseKeyRef.current=phraseKey;
  useEffect(()=>{
    if(!phraseProject||!phraseAnalysis)return;
    const controller=new AbortController();
    api<PhrasePreviewData>(`/projects/${phraseProject}/analyses/${phraseAnalysis}/phrase-preview`,{signal:controller.signal})
      .then(preview=>{if(!controller.signal.aborted)setPhrase({key:phraseKey,preview});})
      .catch(e=>{if(!controller.signal.aborted)setPhrase({key:phraseKey,error:(e as Error).message});});
    return()=>controller.abort();
  },[phraseProject,phraseAnalysis,phraseKey,project?.revision]);
  useEffect(()=>setShowPhrase(true),[phraseKey]);
  const phraseResult=page==='analysis'&&phraseAnalysis&&phrase?.key===phraseKey&&
    (phrase.preview?.project_revision===undefined||phrase.preview.project_revision===project?.revision)?phrase:null;
  const activePhrase=showPhrase?phraseResult?.preview:undefined;
  const playbackClock=useRef<ReturnType<typeof phraseClock>|Project|null>(project);
  playbackClock.current=activePhrase?phraseClock(activePhrase):project;
  const [reviewPlayback,setReviewPlayback]=useState<ReviewPlayback|null>(null);
  const excerptRef=useRef<ReviewPlayback|null>(null);
  const [rangeStart,setRangeStart]=useState('0'),[rangeEnd,setRangeEnd]=useState('20');
  const [anchorBeat,setAnchorBeat]=useState('0'),[anchorTime,setAnchorTime]=useState('0');
  const [anchorEdit,setAnchorEdit]=useState<{projectId:string;revision:number;index:number}|null>(null);
  const audio=useRef<HTMLAudioElement>(null),video=useRef<HTMLVideoElement>(null),gpInput=useRef<HTMLInputElement>(null),mediaInput=useRef<HTMLInputElement>(null);
  const exportMenu=useRef<HTMLDetailsElement>(null);
  const projectRef=useRef(project),timeRef=useRef(time),playingRef=useRef(playing),apiRef=useRef(tabApi);
  projectRef.current=project;timeRef.current=time;playingRef.current=playing;apiRef.current=tabApi;
  const event=project?.events.find(e=>e.id===selected);
  const track=project?.score.tracks.find(t=>t.index===project.selected_track);
  const ready=project?.assets.filter(a=>a.status==='ready')||[];
  const revisionPending=!!project&&project.revision<Math.max(mediaRevisions[project.id]||0,completedMediaRevision(project.id,job?[job]:[]));
  const sound=ready.find(a=>a.id===audioId&&a.has_audio)||ready.find(a=>a.has_audio);
  const picture=ready.find(a=>a.id===videoId&&a.has_video)||ready.find(a=>a.has_video);
  const reviewContext=useRef({sound,picture,busy,revisionPending,soundMode});
  reviewContext.current={sound,picture,busy,revisionPending,soundMode};
  const [showGrid,setShowGrid]=useState(true);
  const tracking=useNeckTracking(project,picture,job,setError);
  const events=project?.events.filter(e=>e.track===project.selected_track)||[];

  const refresh=useCallback(async(id:string)=>{const p=await api<Project>(`/projects/${id}`);setProject(p);return p;},[]);
  const openProject=async(id:string)=>{try{setPlaying(false);audio.current?.pause();tabApi?.stop();setBusy(true);const p=await refresh(id);setSelected(p.events.find(e=>e.track===p.selected_track)?.id||'');setTime(0);setOriginal(false);localStorage.setItem('lastProject',id);const js=await api<Job[]>(`/projects/${id}/jobs`);rememberMediaRevision(id,js);setJob(js.find(j=>['running','queued'].includes(j.status))||null);const last=js.at(-1);if(last&&['failed','interrupted'].includes(last.status))setError(last.message);}catch(e){setError(String(e));}finally{setBusy(false);}};
  useEffect(()=>{api<typeof projects>('/projects').then(setProjects).catch(e=>setError(e.message));api<LocalFile[]>('/local-tests').then(setCatalog).catch(()=>{});const id=localStorage.getItem('lastProject');if(id)void openProject(id);},[]);
  useEffect(()=>{setOriginalJson('');setOriginal(false);setAudioId('');setVideoId('');setPrecise(false);setAnchorBeat('0');setAnchorTime('0');setAnchorEdit(null);setGuidedReview(false);},[project?.id]);
  useEffect(()=>{setAnchorEdit(null);},[project?.id,project?.revision]);
  useEffect(()=>{if(!project)return;setRangeStart(String(project.range.start_us/1e6));setRangeEnd(String(project.range.end_us/1e6));},[project?.id,project?.range.start_us,project?.range.end_us]);
  useEffect(()=>{if(!project)return;const note=project.events.find(e=>e.track===project.selected_track&&e.id===selected);if(!note)setSelected(project.events.find(e=>e.track===project.selected_track)?.id||'');},[project?.revision]);
  useEffect(()=>{if(!notice)return;const timer=setTimeout(()=>setNotice(''),4500);return()=>clearTimeout(timer);},[notice]);
  useEffect(()=>{if(!tabApi)return;const finished=()=>{setPlaying(false);audio.current?.pause();video.current?.pause();};tabApi.playerFinished.on(finished);return()=>tabApi.playerFinished.off(finished);},[tabApi]);

  const command=async(kind:string,payload:unknown={})=>{
    const p=projectRef.current;if(!p)return;
    setError('');setBusy(true);
    try{const result=await api<Project>(`/projects/${p.id}/commands`,jsonPost({kind,payload,expected_revision:p.revision,idempotency_key:crypto.randomUUID()}));setProject(result);return result;}
    catch(e){setError((e as Error).message);if((e as {status:number}).status===409)await refresh(p.id);}
    finally{setBusy(false);}
  };
  const create=async(file?:File)=>{setBusy(true);setError('');try{let p:Project;if(file){const data=new FormData();data.append('file',file);p=await api<Project>('/projects',{method:'POST',body:data});}else p=await api<Project>('/example',{method:'POST'});setProject(p);setSelected(p.events[0]?.id||'');localStorage.setItem('lastProject',p.id);setTime(0);}catch(e){setError((e as Error).message);}finally{setBusy(false);}};
  const showPublishedRecording=(p:Project)=>{
    audio.current?.pause();video.current?.pause();tabApi?.stop();setPlaying(false);
    setOriginal(false);setProject(p);setSelected(p.events.find(e=>e.track===p.selected_track)?.id||'');
    setJob(null);setTime(0);setLayout('both');setInspectorVisible(true);setPage('notes');setSoundMode('original');localStorage.setItem('lastProject',p.id);
    void api<typeof projects>('/projects').then(setProjects).catch(()=>{});
  };
  const openPublishedRecording=async(id:string)=>{
    setBusy(true);setError('');
    try{
      const p=await api<Project>(`/projects/${id}`);
      if(p.recording_publication?.id!==id)throw Error('Не удалось подтвердить сохранённую партию');
      showPublishedRecording(p);
    }finally{setBusy(false);}
  };
  const openAudioDraft=async(gp:File,recording:File,originUs:number,operationId:string)=>{
    setBusy(true);setError('');
    try{
      const data=new FormData();data.append('gp',gp);data.append('recording',recording);
      let p:Project;
      try{
        p=await api<Project>(`/recording-project?operation_id=${operationId}&origin_us=${originUs}`,{method:'POST',body:data});
      }catch(error){
        try{p=await api<Project>(`/projects/${operationId}`);}
        catch{throw error;}
      }
      if(p.recording_publication?.id!==operationId)throw Error('Сохранение партии не подтверждено');
      showPublishedRecording(p);
    }finally{setBusy(false);}
  };
  // Fetch jobs before the snapshot so a completed media revision cannot be hidden.
  const readResearchProject=async(id:string)=>{
    const js=await api<Job[]>('/projects/'+id+'/jobs');
    rememberMediaRevision(id,js);
    const p=await api<Project>('/projects/'+id);
    const currentJob=js.find(j=>['queued','running'].includes(j.status))||null;
    return {p,currentJob};
  };
  const openResearchDraft=async(id:string,checkFirst:boolean)=>{
    if(researchAction.current)throw Error('Дождитесь завершения сохранения');
    researchAction.current=true;setBusy(true);setError('');
    try{
      const route='/research/audio-draft/'+encodeURIComponent(id);
      let receipt:DraftReceipt|undefined;
      if(checkFirst)receipt=await api<DraftReceipt>(route);
      if(!receipt||receipt.status==='prepared'){
        try{receipt=await api<DraftReceipt>(route+'/commit',{method:'POST'});}
        catch{receipt=await api<DraftReceipt>(route);}
      }
      if(receipt.status!=='committed'||receipt.preview_id!==id||receipt.project_id!==id){
        throw Error(receipt.status==='unavailable'?'Черновик недоступен. Проверьте список проектов перед повторной подготовкой.':'Сохранение не подтверждено. Проверьте эту же операцию повторно.');
      }
      const initial=await api<Project>('/projects/'+id);
      if(initial.id!==id||initial.draft_evidence?.provisional!==true)throw Error('Не удалось проверить сохранённый проект');
      localStorage.setItem('lastProject',id);
      let p=initial,nextJob:Job|null=null,attachmentError='';
      try{await api('/projects/'+id+'/research/original-media',{method:'POST'});}
      catch{attachmentError='Проект сохранён. Подготовка записи не подтверждена; проверьте её состояние.';}
      try{const current=await readResearchProject(id);p=current.p;nextJob=current.currentJob;}
      catch{attachmentError='Проект сохранён. Не удалось обновить состояние записи.';}
      audio.current?.pause();video.current?.pause();tabApi?.stop();setPlaying(false);
      setOriginal(false);setProject(p);setSelected(p.events.find(e=>e.track===p.selected_track)?.id||'');
      setJob(nextJob);setTime(0);setPage('notes');setSoundMode('original');
      if(attachmentError)setError(attachmentError);
    }finally{researchAction.current=false;setBusy(false);}
  };
  const updateOriginalRecording=async(prepare:boolean)=>{
    const id=projectRef.current?.id;
    if(!id||researchAction.current)return;
    researchAction.current=true;setBusy(true);setError('');
    try{
      if(prepare){
        try{await api('/projects/'+id+'/research/original-media',{method:'POST'});}
        catch(e){setError('Проект сохранён. '+(e as Error).message);}
      }
      const {p,currentJob}=await readResearchProject(id);
      if(projectRef.current?.id===id){
        setProject(current=>current?.id===id&&p.revision>=current.revision?p:current);
        setJob(currentJob);
      }
    }catch(e){setError((e as Error).message);}
    finally{researchAction.current=false;setBusy(false);setOriginalCheck(x=>x+1);}
  };
  const restored=(p:Project)=>{audio.current?.pause();video.current?.pause();tabApi?.stop();setProject(p);setSelected(p.events.find(e=>e.track===p.selected_track)?.id||'');setTime(0);setPlaying(false);setOriginal(false);localStorage.setItem('lastProject',p.id);setNotice('Проект восстановлен отдельной копией. История сохранена.');};
  const storageChanged=(deleted:string[])=>{
    if(deleted.includes(localStorage.getItem('lastProject')||''))localStorage.removeItem('lastProject');
    if(projectRef.current&&deleted.includes(projectRef.current.id)){
      audio.current?.pause();video.current?.pause();tabApi?.stop();projectRef.current=null;
      setProject(null);setJob(null);setSelected('');setTime(0);setPlaying(false);setOriginal(false);
      setNotice('Выбранный проект удалён. Остальные проекты сохранены.');
    }
    void api<typeof projects>('/projects').then(setProjects).catch(e=>setError(String(e)));
  };
  const importMedia=async(file?:File,local?:LocalFile)=>{if(!project)return;setError('');setBusy(true);try{let result:Job;if(local)result=await api<Job>(`/projects/${project.id}/media/local`,jsonPost({relative_path:local.relative_path}));else{const data=new FormData();data.append('file',file!);result=await api<Job>(`/projects/${project.id}/media`,{method:'POST',body:data});}setJob(result);await refresh(project.id);}catch(e){setError((e as Error).message);}finally{setBusy(false);}};
  useEffect(()=>{if(!job||!project||!['queued','running'].includes(job.status))return;
    const id=project.id;let disposed=false;
    const stream=new EventSource(`${API}/projects/${id}/jobs/${job.id}/events`);
    stream.onmessage=e=>{
      if(disposed)return;
      const update=JSON.parse(e.data) as Job;rememberMediaRevision(id,[update]);setJob(update);
      if(!['running','queued'].includes(update.status)){
        stream.close();
        void api<Project>(`/projects/${id}`).then(p=>{
          if(disposed||projectRef.current?.id!==id)return;
          setProject(current=>current?.id===id&&p.revision>=current.revision?p:current);
          if(update.status==='completed'){
            if(p.revision<completedMediaRevision(id,[update]))setError('Данные проекта ещё обновляются. Нажмите «Обновить проект» перед анализом.');
            else setNotice(update.kind==='vision'?'Трекинг готов. Проверьте сетку.':update.kind==='analysis'?'Аудиосверка готова. Проверьте предложения.':'Медиа готовы. Выберите ноту и поставьте точки синхронизации.');
          }else setError(update.message);
        }).catch(e=>{if(!disposed&&projectRef.current?.id===id)setError(`Не удалось обновить проект: ${(e as Error).message}. Нажмите «Обновить проект».`);});
      }
    };
    stream.onerror=()=>{stream.close();if(!disposed)setError('Соединение с подготовкой прервано. Откройте проект повторно, чтобы проверить состояние.');};return()=>{disposed=true;stream.close();};
  },[job?.id,project?.id,rememberMediaRevision]);

  const seek=(target:number)=>{
    const p=projectRef.current;if(!p)return;const t=Math.max(0,target);setPrecise(false);setTime(t);timeRef.current=t;
    if(audio.current&&sound){audio.current.currentTime=Math.max(0,(t*1e6-sound.offset_us)/sound.scale/1e6-(sound.audio_start_us||0)/1e6);}
    if(video.current&&picture)video.current.currentTime=Math.max(0,(t*1e6-picture.offset_us)/picture.scale/1e6);
    if(apiRef.current)apiRef.current.tickPosition=Math.max(0,timeBeat(t,playbackClock.current||p)*960);
  };
  const stopPlayback=useCallback(()=>{
    audio.current?.pause();video.current?.pause();apiRef.current?.pause();
    playingRef.current=false;setPlaying(false);
    if(excerptRef.current){excerptRef.current=null;setReviewPlayback(null);}
  },[]);
  const stopReview=useCallback(()=>{if(excerptRef.current)stopPlayback();},[stopPlayback]);
  useEffect(stopReview,[stopReview,project?.id,project?.revision,sound?.id,picture?.id,page,soundMode]);
  useEffect(stopPlayback,[stopPlayback,activePhrase?.version,showPhrase,original,project?.score.score_json]);
  useEffect(()=>{
    if(!tabApi)return;
    const sync=()=>{
      const clock=playbackClock.current;
      if(clock&&!playingRef.current)tabApi.tickPosition=Math.max(0,Math.round(timeBeat(timeRef.current,clock)*960));
    };
    sync();tabApi.playerReady.on(sync);
    return()=>tabApi.playerReady.off(sync);
  },[tabApi,activePhrase?.version,project?.revision,original]);
  const seekFromControl=(target:number,eventId?:string)=>{
    stopReview();
    if(eventId)setSelected(eventId);
    seek(target);
  };
  const seekInitialObservation=async(onset:number,assetId:string,signal:AbortSignal)=>{
    const p=projectRef.current,source=sound,context=reviewContext.current;
    const target=reviewTarget(source,onset);
    const unavailable=()=>Error('Исходная запись или привязка изменилась. Обновите проект и наблюдения.');
    if(!p||!source||source.id!==assetId||target===null||context.busy||context.revisionPending||context.soundMode==='tab'||signal.aborted)throw unavailable();
    const route='/projects/'+p.id;
    // These reads do not grant score-edit authority. Recheck at the actual gesture.
    const verified=await api<OriginalMediaStatus>(route+'/research/original-media',{signal});
    const latest=await api<Project>(route,{signal});
    const now=reviewContext.current,current=projectRef.current;
    const latestAsset=latest.assets.find(a=>a.id===assetId);
    const element=audio.current;
    const expectedUrl=new URL(assetUrl(p,source,'audio'),window.location.href).href;
    if(signal.aborted||current?.id!==p.id||current.revision!==p.revision||
      latest.id!==p.id||latest.revision!==p.revision||verified.status!=='ready'||verified.asset_id!==assetId||
      now.busy||now.revisionPending||now.soundMode==='tab'||now.sound!==source||now.picture!==picture||
      !latestAsset||latestAsset.offset_us!==source.offset_us||latestAsset.scale!==source.scale||
      latestAsset.duration_us!==source.duration_us||reviewTarget(latestAsset,onset)!==target||
      !element||element.currentSrc!==expectedUrl||!Number.isFinite(element.duration)||onset/1e6>=element.duration){
      throw unavailable();
    }
    stopPlayback();
    seek(target);
  };
  const chooseNote=(note:NoteEvent)=>{setAnchorEdit(null);setSelected(note.id);seekFromControl(note.onset_us/1e6);setAnchorBeat(String(value(note.beat_position)));setAnchorTime(seconds(note.onset_us));};
  const beginPlayback=async(excerpt?:ReviewPlayback)=>{
    const mode=excerpt?'original':soundMode;
    if(mode!=='original'&&!tabApi?.isReadyForPlayback){setError('Синтез ещё загружается. Подождите несколько секунд или выберите оригинал.');return;}
    if(mode!=='tab'&&!sound&&!picture){setError('Для воспроизведения оригинала добавьте видео или аудио.');return;}
    setPrecise(false);setError('');
    const p=projectRef.current;
    if(excerpt){
      if(!p||p.id!==excerpt.projectId||sound?.id!==excerpt.assetId||!audio.current)return;
      stopPlayback();
      excerptRef.current=excerpt;setReviewPlayback(excerpt);
      if(excerpt.eventId)setSelected(excerpt.eventId);
      seek(excerpt.startUs/1e6);
    }else if(loop&&p&&(timeRef.current<p.range.start_us/1e6||timeRef.current>=p.range.end_us/1e6)){
      seek(p.range.start_us/1e6);
    }
    if(mode!=='tab'&&audio.current&&sound){
      audio.current.playbackRate=speed/sound.scale;audio.current.preservesPitch=true;
      try{await audio.current.play();}
      catch(e){
        if(!excerpt||excerptRef.current===excerpt){if(excerpt)stopReview();setError((e as Error).message);}
        return;
      }
    }
    if(excerpt&&excerptRef.current!==excerpt)return;
    if(mode!=='original'&&tabApi){tabApi.playbackSpeed=speed;tabApi.play();}
    if(video.current){video.current.playbackRate=speed/(picture?.scale||1);void video.current.play().catch(()=>{});}
    playingRef.current=true;setPlaying(true);
  };
  const togglePlay=async()=>{
    if(playingRef.current||excerptRef.current){stopPlayback();return;}
    await beginPlayback();
  };
  useEffect(()=>{let handle=0;const update=()=>{
    const p=projectRef.current;if(p&&playingRef.current){
      const excerpt=excerptRef.current;
      const mode=excerpt?'original':soundMode;
      const clock=playbackClock.current||p;
      let t=timeRef.current;
      if(mode==='tab'&&apiRef.current)t=beatTime(apiRef.current.tickPosition/960,clock);
      else if(audio.current&&sound)t=(audio.current.currentTime*1e6+(sound.audio_start_us||0))*sound.scale/1e6+sound.offset_us/1e6;
      else if(video.current&&picture)t=video.current.currentTime*picture.scale+picture.offset_us/1e6;
      if(excerpt&&(t>=excerpt.endUs/1e6||audio.current?.ended)){
        if(excerpt.repeat&&t>=excerpt.endUs/1e6){
          t=excerpt.startUs/1e6;seek(t);
          if(audio.current?.paused)void audio.current.play().catch(()=>{if(excerptRef.current===excerpt)stopReview();});
        }else{
          stopPlayback();t=Math.min(t,excerpt.endUs/1e6);seek(t);
        }
      }else if(!excerpt&&loop&&t>=p.range.end_us/1e6){
        seek(p.range.start_us/1e6);t=p.range.start_us/1e6;
      }
      if(mode!=='tab'&&audio.current?.ended){setPlaying(false);apiRef.current?.pause();video.current?.pause();}
      if(mode!=='tab'&&!sound&&video.current?.ended){setPlaying(false);apiRef.current?.pause();}
      if(video.current&&picture){const target=(t*1e6-picture.offset_us)/picture.scale/1e6;if(Math.abs(video.current.currentTime-target)>.08)video.current.currentTime=Math.max(0,target);}
      if(apiRef.current&&mode!=='tab'){
        const beat=timeBeat(t,clock),target=beat*960;
        if(mode==='both'){
          const ratio=(beatTime(beat+.1,clock)-beatTime(beat,clock))/(.1*60/(clock.score.tempo.findLast(x=>x.beat<=beat)?.bpm||120));
          apiRef.current.playbackSpeed=speed/Math.max(.1,ratio);
          if(Math.abs(apiRef.current.tickPosition-target)>100)apiRef.current.tickPosition=Math.max(0,target);
        }else apiRef.current.tickPosition=Math.max(0,target);
      }
      setTime(t);timeRef.current=t;
      const current=p.events.findLast(e=>e.track===p.selected_track&&e.onset_us<=t*1e6);if(current)setSelected(current.id);
    }handle=requestAnimationFrame(update);
  };handle=requestAnimationFrame(update);return()=>cancelAnimationFrame(handle);},[sound,picture,soundMode,loop,speed,stopPlayback,stopReview]);
  useEffect(()=>{if(audio.current)audio.current.playbackRate=speed/(sound?.scale||1);if(video.current)video.current.playbackRate=speed/(picture?.scale||1);if(tabApi)tabApi.playbackSpeed=speed;},[speed]);

  const step=(direction:number)=>{if(!picture)return;stopPlayback();const t=(timeRef.current*1e6-picture.offset_us)/picture.scale;const frames=picture.frames_us;const next=direction>0?frames.find(v=>v>t+2):frames.findLast(v=>v<t-2);if(next!==undefined){seek((next*picture.scale+picture.offset_us)/1e6);setPrecise(true);}};
  useEffect(()=>{const handler=(e:KeyboardEvent)=>{
    const target=e.target as HTMLElement;
    if(e.defaultPrevented||target.closest('input,textarea,select,[contenteditable],dialog'))return;
    // History/save shortcuts remain available after clicking a review or note button.
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();void command(e.shiftKey?'redo':'undo');return;}
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'){e.preventDefault();setNotice('Все подтверждённые правки уже сохранены локально.');return;}
    // Preserve native button activation and local waveform keyboard navigation.
    if(e.code==='Space'&&target.closest('button'))return;
    if(e.code==='Space'){e.preventDefault();void togglePlay();}
    if(e.key==='ArrowRight'){e.preventDefault();step(1);}if(e.key==='ArrowLeft'){e.preventDefault();step(-1);}
  };window.addEventListener('keydown',handler);return()=>window.removeEventListener('keydown',handler);});

  const updatePhrase=async(payload:PhraseDecision|RhythmSelection,suffix="")=>{
    const p=projectRef.current,id=phraseAnalysis,key=phraseKey;
    if(!p||busy||revisionPending)throw Error('Дождитесь обновления проекта');
    stopPlayback();setBusy(true);
    const path=`/projects/${p.id}/analyses/${id}/phrase-preview${suffix}`;
    const request=jsonPost({...payload,expected_revision:p.revision,idempotency_key:crypto.randomUUID()});
    try{
      let preview:PhrasePreviewData;
      try{preview=await api<PhrasePreviewData>(path,request);}
      catch(e){
        const status=(e as {status?:number}).status;
        if(status!==undefined&&status<500)throw e;
        preview=await api<PhrasePreviewData>(path,request);
      }
      if(preview.project&&projectRef.current?.id===p.id){
        const saved=preview.project;
        setProject(current=>current?.id===saved.id&&saved.revision>=current.revision?saved:current);
      }
      if(phraseKeyRef.current===key)setPhrase({key,preview});
    }catch(e){
      if((e as {status?:number}).status===409&&projectRef.current?.id===p.id)await refresh(p.id);
      throw e;
    }finally{setBusy(false);}
  };
  const changePhrase=(decision:PhraseDecision)=>updatePhrase(decision);
  const changePhraseRhythm=(selection:RhythmSelection)=>updatePhrase(selection,"/rhythm");
  const applyPhrase=async()=>{
    if(!activePhrase?.can_apply||busy||revisionPending)return;
    stopPlayback();
    const updated=await command('phrase_apply',{analysis_id:phraseAnalysis,version:activePhrase.version});
    if(updated){setShowPhrase(false);setOriginal(false);setPage('notes');setNotice('Распознанная партия сохранена в проекте.');}
  };
  const exportFile=async(kind:string)=>{if(!project)return;if(activePhrase||original){setError('Покажите сохранённую партию проекта перед экспортом.');return;}if(exportMenu.current)exportMenu.current.open=false;setBusy(true);setError('');try{const response=await fetch(`${API}/projects/${project.id}/export/${kind}?revision=${project.revision}`,{method:'POST'});if(!response.ok){const j=await response.json();throw Error(j.detail);}const url=URL.createObjectURL(await response.blob());const a=document.createElement('a');a.href=url;a.download=`${project.name}-corrected.${kind==='midi'?'mid':kind}`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);setNotice(kind==='gp'?'GP экспортирован. Для GP7 возможно предупреждение о версии файла.':'Файл экспортирован.');}catch(e){setError((e as Error).message);}finally{setBusy(false);}};
  const showOriginal=async()=>{if(!project)return;setShowPhrase(false);if(!originalJson){try{const s=await api<{score_json:string}>(`/projects/${project.id}/original-score`);setOriginalJson(s.score_json);}catch(e){setError((e as Error).message);return;}}setOriginal(!original);};
  const editing=anchorEdit&&project&&anchorEdit.projectId===project.id&&anchorEdit.revision===project.revision?project.anchors[anchorEdit.index]:undefined;
  const anchorCandidate={beat:editing?editing.beat:{num:Math.round(Number(anchorBeat)*960),den:960},time_us:Math.round(Number(anchorTime)*1e6)};
  const otherAnchors=project?.anchors.filter((_,i)=>!editing||i!==anchorEdit?.index)||[];
  const editAnchor=(i:number)=>{
    if(!project||busy)return;
    const a=project.anchors[i];if(!a)return;
    setAnchorEdit({projectId:project.id,revision:project.revision,index:i});
    setAnchorBeat(String(value(a.beat)));setAnchorTime(String(a.time_us/1e6));seek(a.time_us/1e6);
  };
  const cancelAnchorEdit=()=>{
    setAnchorEdit(null);setAnchorBeat(event?String(value(event.beat_position)):'0');
    setAnchorTime(String(timeRef.current));
  };
  const anchorIssue=(()=>{
    if(!anchorBeat.trim()||!anchorTime.trim()||!Number.isSafeInteger(anchorCandidate.beat.num)||!Number.isSafeInteger(anchorCandidate.time_us)||Number(anchorBeat)<0||Number(anchorTime)<0)return 'Введите неотрицательные долю и время.';
    if(otherAnchors.some(a=>value(a.beat)===value(anchorCandidate.beat)))return 'На этой доле уже есть опорная точка. Используйте её редактирование.';
    if(otherAnchors.some(a=>value(a.beat)<value(anchorCandidate.beat)?a.time_us>=anchorCandidate.time_us:a.time_us<=anchorCandidate.time_us))return 'Порядок точек противоречит времени записи.';
    return '';
  })();
  const unchangedAnchor=!!editing&&editing.time_us===anchorCandidate.time_us;
  const syncAnchor=async()=>{
    if(!project||anchorIssue||busy||unchangedAnchor)return;
    // Do not submit a stale edit as a new anchor after an external revision change.
    if(anchorEdit&&!editing)return;
    const anchors=editing?project.anchors.map((a,i)=>i===anchorEdit?.index?anchorCandidate:a):[...project.anchors,anchorCandidate];
    const result=await command('sync',{anchors});
    if(result&&editing)setAnchorEdit(null);
  };
  const mediaBusy=job&&['queued','running'].includes(job.status);
  const rangeDraft={start_us:Math.round(Number(rangeStart)*1e6),end_us:Math.round(Number(rangeEnd)*1e6)};
  const rangeValid=!!rangeStart.trim()&&!!rangeEnd.trim()&&Number.isSafeInteger(rangeDraft.start_us)&&Number.isSafeInteger(rangeDraft.end_us)&&Number(rangeStart)>=0&&rangeDraft.start_us<rangeDraft.end_us&&rangeDraft.end_us<=600000000;
  const rangeChanged=!!project&&(project.range.start_us!==rangeDraft.start_us||project.range.end_us!==rangeDraft.end_us);
  // Reset concerns the raw input, not the rounded numeric range. Empty,
  // invalid or equivalent text can differ even when the numbers match.
  const rangeEdited=!!project&&(rangeStart!==String(project.range.start_us/1e6)||rangeEnd!==String(project.range.end_us/1e6));
  const resetRange=()=>{if(project){setRangeStart(String(project.range.start_us/1e6));setRangeEnd(String(project.range.end_us/1e6));}};
  const saveRange=async()=>{
    if(!project||busy||!rangeValid)return;
    // Applying the same bounds still expresses manual intent: the server
    // clears range_auto. Do not confuse numeric equality with state equality.
    await command('range',rangeDraft);
  };

  return <div className={project?"app studio":"app library"} data-inspector={inspectorVisible?"open":"closed"} onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();if(busy)return;const file=e.dataTransfer.files[0];if(!file)return;if(supportedGP.test(file.name))void create(file);else if(project)void importMedia(file);}}>
    <header className="header"><button className="brand" disabled={busy} onClick={()=>{audio.current?.pause();tabApi?.stop();setPlaying(false);setProject(null);localStorage.removeItem('lastProject');void api<typeof projects>('/projects').then(setProjects);}} aria-label="Все проекты"><BrandLogo/></button>
      {project?<><div className="projectTitle"><strong title={project.name}>{project.name}</strong></div><span className="saveStatus"><i/>{busy?'Сохранение…':`Сохранено · рев. ${project.revision}`}</span><ThemeButton/><div className="historyButtons"><button disabled={busy||!project.can_undo} onClick={()=>void command('undo')} title="Отменить · Ctrl+Z" aria-label="Отменить"><Icon name="undo"/></button><button disabled={busy||!project.can_redo} onClick={()=>void command('redo')} title="Повторить · Ctrl+Shift+Z" aria-label="Повторить"><Icon name="redo"/></button></div><details className="exportMenu" ref={exportMenu}><summary className="primary"><Icon name="export"/> Экспорт</summary><div><button disabled={busy||!!activePhrase||original} onClick={()=>void exportFile('gp')}>Guitar Pro · .gp</button><button disabled={busy||!!activePhrase||original} onClick={()=>void exportFile('midi')}>MIDI · .mid</button><button disabled={busy||!!activePhrase||original} onClick={()=>void exportFile('json')}>Отчёт · .json</button><small>{activePhrase||original?'Покажите сохранённый таб проекта или примените распознанную партию.':'Вся партитура. Перед GP проверяется сохранение музыкальных данных.'}</small></div></details></>:<><span className="tagline" lang="en">The logic of music.</span><span className="localBadge"><i/> Работа локально</span><ThemeButton/></>}
    </header>
    {error&&<div className="banner error" role="alert"><span>{error}</span><button onClick={()=>setError('')} aria-label="Закрыть ошибку">×</button></div>}
    {notice&&<div className="banner notice" role="status">{notice}</div>}
    <input ref={gpInput} className="hidden" type="file" accept=".gp,.gp3,.gp4,.gp5,.gpx" onChange={e=>{if(e.target.files?.[0])void create(e.target.files[0]);e.target.value='';}}/>
    <input ref={mediaInput} className="hidden" type="file" accept="video/*,audio/*,.mkv,.flac" onChange={e=>{if(e.target.files?.[0])void importMedia(e.target.files[0]);e.target.value='';}}/>
    {!project?<main className="home">
      <div className="newHeader"><h1>Новый проект</h1>
        <button disabled={busy} onClick={()=>void create()}><Icon name="score"/> Учебный проект</button>
      </div>
      <div className="sources">
        <VideoPhrasePreview disabled={busy} onOpen={openPublishedRecording}/><AudioDraft disabled={busy} onOpen={openAudioDraft} onResearchOpen={openResearchDraft} onResumeLegacy={openPublishedRecording}/><button className="sourceTile gpSource" disabled={busy} onClick={()=>gpInput.current?.click()} aria-label="Открыть Guitar Pro">
          <SourceArt kind="gp"/><span><strong>Открыть Guitar Pro</strong><small>GP, GP3–5, GPX · правка табов</small></span><Icon name="arrow"/>
        </button>
      </div>
      <Library projects={projects} disabled={busy} open={id=>void openProject(id)}>
        <StorageTools disabled={busy} onRestored={restored} onError={setError} onStorageChanged={storageChanged}/></Library></main>:<>
      <div className="workspaceBar"><label>Партия <select aria-label="Партия" value={project.selected_track} disabled={busy} onChange={e=>{setOriginalJson('');void command('track',{track:Number(e.target.value)});}}>{project.score.tracks.map(t=><option key={t.index} value={t.index} disabled={!t.editable}>{t.index+1}. {t.name}{!t.editable?' · просмотр':''}</option>)}</select></label><span className="subtle">{project.score.bar_count} тактов · {events.length} нот</span><div className="layoutOptions" role="group" aria-label="Вид редактора">
          <button aria-pressed={layout==='both'} onClick={()=>changeLayout('both')}><Icon name="split"/> Вместе</button>
          <button aria-label="К записи ↑" aria-pressed={layout==='recording'} onClick={()=>changeLayout('recording')}><Icon name="video"/> Видео</button>
          <button aria-label="К табам" aria-pressed={layout==='score'} onClick={()=>changeLayout('score')}><Icon name="score"/> Табы</button>
        </div><button className="secondary" disabled={busy||!!mediaBusy} onClick={()=>mediaInput.current?.click()}>＋ Видео / аудио</button>
        <button className="inspectorToggle" aria-controls="review-panel" aria-expanded={inspectorVisible}
          onClick={()=>setInspectorVisible(value=>!value)}
          title={inspectorVisible?'Скрыть правую панель':'Показать правую панель'}
          aria-label={inspectorVisible?'Скрыть правую панель':'Показать правую панель'}><Icon name="inspector"/></button>
      </div>
      <Workspace tools={<ToolRail page={page} onChange={chooseTool}/>}>
      <section className="leftColumn" data-view={layout}><section id="recording" tabIndex={-1} className="panel videoPanel"><div className="panelTitle"><h2><Icon name="video"/> Видео</h2><div className="inline"><span className="miniTag">{picture?`${picture.width}×${picture.height}`:'МЕДИА'}</span>{picture&&<label className="zoom">Масштаб <select value={zoom} onChange={e=>setZoom(Number(e.target.value))}><option value={1}>1×</option><option value={1.5}>1.5×</option><option value={2}>2×</option><option value={3}>3×</option></select></label>}</div></div>
      {project.draft_evidence&&<OriginalRecording key={project.id} project={project} job={job} busy={busy||!!mediaBusy} revisionPending={revisionPending} checkVersion={originalCheck} onPrepare={()=>void updateOriginalRecording(true)} onRefresh={()=>void updateOriginalRecording(false)}/>}
      <div className="videoViewport" onPointerMove={e=>{if(zoom>1){const r=e.currentTarget.getBoundingClientRect();setOrigin(`${(e.clientX-r.left)/r.width*100}% ${(e.clientY-r.top)/r.height*100}%`);}}}>
        {picture?<><video ref={video} src={assetUrl(project,picture,'video')} muted playsInline preload="auto" style={{transform:`scale(${zoom})`,transformOrigin:origin}}/>{precise&&!playing&&<img alt="Исходный кадр по PTS" src={`${API}/projects/${project.id}/assets/${picture.id}/frame?time_us=${Math.max(0,Math.round((time*1e6-picture.offset_us)/picture.scale))}`} style={{transform:`scale(${zoom})`,transformOrigin:origin}}/>}<GeometryOverlay result={tracking.result} time={time} asset={picture} visible={showGrid} handRanges={project.vision?.hand_ranges} style={{transform:`scale(${zoom})`,transformOrigin:origin}}/><span className="videoCaption">{precise&&!playing?'ИСХОДНЫЙ КАДР · PTS':'ПРОКСИ ДЛЯ ПРОСМОТРА'}</span></>:project.draft_evidence?<div className="videoEmpty"><h3>Аудио исполнения</h3><p>Используйте звуковую волну для сверки с табулатурой.</p></div>:<div className="videoEmpty"><span className="playOutline"><Icon name="video"/></span><h3>Добавь запись исполнения</h3><p>Видео грифа или отдельную звуковую дорожку</p><button className="secondary" disabled={busy||!!mediaBusy} onClick={()=>mediaInput.current?.click()}>Выбрать файл</button></div>}
      </div><div className="mediaStrip"><span>{picture?.name||sound?.name||'MP4 · MOV · MKV · WAV · FLAC · MP3'}</span>{picture&&<span>{picture.frames_us.length} исходных кадров</span>}</div></section>
      <section id="score" tabIndex={-1} className="panel scorePanel"><div className="panelTitle"><h2><Icon name="score"/> Табулатура</h2><div className="scoreActions"><button className="primary" onClick={()=>{chooseTool('analysis');setGuidedReview(true);}}>Проверить исполнение</button><button className={original?'active':''} onClick={()=>void showOriginal()}>{original?'Показать результат':'Исходный таб'}</button></div></div>{original&&<div className="sourceNotice">Исходная партия · выбор нот доступен, правки применяются к результату</div>}{project.draft_evidence&&<InitialReview key={project.id} project={project} sound={sound} busy={busy||!!mediaBusy} revisionPending={revisionPending} soundMode={soundMode} onSeek={seekInitialObservation}/>}{page==='analysis'&&phraseAnalysis&&<div className="phraseSummary">
        {phraseResult?.preview?<button className="secondary" aria-pressed={showPhrase} onClick={()=>{stopPlayback();setOriginal(false);setShowPhrase(!showPhrase);}}>{showPhrase?'Показать таб проекта':'Показать распознанную партию'}</button>
          :phraseResult?.error?<span role="status">{phraseResult.error}</span>:<span role="status">Собираем табулатуру…</span>}
      </div>}
      {activePhrase&&<section aria-label="Распознанная партия"><div className="sourceNotice">Предварительная партия по записи. Выберите ноту, чтобы перейти к её атаке.</div>
        {sound&&<div className="phraseSummary"><button className="secondary" onClick={()=>{
          const key=`phrase:${phraseAnalysis}`;
          if(reviewPlayback?.key===key&&playing){stopReview();return;}
          const sourceStart=sound.offset_us+(sound.audio_start_us||0)*sound.scale;
          const sourceEnd=sound.offset_us+sound.duration_us*sound.scale;
          void beginPlayback({key,projectId:project.id,assetId:sound.id,repeat:false,
            startUs:Math.max(0,Math.ceil(sourceStart),phraseStart(activePhrase)-200000),
            endUs:Math.min(Math.floor(sourceEnd),phraseEnd(activePhrase)+100000)});
        }}>{reviewPlayback?.key===`phrase:${phraseAnalysis}`&&playing?'Остановить фразу':'Прослушать всю фразу'}</button></div>}
        <PhraseScore preview={activePhrase} time={time} onSeek={seekFromControl} onApi={setTabApi}/>
        <PhraseRhythm preview={activePhrase} onChange={changePhraseRhythm} disabled={busy||revisionPending||!!mediaBusy}/>
        <div className="phraseReview" aria-label="Сохранение распознанной партии">
          <strong>Версия выбранной дорожки</strong>
          <small>Замена всей дорожки «{activePhrase.target_track||track?.name}» ({activePhrase.replaced_count??events.length} прежних атак). Заменяются также ноты вне участка анализа. Техники и обозначения черновика могут потребовать повторного внесения. Исходник и история доступны после сохранения.</small>
          {activePhrase.apply_error&&<p role="status" className="analysisWarning">{activePhrase.apply_error}</p>}
          <button className="primary" disabled={busy||revisionPending||!!mediaBusy||!activePhrase.can_apply} onClick={()=>void applyPhrase()}>Применить партию к дорожке</button>
        </div></section>}
      {phraseResult?.preview&&<div hidden={!showPhrase}>
        <PhraseReview key={phraseKey} preview={phraseResult.preview} disabled={busy||revisionPending}
          onSeek={seekFromControl} onListen={point=>{
            if(!sound)return;
            const excerpt=reviewExcerpt(sound,point.onset_us,point.offset_us,
              {startUs:0,endUs:Math.floor(sound.offset_us+sound.duration_us*sound.scale)},'routes' in point?4_200_000:undefined);
            if(excerpt)void beginPlayback({...excerpt,key:`phrase:${phraseAnalysis}:${point.observation_id}`,
              projectId:project.id,assetId:sound.id,repeat:false});
          }} onChange={changePhrase}/>
      </div>}
      {!activePhrase&&<div className="scoreScroll"><Score scoreJson={original&&originalJson?originalJson:project.score.score_json} track={project.selected_track} onApi={setTabApi} onError={setError} onNote={address=>{const note=project.events.find(e=>e.address===address);if(note)chooseNote(note);}}/></div>}</section>
      <section className="panel wavePanel">
        <div className="transport"><div className="inline"><button disabled={!picture} onClick={()=>step(-1)} aria-label="Предыдущий кадр"><Icon name="previous"/></button><button className="play" onClick={()=>void togglePlay()} aria-label={playing?'Пауза':'Воспроизвести'}><Icon name={playing?'pause':'play'}/></button><button disabled={!picture} onClick={()=>step(1)} aria-label="Следующий кадр"><Icon name="next"/></button><span className="timecode">{time.toFixed(3)}<small> / {((sound?.duration_us||picture?.duration_us||project.range.end_us)/1e6).toFixed(3)} c</small></span></div><div className="inline"><button className={loop?'active':''} onClick={()=>setLoop(!loop)} aria-label="Повтор участка" aria-pressed={loop}><Icon name="loop"/></button><select aria-label="Скорость" value={speed} onChange={e=>setSpeed(Number(e.target.value))}>{[.25,.5,.75,1,1.25,1.5].map(s=><option key={s} value={s}>{s}×</option>)}</select><select aria-label="Источник звучания" value={soundMode} onChange={e=>{stopPlayback();setSoundMode(e.target.value);}}><option value="original">Оригинал</option><option value="tab">Синтез таба</option><option value="both">Оригинал + таб</option></select></div></div>
        <Waveform key={`${project.id}-${sound?.id||'none'}`} asset={sound} picture={picture} project={project} time={time} reviewExcerpt={reviewPlayback} onSeek={seekFromControl} onRange={(a,b)=>{stopReview();void command('range',{start_us:Math.round(a*1e6),end_us:Math.round(b*1e6)});}}/>
        <div className="rangeEditor" role="group" aria-label="Редактор участка"><div className="rangeHeading"><span className="eyebrow">Участок анализа и повтора</span><span className="rangeDuration">Длительность: {rangeValid?((rangeDraft.end_us-rangeDraft.start_us)/1e6).toFixed(3)+' с':'—'}</span></div><div className="rangeFields"><label>От <input inputMode="decimal" aria-label="Начало участка" value={rangeStart} onChange={e=>setRangeStart(e.target.value)}/></label><button disabled={busy} aria-label="Взять левую границу из курсора" onClick={()=>setRangeStart(String(Math.round(timeRef.current*1e6)/1e6))}>От курсора</button><label>До <input inputMode="decimal" aria-label="Конец участка" value={rangeEnd} onChange={e=>setRangeEnd(e.target.value)}/></label><button disabled={busy} aria-label="Взять правую границу из курсора" onClick={()=>setRangeEnd(String(Math.round(timeRef.current*1e6)/1e6))}>До курсора</button></div><div className="rangeActions"><button disabled={busy||!rangeValid} onClick={()=>void saveRange()}>Задать</button><button disabled={busy||!rangeEdited} onClick={resetRange}>Сбросить ввод</button><button disabled={busy} onClick={()=>seekFromControl(project.range.start_us/1e6)}>К началу участка</button><button disabled={busy} onClick={()=>seekFromControl(project.range.end_us/1e6)}>К концу участка</button></div>{!rangeValid?<small className="analysisWarning" role="status">Укажите границы: 0 ≤ начало &lt; конец ≤ 600 с.</small>:<small className="rangeState" role="status">{rangeChanged?'Границы не сохранены. Нажмите «Задать», чтобы применить их к анализу и повтору.':project.range_auto?'Автоматический участок. «Задать» закрепит текущие границы.':'Границы сохранены. Повтор использует этот участок.'}</small>}</div></section>
      </section>
      <aside className="rightColumn" id="review-panel" tabIndex={-1} aria-label="Панель редактирования и проверки"><PanelHeading page={page}/>
        {page==='notes'?<><NoteList key={`${project.id}-${project.selected_track}`} events={events} original={project.original_events} selected={selected} onSelect={chooseNote}/>{event?<NoteEditor stringCount={track?.tuning.length||6} key={`${project.id}-${event.id}-${project.revision}`} note={event} original={project.original_events?.find(e=>e.address===(event.source_address||event.address))} disabled={busy} onApply={patch=>void command('note',{id:event.id,patch})}/>:<div className="emptySmall">Выбери ноту в табе или списке</div>}</>:page==='analysis'?<AudioReview onOpenGeometry={()=>setPage('geometry')} phrasePreviewReady={!!activePhrase} onPhraseAnalysis={setPhraseAnalysis} selectedEventId={selected} guided={guidedReview} onExitGuided={()=>setGuidedReview(false)} time={time} project={project} asset={sound} job={job} busy={busy} revisionPending={revisionPending} onJob={setJob} onCommand={command} onSeek={seekFromControl} picture={picture} reviewPlayback={reviewPlayback} onPlayReview={beginPlayback} onStopReview={stopReview} onError={setError}/>:page==='rhythm'?<RhythmPanel key={`${project.id}-${project.selected_track}`} project={project} busy={busy} time={time} onCommand={command} onSeek={seek} onError={setError}/>:page==='geometry'?<NeckPanel project={project} asset={picture} time={time} busy={busy} job={job} tracking={tracking} onJob={setJob} onCommand={command} onError={setError} onSeek={seek} showGrid={showGrid} onShowGrid={setShowGrid}/>:page==='sync'?<section className="settingsPanel"><h3>Опорные точки</h3>{editing&&<p className="anchorEditing" role="status">Редактирование точки {(anchorEdit?.index??0)+1}. Доля сохраняется, меняется только время.</p>}<p>1. Выбери ноту в табулатуре. 2. Найди её атаку на звуковой волне и подставь текущее время. 3. Проверь значения и добавь точку.</p><label>Доля в партии (с нуля)<input aria-label="Доля точки" type="number" min="0" step="any" readOnly={!!editing} value={anchorBeat} onChange={e=>setAnchorBeat(e.target.value)}/></label>{event&&!editing&&<button className="secondary full" disabled={busy} onClick={()=>setAnchorBeat(String(value(event.beat_position)))}>Доля выбранной ноты: {value(event.beat_position)} · {pitch(event.base_midi)}</button>}<label>Время в записи, с<input aria-label="Время точки" type="number" min="0" step="0.001" value={anchorTime} onChange={e=>setAnchorTime(e.target.value)}/></label><button className="secondary full" disabled={busy} onClick={()=>setAnchorTime(timeRef.current.toFixed(3))}>Текущее время</button>{anchorIssue&&<p className="analysisWarning" role="status">{anchorIssue}</p>}<button className="primary full" disabled={busy||!!anchorIssue||unchangedAnchor} onClick={()=>void syncAnchor()}>{editing?'Сохранить время точки':'Добавить точку'}</button>{editing&&<button className="secondary full" disabled={busy} onClick={cancelAnchorEdit}>Отменить редактирование</button>}<div className="anchorSummary"><strong>Сохранённые точки: {project.anchors.length}</strong><small>{project.anchors.length===0?'Нет точек. Начни с надёжно узнаваемой атаки.':project.anchors.length===1?'Одна точка задаёт сдвиг. Добавь вторую в другой части фразы.':'Проверь соответствия в начале, середине и конце фразы; количество точек не гарантирует точность.'}</small><small>На волне точки отмечены бирюзовыми номерами. После изменения точек запусти аудиосверку заново.</small></div><div className="anchorList">{project.anchors.map((a,i)=><div key={i}><span><b>{i+1}.</b> Доля {value(a.beat)} → {seconds(a.time_us)} с</span><button className="anchorSeek" aria-label={`Перейти к точке ${i+1}`} disabled={busy} onClick={()=>seek(a.time_us/1e6)}>Перейти</button><button className="anchorSeek" aria-label={`Редактировать точку ${i+1}`} disabled={busy} onClick={()=>editAnchor(i)}>Изменить</button><button aria-label={`Удалить точку ${i+1}`} disabled={busy||!!editing} onClick={()=>void command('sync',{anchors:project.anchors.filter((_,j)=>j!==i)})}>×</button></div>)}</div><Instrument key={`${project.id}-${project.revision}`} track={track} frets={project.fret_count} disabled={busy} onSave={p=>void command('instrument',p)}/></section>:<section className="settingsPanel"><StorageTools project={project} disabled={busy||!!mediaBusy} onRestored={restored} onError={setError} onStorageChanged={storageChanged}/><span className="eyebrow accent">ИСТОЧНИКИ ПРОЕКТА</span><h3>Видео и звук</h3><p>Подготовленные копии и исходники хранятся в каталоге проекта. Дополнительное аудио можно сдвинуть относительно видео.</p>{ready.map(a=><div className="assetCard" key={a.id}><strong>{a.name}</strong><small>{(a.duration_us/1e6).toFixed(2)} c · {a.has_video?`${a.width}×${a.height}`:`${a.channels} кан.`}</small><div className="inline">{a.has_video&&<button className={picture?.id===a.id?'active':''} onClick={()=>setVideoId(a.id)}>Видео</button>}{a.has_audio&&<button className={sound?.id===a.id?'active':''} onClick={()=>setAudioId(a.id)}>Звук</button>}</div><AssetAlignment asset={a} disabled={busy} onSave={p=>void command('asset_alignment',p)}/></div>)}<button className="secondary full" disabled={busy||!!mediaBusy} onClick={()=>mediaInput.current?.click()}>＋ Выбрать медиафайл</button><h4>Локальный набор real-test</h4>{catalog.filter(f=>f.type==='media').map(f=><button className="localFile" key={f.relative_path} disabled={busy||!!mediaBusy} onClick={()=>void importMedia(undefined,f)}><span>▷</span><span>{f.name}<small>{(f.bytes/1024/1024).toFixed(1)} МБ</small></span><span>＋</span></button>)}{!catalog.length&&<small>Добавь записи в real-test. Папка исключена из Git.</small>}</section>}
        {mediaBusy&&<div className="jobStatus" role="status"><span className="spinner"/><div><strong>{job.kind==='vision'?'Трекинг грифа':job.kind==='analysis'?'Аудиосверка':'Подготовка медиа'}</strong><small>{job.message}{job.total_units?` · ${job.completed_units}/${job.total_units}`:''}</small></div><button onClick={()=>void api(`/projects/${project.id}/jobs/${job.id}/cancel`,{method:'POST'})}>Отмена</button></div>}
        {project.score.diagnostics.filter(d=>d.track===project.selected_track).length>0&&<div className="diagnostics" role="status"><strong>Проверь ритм тактов</strong>{project.score.diagnostics.filter(d=>d.track===project.selected_track).map((d,i)=><p key={i}>{d.message}</p>)}</div>}
      </aside></Workspace><audio ref={audio} src={sound?assetUrl(project,sound,'audio'):undefined} preload="auto"/>
      <footer><span><i/> Работа локально · автоматическое сохранение</span><span>Аудиосверка · предложения применяются после подтверждения</span><button onClick={()=>void refresh(project.id).then(()=>setNotice('Проект обновлён с диска'))}>Обновить проект</button></footer>
    </>}
  </div>;
}

function NoteList({events,original,selected,onSelect}:{events:NoteEvent[];original:NoteEvent[];selected:string;onSelect:(note:NoteEvent)=>void}){
  const size=6,[page,setPage]=useState(0),pages=Math.max(1,Math.ceil(events.length/size));
  const selectedIndex=events.findIndex(n=>n.id===selected);
  useEffect(()=>{if(selectedIndex>=0)setPage(Math.floor(selectedIndex/size));},[selected,selectedIndex]);
  const current=Math.min(page,pages-1),visible=events.slice(current*size,(current+1)*size);
  return <div className="notesList"><div className="listHeading"><span>Такт</span><span>Нота</span><span>Струна / лад</span><span>Время, с · Доли</span></div>{visible.map(n=>{const old=original?.find(e=>e.address===(n.source_address||n.address));const changed=old&&(old.fret!==n.fret||old.string!==n.string||old.duration!==n.duration||old.dots!==n.dots);return <button key={n.id} className={`noteRow ${selected===n.id?'selected':''}`} onClick={()=>onSelect(n)} aria-pressed={selected===n.id} aria-label={`Такт ${n.bar+1}, струна ${n.string}, лад ${n.fret}`}><span className="barNumber">{n.bar+1}</span><span className="notePitch">{pitch(n.base_midi)}</span><span className="notePosition"><b>{n.string}</b> {n.fret===0?'открытая':n.fret+' лад'} {n.bend_points.length?'· bend':''}</span><span className="noteTime">{seconds(n.onset_us)}<small>{changed?'правка':n.locked_fields.length?'закреплено':`${value(n.duration_beats)} дол.`}</small></span><span className={changed?'changeDot':'rowDot'}/></button>;})}
    {pages>1&&<nav className="notePages" aria-label="Страницы списка нот"><button aria-label="Предыдущие ноты" disabled={current===0} onClick={()=>setPage(current-1)}>‹</button><span>{current*size+1}–{Math.min(events.length,(current+1)*size)} из {events.length}</span><button aria-label="Следующие ноты" disabled={current===pages-1} onClick={()=>setPage(current+1)}>›</button></nav>}
  </div>;
}
function NoteEditor({note,original,disabled,onApply,stringCount}:{stringCount:number;note:NoteEvent;original:NoteEvent|undefined;disabled:boolean;onApply:(patch:unknown)=>void}){
  const [fret,setFret]=useState(note.fret),[string,setString]=useState(note.string),[duration,setDuration]=useState(note.duration),[dots,setDots]=useState(note.dots);
  const [onset,setOnset]=useState(seconds(note.onset_us)),[offset,setOffset]=useState(seconds(note.offset_us));
  const [bend,setBend]=useState(note.bend_points.map(p=>`${p.position}:${p.cents}`).join(' ')),[slide,setSlide]=useState(note.slide_out),[vibrato,setVibrato]=useState(note.vibrato),[tie,setTie]=useState(note.tie),[hammer,setHammer]=useState(note.hammer),[mute,setMute]=useState(note.palm_mute),[locks,setLocks]=useState(note.locked_fields);
  const [formError,setFormError]=useState('');
  const save=(e:React.FormEvent)=>{e.preventDefault();setFormError('');let points: {position:number;cents:number}[]=[];
    if(bend.trim()) {points=bend.trim().split(/\s+/).map(p=>{const [position,cents]=p.split(':').map(Number);return {position,cents};});if(points.some(p=>!Number.isFinite(p.position)||!Number.isFinite(p.cents))){setFormError('Бенд: пары позиция:центы, например 0:0 1:200');return;}}
    const patch:Record<string,unknown>={};
    for(const [key,a,b] of [['string',string,note.string],['fret',fret,note.fret],['duration',duration,note.duration],['dots',dots,note.dots],['slide_out',slide,note.slide_out],['vibrato',vibrato,note.vibrato],['tie',tie,note.tie],['hammer',hammer,note.hammer],['palm_mute',mute,note.palm_mute]] as const){if(a!==b)patch[key]=a;}
    if(onset!==seconds(note.onset_us))patch.onset_us=Math.round(Number(onset)*1e6);
    if(offset!==seconds(note.offset_us))patch.offset_us=Math.round(Number(offset)*1e6);
    if(bend!==note.bend_points.map(p=>`${p.position}:${p.cents}`).join(' '))patch.bend_points=points;
    if(JSON.stringify(locks)!==JSON.stringify(note.locked_fields))patch.locked_fields=locks;
    onApply(patch);
  };
  return <form className="noteEditor" onSubmit={save}><div className="editorHeading"><div><span className="eyebrow">Такт {note.bar+1}</span><h2>{pitch(note.base_midi)} <small>{note.string} струна / {note.fret} лад</small></h2></div><button className="primary" type="submit" disabled={disabled} aria-label="Применить правку">Применить</button></div>{original&&<div className="originalValue">В исходнике <strong>{original.string} струна · {original.fret} лад</strong></div>}
    <div className="formGrid"><label>Струна<select aria-label="Струна" value={string} onChange={e=>setString(Number(e.target.value))}>{Array.from({length:stringCount},(_,i)=>i+1).map(n=><option key={n} value={n}>{n}{n===1?' · тонкая':''}</option>)}</select></label><label>Лад<input aria-label="Лад" type="number" min={0} max={36} value={fret} onChange={e=>setFret(Number(e.target.value))}/></label><label>Длительность<select aria-label="Длительность" value={duration} onChange={e=>setDuration(Number(e.target.value))}>{[1,2,4,8,16,32,64].map(d=><option key={d} value={d}>1/{d}</option>)}</select></label><label>Точки<select aria-label="Точки длительности" value={dots} onChange={e=>setDots(Number(e.target.value))}><option value={0}>Без точки</option><option value={1}>Одна</option><option value={2}>Две</option></select></label><label>Начало в записи, с<input aria-label="Начало ноты" type="number" step=".001" value={onset} onChange={e=>setOnset(e.target.value)}/></label><label>Конец в записи, с<input aria-label="Конец ноты" type="number" step=".001" value={offset} onChange={e=>setOffset(e.target.value)}/></label></div>
    <small className="fieldHelp">Времена в записи — ручные метки проекта. Ритм GP меняется полями длительности и точек.</small>
    <details className="techniques"><summary>Техники исполнения</summary><label>Кривая бенда · позиция:центы<input aria-label="Кривая бенда" value={bend} placeholder="0:0 1:200" onChange={e=>setBend(e.target.value)}/></label><div className="formGrid"><label>Слайд<select value={slide} onChange={e=>setSlide(Number(e.target.value))} aria-label="Слайд"><option value={0}>Нет</option><option value={1}>Shift</option><option value={2}>Legato</option></select></label><label>Вибрато<select value={vibrato} onChange={e=>setVibrato(Number(e.target.value))}><option value={0}>Нет</option><option value={1}>Обычное</option><option value={2}>Широкое</option></select></label></div><label className="check"><input type="checkbox" checked={tie} onChange={e=>setTie(e.target.checked)}/>Лига от предыдущей ноты</label><label className="check"><input type="checkbox" checked={hammer} onChange={e=>setHammer(e.target.checked)}/>Hammer-on / pull-off к следующей</label><label className="check"><input type="checkbox" checked={mute} onChange={e=>setMute(e.target.checked)}/>Palm mute</label><small>Цель слайда — следующая нота на той же струне. Высота связанных лигой нот правится вместе.</small></details>
    <details className="locks"><summary>Закрепить поля для будущего анализа</summary><div className="lockFields">{[['pitch','Высота'],['string','Струна'],['fret','Лад'],['time','Время'],['technique','Техника']].map(([key,label])=><label className="check" key={key}><input type="checkbox" checked={locks.includes(key)} onChange={e=>setLocks(e.target.checked?[...locks,key]:locks.filter(k=>k!==key))}/>{label}</label>)}</div></details>
    {formError&&<p className="errorText">{formError}</p>}
  </form>;
}
function Instrument({track,frets,disabled,onSave}:{track:Track|undefined;frets:number;disabled:boolean;onSave:(p:unknown)=>void}){
  const [tuning,setTuning]=useState(track?.tuning.join(' ')||''),[capo,setCapo]=useState(track?.capo||0),[fretCount,setFretCount]=useState(frets);
  return <details className="instrument"><summary>Параметры инструмента</summary><label>Строй · MIDI от тонкой струны<input aria-label="Строй MIDI" value={tuning} onChange={e=>setTuning(e.target.value)}/></label><small>Из партии: {track?.tuning.join(' ')} · строй подтверждает пользователь.</small><div className="formGrid"><label>Каподастр<input aria-label="Каподастр" type="number" min={0} max={24} value={capo} onChange={e=>setCapo(Number(e.target.value))}/></label><label>Число ладов<input type="number" min={12} max={36} value={fretCount} onChange={e=>setFretCount(Number(e.target.value))}/></label></div><button className="secondary full" disabled={disabled} onClick={()=>onSave({capo,tuning:tuning.trim().split(/\s+/).map(Number),fret_count:fretCount})}>Сохранить инструмент</button></details>;
}
function AssetAlignment({asset,disabled,onSave}:{asset:Asset;disabled:boolean;onSave:(p:unknown)=>void}){
  const [offset,setOffset]=useState(seconds(asset.offset_us)),[scale,setScale]=useState(String(asset.scale));
  return <details><summary>Сдвиг и масштаб времени</summary><div className="formGrid"><label>Сдвиг, с<input value={offset} onChange={e=>setOffset(e.target.value)}/></label><label>Масштаб<input value={scale} onChange={e=>setScale(e.target.value)}/></label></div><button disabled={disabled} onClick={()=>onSave({id:asset.id,offset_us:Math.round(Number(offset)*1e6),scale:Number(scale)})}>Применить привязку</button></details>;
}

const root=createRoot(document.getElementById('root')!);

async function openWorkspace(){
  const ticket=new URLSearchParams(window.location.hash.slice(1)).get('session');
  if(ticket!==null)window.history.replaceState(null,'',window.location.pathname+window.location.search);
  try{
    if(ticket)await fetch('/api/v1/session',{method:'POST',headers:{'X-Tab-Refiner-Ticket':ticket}});
    const session=await fetch('/api/v1/session',{cache:'no-store'});
    if(!session.ok)throw new Error('Сессия недоступна');
    root.render(<App/>);
  }catch{
    root.render(<main className="home"><div className="intro"><BrandLogo/><h1>RITSU</h1>
      <p>Откройте рабочее место через лаунчер или ссылку из команды запуска.</p></div></main>);
  }
}

window.addEventListener('hashchange',()=>{if(window.location.hash.startsWith('#session='))void openWorkspace();});
void openWorkspace();
