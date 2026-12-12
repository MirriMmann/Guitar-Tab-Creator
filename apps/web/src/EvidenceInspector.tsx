import {pitch,seconds} from './types';
import type {Project} from './types';
import './EvidenceInspector.css';

type Evidence={alignment:'matched'|'unmatched'|'not_assessed';observation_ids:string[];proposal_ids:string[];fusion_event_id:string|null;technique_event_id:string|null};
type Model={schema:'performance-model.v1';project_id:string;project_revision:number;selected_track:number;analysis_id:string;
  notes:{event_id:string;evidence_root:string;draft:{base_midi:number;string:number;fret:number;locked_fields:string[]}}[];
  evidence:Record<string,Evidence>;shared_observation_ids:string[]};
export type PerformanceView={status:'available'|'stale'|'revision_changed'|'incompatible';model:Model|null};
type AnalysisView={id:string;project_id:string;input_revision:number;stale:boolean;performance_view?:PerformanceView;
  matches:{event_id:string;midi:number;onset_us:number;offset_us:number}[];proposals:{id:string;status:string}[]};

export function EvidenceInspector({project,selectedEventId,analysis,onSeek}:{project:Project;selectedEventId:string|null;
  analysis:AnalysisView;onSeek:(time:number,eventId?:string)=>void}){
  const view=analysis.performance_view,model=view?.model;
  const current=analysis.project_id===project.id&&!analysis.stale&&analysis.input_revision===project.revision
    &&view?.status==='available'&&model?.schema==='performance-model.v1'
    &&model.project_id===project.id&&model.project_revision===project.revision
    &&model.analysis_id===analysis.id&&model.selected_track===project.selected_track;
  const note=current?model?.notes.find(n=>n.event_id===selectedEventId):undefined;
  const evidence=note?model?.evidence[note.evidence_root]:undefined;
  const match=evidence?.alignment==='matched'?analysis.matches.find(m=>m.event_id===note?.evidence_root):undefined;
  const shared=!!evidence?.observation_ids.some(id=>model?.shared_observation_ids.includes(id));
  const pending=analysis.proposals.filter(p=>p.status==='pending'&&evidence?.proposal_ids.includes(p.id)).length;
  return <section className="evidenceInspector" aria-label="Свидетельства выбранной ноты">
    <h4>Что известно об этой ноте</h4>
    {!current?<p role="status">{view?.status==='incompatible'?'Свидетельства в этом анализе не удалось связать. Обычная проверка доступна.':'Для сопоставления с текущей партитурой повторите анализ.'}</p>:
    !note||!evidence?<p role="status">Выберите ноту текущей партии в табулатуре.</p>:<>
      <strong>Черновик: {pitch(note.draft.base_midi)} · {note.draft.string} струна · {note.draft.fret===0?'открытая':note.draft.fret+' лад'}</strong>
      {!!note.draft.locked_fields.length&&<small>У ноты есть закреплённые поля. Инспектор их не изменяет.</small>}
      {note.event_id!==note.evidence_root&&<small>Продолжение лиги: показаны свидетельства общей атаки, не отдельного звука.</small>}
      {match?<><p>Сопоставленная высота: {pitch(Math.round(match.midi))} (MIDI {match.midi.toFixed(2)}). Начало в записи: {seconds(match.onset_us)} с.</p>
        {shared&&<p className="analysisWarning">Это наблюдение связано с несколькими нотами. Однозначное соответствие не установлено.</p>}
        <button type="button" className="secondary" onClick={()=>onSeek(match.onset_us/1e6,note.event_id)}>К сопоставленному звуку</button></>:
        <p>{evidence.alignment==='unmatched'?'Надёжного соответствия не найдено. Это не доказательство тишины.':'Нота не оценена этим анализом.'}</p>}
      <small>Предложения в списке проверки: {pending} ожидают решения из {evidence.proposal_ids.length}.</small>
      <small>Видео: {evidence.fusion_event_id?'есть результат сопоставления; контакт пальца не установлен':'нет связанных данных'}. Техника: {evidence.technique_event_id?'есть измерение-кандидат':'нет связанного измерения'}.</small>
      <small>Сопоставление не доказывает правильность ноты или конкретную струну. Исправления — только через обычную проверку.</small>
    </>}
  </section>;
}
