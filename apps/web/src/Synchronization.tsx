import {pitch,seconds} from './types';
import './Synchronization.css';

export type SyncDiagnostics={
  first_attack:{onset_us:number;offset_us:number;midi:number}|null;
  quiet_intervals:{start_us:number;end_us:number}[];quiet_duration_us:number;
  requested_mode:string;effective_mode:string;fallback_reason:string;provisional_clock_offset_us:number;
  tempo:{gp_bpm:number|null;recording_bpm:number|null;duration_ratio:number;usable:boolean;residual_p90_us:number;pairs:number}|null;
  gp_rhythm_diagnostics:{message:string}[];
  manual_timing_events:number;
};

export function Synchronization({data:s,onSeek}:{data:SyncDiagnostics;onSeek:(time:number)=>void}){
  const mode=(m:string)=>m==='order'?'порядок нот':'ритм и порядок';
  return <section className="syncDiagnostics" aria-label="Диагностика синхронизации">
    <strong>Синхронизация с записью</strong>
    {s.first_attack?<button className="secondary full" onClick={()=>onSeek(s.first_attack!.onset_us/1e6)}>Первая распознанная атака: {seconds(s.first_attack.onset_us)} с · {pitch(Math.round(s.first_attack.midi))} ↗</button>:<p>Устойчивая атака на выбранном участке не определена.</p>}
    <small>Использован {mode(s.effective_mode)}{s.requested_mode!==s.effective_mode?` (выбран: ${mode(s.requested_mode)})`:''}.</small>
    {s.fallback_reason&&<p className="analysisWarning" role="status">{s.fallback_reason}</p>}
    {s.provisional_clock_offset_us!==0&&<p>Для сопоставления учтён предварительный сдвиг начала {seconds(s.provisional_clock_offset_us)} с. Якорь ещё не сохранён; проверьте первую ноту.</p>}
    {s.manual_timing_events>0&&<small>Сохранены ручные метки {s.manual_timing_events} нот. Они имеют приоритет над общим якорем и не сдвигаются.</small>}
    {s.tempo&&<small>{s.tempo.recording_bpm!==null?`Темп GP: ${s.tempo.gp_bpm}; по совпадениям примерно ${s.tempo.recording_bpm} BPM. Это оценка, паузы и ошибки длительностей могут её исказить. Темп GP не изменён.`:'Оценка одного темпа неустойчива: проверьте паузы и добавьте ручные якоря.'}</small>}
    <details><summary>Тихие интервалы: {s.quiet_intervals.length} · {seconds(s.quiet_duration_us)} с</summary><p>По уровню звука, а не по отсутствию распознанной ноты. В фонограмме это не определение пауз гитары. Время записи сохранено.</p><div className="quietIntervals">{s.quiet_intervals.map(q=><button key={q.start_us} className="secondary full" onClick={()=>onSeek(q.start_us/1e6)}>{seconds(q.start_us)}–{seconds(q.end_us)} с ↗</button>)}</div></details>
    {!!s.gp_rhythm_diagnostics.length&&<details><summary>Ритм GP требует проверки</summary>{s.gp_rhythm_diagnostics.map((d,i)=><p key={i}>{d.message}</p>)}<small>Якорь и метки записи не исправляют длительности и размеры тактов. Восстановление ритма выполняется отдельно.</small></details>}
  </section>;
}
