import {useState} from 'react';
type Measurement={curve:{time_us:number;cents:number}[];depth_cents:number|null;frequency_hz:number|null;beginning_cents:number;ending_cents:number};
export type TechniqueProposal={measurement:Measurement;technique:string;technique_choices:{id:string;label:string;curve_max_error_cents?:number;rounding_error_cents?:number}[]};
export function TechniqueCandidate({proposal:p,disabled,onReview}:{proposal:TechniqueProposal;disabled:boolean;onReview:(decision:string,choice?:string)=>Promise<void>}){
  const [choice,setChoice]=useState('');
  const labels:Record<string,string>={bend:'Кандидат бенда',bend_release:'Кандидат бенда с возвратом',slide:'Кандидат слайда',vibrato:'Кандидат вибрато'};
  const c=p.measurement.curve,first=c[0].time_us,last=c.at(-1)!.time_us,lo=Math.min(0,...c.map(v=>v.cents))-20,hi=Math.max(50,...c.map(v=>v.cents))+20;
  return <div className="techniqueCandidate"><h4>{labels[p.technique]||p.technique}</h4>
    <svg className="techniqueCurve" viewBox="0 0 300 110" role="img" aria-label="Измеренная кривая высоты"><polyline points={c.map(v=>`${20+(v.time_us-first)/Math.max(1,last-first)*275},${95-(v.cents-lo)/(hi-lo)*80}`).join(' ')}/><text x="3" y="10">{hi.toFixed(0)} ц</text><text x="3" y="108">{lo.toFixed(0)} ц</text></svg>
    <p>{p.measurement.depth_cents!==null&&`Глубина ${p.measurement.depth_cents.toFixed(1)} центов. `}{p.measurement.frequency_hz!==null&&`Частота ${p.measurement.frequency_hz.toFixed(2)} Гц. `}Полная измеренная кривая сохраняется в проекте. Нотное обозначение GP — отдельное упрощение.</p>
    <label>Представление техники<select aria-label="Представление техники" disabled={disabled} value={choice} onChange={e=>setChoice(e.target.value)}><option value="">Выберите действие</option>{p.technique_choices.map(a=><option key={a.id} value={a.id}>{a.label}</option>)}</select></label>
    <button className="primary" disabled={disabled||!choice} onClick={()=>void onReview('accept',choice)}>Подтвердить технику</button>
  </div>;
}
