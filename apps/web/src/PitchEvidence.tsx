import {pitch} from './types';
import './PitchEvidence.css';

export type PitchChoice={string:number;fret:number;midi:number;requires_pitch_confirmation?:boolean;confirm_pitch?:boolean};
export type PitchHypothesis={midi:number|null;primary?:boolean;yin_coverage?:number;harmonic_peak_coverage?:number;manual_supported:boolean;fingerings:(PitchChoice&{physical_fret:number;open_string:boolean;blocked_reasons:string[]})[]};
export const fingeringText=(c:Pick<PitchChoice,"string"|"fret">)=>`${c.string} струна · ${c.fret===0?'открытая':`${c.fret} лад`}`;

export function PitchEvidence({hypotheses,locked}:{hypotheses:PitchHypothesis[];locked:boolean}){
  return <div className="pitchEvidence">
    {locked&&<p className="analysisWarning">Часть вариантов запрещена закреплёнными полями. Проверьте закрепления во вкладке «Ноты» и повторите анализ. Они не снимаются автоматически.</p>}
    <details><summary>Кандидаты высоты и ограничения</summary>
      <p>Основной тон и сильный обертон могут различаться на октаву. Эти признаки получены из одного звука; доля кадров не является вероятностью правильности. Струну по аудио подтвердить нельзя.</p>
      {hypotheses.map(h=><section key={h.midi??'unknown'} className="pitchHypothesis">
        <strong>{h.midi===null?'Неизвестно — оставить без правки':`${pitch(h.midi)} · MIDI ${h.midi}${h.primary?' · траектория звука':''}`}</strong>
        {h.midi!==null&&<><small>Периодический кандидат: {Math.round((h.yin_coverage??0)*100)}% кадров с распознанной высотой; максимум гармонической оценки: {Math.round((h.harmonic_peak_coverage??0)*100)}% этих кадров.</small>
          {!h.manual_supported&&!h.primary&&<small>Недостаточно устойчивых признаков для принятия из аудиопредложения.</small>}
          {!h.fingerings.length&&<p>Вне диапазона инструмента с текущими строем, каподастром и числом ладов.</p>}
          <ul>{h.fingerings.map(c=><li key={`${c.string}-${c.fret}`}>{fingeringText(c)}{c.physical_fret!==c.fret?` (физический лад ${c.physical_fret})`:''}{c.blocked_reasons.length?` — ${c.blocked_reasons.join('; ')}`:' — физически возможна'}</li>)}</ul>
        </>}
      </section>)}
    </details>
  </div>;
}
