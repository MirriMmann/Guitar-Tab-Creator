import {Children,useEffect,useRef,useState} from 'react';
import type {CSSProperties,ReactNode} from 'react';

const storageKey='workspace.panelWidth',minimum=320,defaultWidth=440;
function savedWidth(){try{const n=Number(localStorage.getItem(storageKey));return Number.isFinite(n)&&n>=minimum?Math.min(720,n):defaultWidth;}catch{return defaultWidth;}}

export function Workspace({children,tools}:{children:ReactNode;tools:ReactNode}){
  const root=useRef<HTMLElement>(null),drag=useRef<{id:number;x:number;width:number}|null>(null);
  const [preferred,setPreferred]=useState(savedWidth),[available,setAvailable]=useState(0),[panelHeight,setPanelHeight]=useState(0);
  useEffect(()=>{
    const el=root.current;if(!el)return;let frame=0;
    const measure=()=>{frame=0;const rect=el.getBoundingClientRect(),style=getComputedStyle(el);
      const stage=el.querySelector('.leftColumn');
      const top=Math.max(16,stage?.getBoundingClientRect().top??rect.top+parseFloat(style.paddingTop));
      const bottom=Math.min(window.innerHeight-16,rect.bottom-parseFloat(style.paddingBottom));
      setPanelHeight(Math.max(120,Math.floor(bottom-top)));
    };
    const schedule=()=>{if(!frame)frame=requestAnimationFrame(measure);};
    const observer=new ResizeObserver(entries=>{const entry=entries.find(item=>item.target===el);if(entry){
      const rail=parseFloat(getComputedStyle(el).getPropertyValue('--rail'))||0;
      setAvailable(entry.contentRect.width-rail);
    }schedule();});
    observer.observe(el);observer.observe(document.body);
    const tools=el.querySelector('.tabs');
    if(tools)observer.observe(tools);window.addEventListener('scroll',schedule,{passive:true});window.addEventListener('resize',schedule);schedule();
    return()=>{observer.disconnect();window.removeEventListener('scroll',schedule);window.removeEventListener('resize',schedule);cancelAnimationFrame(frame);};
  },[]);
  useEffect(()=>{try{localStorage.setItem(storageKey,String(preferred));}catch{/* View preferences are optional. */}},[preferred]);
  const maximum=Math.max(minimum,Math.min(720,Math.floor(available-428)));
  const width=Math.min(maximum,Math.max(minimum,preferred));
  const resize=(next:number)=>setPreferred(Math.max(minimum,Math.min(maximum,next)));
  const columns=Children.toArray(children);
  return <main ref={root} className="workspace" style={{'--panel-width':`${width}px`,'--panel-height':panelHeight?`${panelHeight}px`:undefined} as CSSProperties}>
    {tools}
    {columns[0]}
    <div className="panelResize" role="separator" aria-label="Ширина правой панели" aria-orientation="vertical" aria-valuemin={minimum} aria-valuemax={maximum} aria-valuenow={width} aria-valuetext={`${width} пикселей`} aria-controls="review-panel" tabIndex={0}
      title="Перетащите границу. ← → — ширина, Enter — стандартная ширина."
      onPointerDown={e=>{if(e.button!==0)return;e.preventDefault();e.currentTarget.focus();drag.current={id:e.pointerId,x:e.clientX,width};e.currentTarget.setPointerCapture(e.pointerId);}}
      onPointerMove={e=>{const start=drag.current;if(start?.id===e.pointerId)resize(start.width+start.x-e.clientX);}}
      onPointerUp={e=>{drag.current=null;if(e.currentTarget.hasPointerCapture(e.pointerId))e.currentTarget.releasePointerCapture(e.pointerId);}}
      onPointerCancel={()=>{drag.current=null;}} onLostPointerCapture={()=>{drag.current=null;}}
      onDoubleClick={()=>resize(defaultWidth)}
      onKeyDown={e=>{const step=e.shiftKey?40:16;const next=({ArrowLeft:width+step,ArrowRight:width-step,Home:minimum,End:maximum,Enter:defaultWidth} as Record<string,number>)[e.key];if(next!==undefined){e.preventDefault();e.stopPropagation();resize(next);}}}><span/></div>
    {columns[1]}
  </main>;
}
