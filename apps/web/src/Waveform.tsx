import { useEffect, useRef, useState } from 'react';
import type { Asset, Project } from './types';
import type {ReviewExcerpt} from './ReviewExcerpt';

const clamp=(n:number,min:number,max:number)=>Math.min(max,Math.max(min,n));
const ZOOMS=[1,2,4,8,16,32];

export function Waveform({asset,picture,project,time,reviewExcerpt,onSeek,onRange}: {asset:Asset|undefined;picture?:Asset;project:Project;time:number;reviewExcerpt?:ReviewExcerpt|null;
  onSeek:(time:number)=>void;onRange:(start:number,end:number)=>void}) {
  const canvas=useRef<HTMLCanvasElement>(null);
  const start=useRef<{time:number;x:number;pointer:number}|null>(null);
  const [zoom,setZoom]=useState(1),[center,setCenter]=useState(0);
  const timeline=asset??picture;
  const duration=Math.max(0.001,timeline?timeline.duration_us*timeline.scale/1e6:Math.max(project.range.end_us/1e6,20));
  const offset=timeline?timeline.offset_us/1e6:0;
  const span=duration/zoom, left=clamp(center-span/2,offset,offset+duration-span);
  const right=left+span, minTime=Math.max(0,offset), maxTime=Math.max(minTime,offset+duration);
  const seekable=(target:number)=>clamp(Math.round(target*1e6)/1e6,minTime,maxTime);
  const current=seekable(time);
  const recenter=()=>setCenter(current);
  const changeZoom=(factor:number)=>{setCenter(current);setZoom(factor);start.current=null;};
  const pan=(direction:number)=>{setCenter(clamp(left+span/2+direction*span/2,offset+span/2,offset+duration-span/2));start.current=null;};
  useEffect(()=>{
    const draw=()=>{
      const el=canvas.current;if(!el)return;const w=el.clientWidth,h=el.clientHeight;
      if(w<=0||h<=0)return;
      const dpr=window.devicePixelRatio||1;el.width=w*dpr;el.height=h*dpr;
      const ctx=el.getContext('2d');if(!ctx)return;ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);
      const toX=(t:number)=>(t-left)/span*w;
      ctx.fillStyle='#19191D';ctx.fillRect(0,0,w,h);
      ctx.strokeStyle='#39393E';ctx.lineWidth=1;
      const ticks=Math.max(2,Math.min(10,Math.floor(w/85)));
      for(let i=0;i<=ticks;i++){
        const x=i*w/ticks;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke();
        if(i<ticks){ctx.fillStyle='#C2C2C9';ctx.font='12px "JetBrains Mono Variable", monospace';ctx.fillText(`${(left+i*span/ticks).toFixed(span<2?3:span<10?2:1)}s`,x+5,14);}
      }
      const channels=Math.max(1,asset?.channels||1);
      if(asset?.peaks.length&&asset.peak_step_us>0&&asset.scale>0){
        const peakStart=offset+(asset.audio_start_us||0)*asset.scale/1e6;
        const peakStep=asset.peak_step_us*asset.scale/1e6;
        const first=Math.max(0,Math.ceil((left-peakStart)/peakStep));
        const last=Math.min(asset.peaks.length-1,Math.floor((right-peakStart)/peakStep));
        for(let c=0;c<channels;c++){
          const middle=25+(h-28)*(c+.5)/channels, amplitude=Math.max(0,h-32)/channels/2;
          ctx.strokeStyle=c===0?'#F4F2EE':'#C6C4BF';ctx.lineWidth=Math.max(1,Math.min(4,w*peakStep/span));
          ctx.beginPath();
          for(let i=first;i<=last;i++){
            const x=toX(peakStart+i*peakStep),peak=(asset.peaks[i][c]||0)*amplitude;
            ctx.moveTo(x,middle-peak);ctx.lineTo(x,middle+peak);
          }
          ctx.stroke();
        }
      }else{ctx.fillStyle='#C2C2C9';ctx.font='13px sans-serif';ctx.fillText(picture&&!asset?'В видео нет звуковой дорожки':'Добавь запись, чтобы увидеть волну',16,h/2,w-32);}
      const x0=toX(project.range.start_us/1e6),x1=toX(project.range.end_us/1e6);
      if(x1>=0&&x0<=w){
        const a=clamp(x0,0,w),b=clamp(x1,0,w);
        ctx.fillStyle='#D2604B30';ctx.fillRect(a,20,b-a,h-20);ctx.strokeStyle='#D2604BAA';ctx.strokeRect(a,20,b-a,h-20);
      }
      if(reviewExcerpt&&reviewExcerpt.endUs/1e6>=left&&reviewExcerpt.startUs/1e6<=right){
        const a=clamp(toX(reviewExcerpt.startUs/1e6),0,w),b=clamp(toX(reviewExcerpt.endUs/1e6),0,w);
        ctx.fillStyle='#64c8bd29';ctx.fillRect(a,20,b-a,h-20);
        ctx.strokeStyle='#64c8bd';ctx.strokeRect(a,20,b-a,h-20);
      }
      if(asset){
        project.anchors.forEach((anchor,i)=>{
          const ax=toX(anchor.time_us/1e6);
          if(ax<0||ax>w)return;
          ctx.save();ctx.strokeStyle='#64c8bd';ctx.fillStyle='#64c8bd';ctx.lineWidth=1.5;ctx.setLineDash([4,3]);
          ctx.beginPath();ctx.moveTo(ax,19);ctx.lineTo(ax,h);ctx.stroke();ctx.setLineDash([]);
          ctx.font='bold 11px monospace';ctx.fillText(String(i+1),Math.max(2,Math.min(w-16,ax+3)),25);ctx.restore();
        });
      }
      const x=toX(time);
      if(x>=0&&x<=w){ctx.fillStyle='#FF927D';ctx.fillRect(x-1,0,2,h);}
    };
    draw();const observer=new ResizeObserver(draw);if(canvas.current)observer.observe(canvas.current);return()=>observer.disconnect();
  },[asset,picture,project.range,project.anchors,time,span,left,right,offset,reviewExcerpt]);
  const pointerTime=(e:React.PointerEvent)=>{
    const r=e.currentTarget.getBoundingClientRect();
    return seekable(left+clamp((e.clientX-r.left)/Math.max(1,r.width),0,1)*span);
  };
  const nudge=(delta:number)=>{const next=seekable(current+delta);onSeek(next);if(next<left||next>right)setCenter(next);};
  return <div className="waveWorkspace">
    <div className="waveControls" role="group" aria-label="Точная навигация по записи">
      <label>Масштаб волны <select aria-label="Масштаб волны" value={zoom} onChange={e=>changeZoom(Number(e.target.value))}>{ZOOMS.map(z=><option key={z} value={z}>{z}×</option>)}</select></label>
      <button type="button" disabled={zoom===1||left<=offset+1e-9} onClick={()=>pan(-1)} aria-label="Сдвинуть вид влево">‹</button>
      <button type="button" disabled={zoom===1||right>=offset+duration-1e-9} onClick={()=>pan(1)} aria-label="Сдвинуть вид вправо">›</button>
      <button type="button" disabled={zoom===1} onClick={recenter}>К курсору</button>
      <span className="waveWindow" aria-label="Видимый интервал">{left.toFixed(3)}–{right.toFixed(3)} с</span>
    </div>
    <canvas ref={canvas} className="waveform" aria-label="Звуковая волна: клик — переход, протяжка — участок" role="slider"
      aria-valuemin={minTime} aria-valuemax={maxTime} aria-valuenow={current} aria-valuetext={`${time.toFixed(3)} с`} tabIndex={0}
      onKeyDown={e=>{
        if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
          e.preventDefault();nudge((e.key==='ArrowRight'?1:-1)*(e.shiftKey?0.1:0.01));
        }else if(e.key==='Home'||e.key==='End'){
          e.preventDefault();const next=e.key==='Home'?minTime:maxTime;onSeek(next);setCenter(next);
        }
      }}
      onPointerDown={e=>{if(!e.isPrimary||e.button!==0)return;start.current={time:pointerTime(e),x:e.clientX,pointer:e.pointerId};e.currentTarget.setPointerCapture(e.pointerId);}}
      onPointerCancel={()=>{start.current=null;}}
      onLostPointerCapture={()=>{start.current=null;}}
      onPointerUp={e=>{
        const a=start.current;if(!a||a.pointer!==e.pointerId)return;start.current=null;
        const b=pointerTime(e);
        // Gesture intent is measured in pixels, independent of waveform zoom.
        // Require a nonempty interval at the server's microsecond precision.
        if(Math.abs(a.x-e.clientX)>6&&Math.round(a.time*1e6)!==Math.round(b*1e6))onRange(Math.min(a.time,b),Math.max(a.time,b));
        else onSeek(b);
      }}/>
    <div className="wavePrecision" role="group" aria-label="Сдвиг курсора">
      <button type="button" disabled={current<=minTime} onClick={()=>nudge(-.1)}>−100 мс</button>
      <button type="button" disabled={current<=minTime} onClick={()=>nudge(-.01)}>−10 мс</button>
      <button type="button" disabled={current>=maxTime} onClick={()=>nudge(.01)}>+10 мс</button>
      <button type="button" disabled={current>=maxTime} onClick={()=>nudge(.1)}>+100 мс</button>
      <small>← → 10 мс · Shift + ← → 100 мс</small>
    </div>
  </div>;
}
