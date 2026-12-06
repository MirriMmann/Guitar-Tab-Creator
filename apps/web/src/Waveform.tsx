import { useEffect, useRef } from 'react';
import type { Asset, Project } from './types';

export function Waveform({asset,project,time,onSeek,onRange}: {asset:Asset|undefined;project:Project;time:number;
  onSeek:(time:number)=>void;onRange:(start:number,end:number)=>void}) {
  const canvas=useRef<HTMLCanvasElement>(null), start=useRef<number|null>(null);
  const duration=asset?asset.duration_us*asset.scale/1e6:Math.max(project.range.end_us/1e6,20);
  const offset=asset?asset.offset_us/1e6:0;
  useEffect(()=>{
    const draw=()=>{
      const el=canvas.current;if(!el)return;const w=el.clientWidth,h=el.clientHeight;
      const dpr=window.devicePixelRatio||1;el.width=w*dpr;el.height=h*dpr;
      const ctx=el.getContext('2d')!;ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);
      ctx.fillStyle='#111a23';ctx.fillRect(0,0,w,h);
      ctx.strokeStyle='#263440';ctx.lineWidth=1;
      for(let i=0;i<=10;i++){const x=i*w/10;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke();ctx.fillStyle='#6c7c89';ctx.font='10px monospace';ctx.fillText(`${(offset+i*duration/10).toFixed(1)}s`,x+5,14);}
      const channels=Math.max(1,asset?.channels||1);
      if(asset?.peaks.length) {
        for(let c=0;c<channels;c++){
          const middle=25+(h-28)*(c+.5)/channels, amplitude=(h-32)/channels/2;
          ctx.strokeStyle=c===0?'#b7cbb8':'#799b9e';ctx.lineWidth=Math.max(1,w/asset.peaks.length);
          ctx.beginPath();asset.peaks.forEach((p,i)=>{
            const x=(i*asset.peak_step_us*asset.scale+(asset.audio_start_us||0)*asset.scale)/1e6/duration*w;
            const peak=(p[c]||0)*amplitude;ctx.moveTo(x,middle-peak);ctx.lineTo(x,middle+peak);
          });ctx.stroke();
        }
      } else {ctx.fillStyle='#6c7c89';ctx.font='13px sans-serif';ctx.fillText('Добавьте видео или аудио, чтобы увидеть волну',20,h/2);}
      const x0=(project.range.start_us/1e6-offset)/duration*w,x1=(project.range.end_us/1e6-offset)/duration*w;
      ctx.fillStyle='#dca15c20';ctx.fillRect(x0,20,x1-x0,h-20);ctx.strokeStyle='#dca15c80';ctx.strokeRect(x0,20,x1-x0,h-20);
      const x=(time-offset)/duration*w;ctx.fillStyle='#f5bc72';ctx.fillRect(x-1,0,2,h);
    };
    draw();const observer=new ResizeObserver(draw);if(canvas.current)observer.observe(canvas.current);return()=>observer.disconnect();
  },[asset,project.range,time,duration,offset]);
  const pointerTime=(e:React.PointerEvent)=>{const r=e.currentTarget.getBoundingClientRect();return Math.max(0,offset+(e.clientX-r.left)/r.width*duration);};
  return <canvas ref={canvas} className="waveform" aria-label="Звуковая волна: клик — переход, протяжка — участок" role="slider"
    aria-valuemin={0} aria-valuemax={duration} aria-valuenow={time} tabIndex={0}
    onKeyDown={e=>{if(e.key==='ArrowRight')onSeek(time+.1);if(e.key==='ArrowLeft')onSeek(Math.max(0,time-.1));}}
    onPointerDown={e=>{start.current=pointerTime(e);e.currentTarget.setPointerCapture(e.pointerId);}}
    onPointerUp={e=>{const a=start.current,b=pointerTime(e);start.current=null;if(a===null)return;if(Math.abs(a-b)>.12)onRange(Math.min(a,b),Math.max(a,b));else onSeek(b);}}/>;
}
