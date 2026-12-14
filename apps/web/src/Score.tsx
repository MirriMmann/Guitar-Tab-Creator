import { useEffect, useRef } from 'react';
import * as alphaTab from '@coderline/alphatab/core';

// Serve the unmodified worker modules together so their relative core import
// resolves to HTTP URLs rather than a bundler-generated data URL.
alphaTab.Environment.initializeMain(
  ()=>new Worker('/alphatab/alphaTab.worker.mjs',{type:'module'}),
  context=>context.audioWorklet.addModule('/alphatab/alphaTab.worklet.mjs'),
);

export type TabApi = alphaTab.AlphaTabApi;
export function Score({scoreJson, track, onNote, onApi, onError, showRhythm=false}: {
  scoreJson: string; track: number; showRhythm?: boolean; onNote: (address: string)=>void;
  onApi: (api: TabApi | null)=>void; onError: (message: string)=>void;
}) {
  const element=useRef<HTMLDivElement>(null), api=useRef<TabApi|null>(null);
  const callbacks=useRef({onNote,onApi,onError}); callbacks.current={onNote,onApi,onError};
  useEffect(()=>{
    const instance=new alphaTab.AlphaTabApi(element.current!, {
      core:{fontDirectory:'/alphatab/font/', useWorkers:false, enableLazyLoading:false},
      display:{scale:0.85, staveProfile:alphaTab.StaveProfile.Tab, layoutMode:alphaTab.LayoutMode.Page},
      notation:showRhythm?{rhythmMode:alphaTab.TabRhythmMode.ShowWithBars}:undefined,
      player:{enablePlayer:true, soundFont:'/alphatab/soundfont/sonivox.sf2', scrollMode:alphaTab.ScrollMode.Off},
    });
    api.current=instance; callbacks.current.onApi(instance);
    instance.noteMouseDown.on(note=>{
      const beat=note.beat,voice=beat.voice,bar=voice.bar,staff=bar.staff;
      callbacks.current.onNote([staff.track.index,staff.index,bar.index,voice.index,beat.index,note.index].join('/'));
    });
    instance.error.on(error=>callbacks.current.onError(error.message));
    return()=>{callbacks.current.onApi(null);instance.destroy();api.current=null;};
  },[showRhythm]);
  useEffect(()=>{
    if(!api.current)return;
    try {
      const score=alphaTab.model.JsonConverter.jsonToScore(scoreJson);
      score.tracks.forEach(t=>{t.playbackInfo.isMute=t.index!==track;t.playbackInfo.isSolo=t.index===track;});
      api.current.renderScore(score,[track]);
    }
    catch(error){callbacks.current.onError(String(error));}
  },[scoreJson,track,showRhythm]);
  return <div className="notation" ref={element} aria-label="Табулатура alphaTab"/>;
}
