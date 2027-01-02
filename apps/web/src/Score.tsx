import { useEffect, useRef, useState } from 'react';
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
  const [comments,setComments]=useState<{bar:number;text:string;address:string}[]>([]);
  const element=useRef<HTMLDivElement>(null), api=useRef<TabApi|null>(null);
  const callbacks=useRef({onNote,onApi,onError}); callbacks.current={onNote,onApi,onError};
  useEffect(()=>{
    const instance=new alphaTab.AlphaTabApi(element.current!, {
      core:{fontDirectory:'/alphatab/font/', useWorkers:false, enableLazyLoading:false},
      display:{padding:[16,16],scale:0.85, staveProfile:alphaTab.StaveProfile.Tab, layoutMode:alphaTab.LayoutMode.Page},
      notation:showRhythm?{rhythmMode:alphaTab.TabRhythmMode.ShowWithBars}:undefined,
      player:{enablePlayer:true, soundFont:'/alphatab/soundfont/sonivox.sf2', scrollMode:alphaTab.ScrollMode.Off},
    });
    // Keep the workspace focused on the music. Do not change score metadata.
    const {ScoreTitle,ScoreSubTitle,ScoreArtist,ScoreAlbum,ScoreWords,ScoreMusic,
      ScoreWordsAndMusic,ScoreCopyright,TrackNames,EffectText}=alphaTab.NotationElement;
    for(const field of [ScoreTitle,ScoreSubTitle,ScoreArtist,ScoreAlbum,ScoreWords,ScoreMusic,
      ScoreWordsAndMusic,ScoreCopyright,TrackNames,EffectText]){
      instance.settings.notation.elements.set(field,false);
    }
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
      // Free text in adjacent beats overlaps in a split pane. Keep every
      // annotation accessible by measure and link it back to the original note.
      const labels:typeof comments=[];
      for(const staff of score.tracks[track]?.staves??[]){
        for(const bar of staff.bars)for(const voice of bar.voices)for(const beat of voice.beats){
          if(beat.text)labels.push({bar:bar.index+1,text:beat.text,
            address:beat.notes.length?[track,staff.index,bar.index,voice.index,beat.index,0].join('/'):''});
        }
      }
      setComments(labels);
      api.current.renderScore(score,[track]);
    }
    catch(error){callbacks.current.onError(String(error));}
  },[scoreJson,track,showRhythm]);
  return <>
    <div className="notation" ref={element} aria-label="Табулатура alphaTab"/>
    {comments.length>0&&<details className="scoreComments">
      <summary>Пометки к тактам ({comments.length})</summary>
      {comments.map(({bar,text,address},index)=><button key={index} disabled={!address}
        onClick={()=>callbacks.current.onNote(address)}><b>Такт {bar}</b> {text}</button>)}
    </details>}
  </>;
}
