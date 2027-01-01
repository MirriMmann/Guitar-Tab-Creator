import type {Asset} from './types';

export type ReviewExcerpt={startUs:number;endUs:number};
export type ReviewPlayback=ReviewExcerpt&{
  key:string;projectId:string;assetId:string;repeat:boolean;eventId?:string;
};

export function reviewExcerpt(asset:Asset,timeUs:number,endUs:number|undefined,analysis:ReviewExcerpt,maxUs=1_500_000):ReviewExcerpt|null{
  const start=Math.ceil(Math.max(0,analysis.startUs,asset.offset_us+(asset.audio_start_us||0)*asset.scale));
  const end=Math.floor(Math.min(analysis.endUs,asset.offset_us+asset.duration_us*asset.scale));
  if(!Number.isFinite(timeUs)||timeUs<start||timeUs>=end)return null;
  const noteEnd=Number.isFinite(endUs)?endUs!:timeUs;
  const from=Math.max(start,timeUs-250_000);
  const to=Math.min(end,timeUs+maxUs,Math.max(timeUs+350_000,noteEnd+150_000));
  return to-from>=50_000?{startUs:from,endUs:to}:null;
}

export function frameAt(asset:Asset,timeUs:number):number|undefined{
  const sourceUs=Math.round((timeUs-asset.offset_us)/asset.scale);
  if(sourceUs<0||sourceUs>=asset.duration_us)return;
  return asset.frames_us.findLast(pts=>pts<=sourceUs);
}
