export type RecognitionModels = {
  audio?:{status:string;reason?:string;cache_hit?:boolean}|null;
  hand?:{status:string;reason?:string;cache_hit?:boolean;summary?:{visible_frames:number;frames:number}}|null;
};
export type Meter = "4/4" | "3/4" | "6/8";
export type Rational = { num: number; den: number };
export type Event = {
  source_address?: string;
  id: string; address: string; track: number; bar: number; voice: number; beat_index: number;
  beat_position: Rational; duration_beats: Rational; duration: number; dots: number;
  string: number; fret: number; base_midi: number; sounding_midi: number;
  onset_us: number; offset_us: number; locked_fields: string[];
  bend_points: { position: number; cents: number }[]; slide_out: number;
  slide_target: string | null; tie: boolean; hammer: boolean; vibrato: number; palm_mute: boolean;
};
export type Track = { index: number; name: string; tuning: number[]; capo: number; editable: boolean; string_count:number };
export type Asset = {
  draft_original_recording?:boolean;
  id: string; name: string; status: string; has_video: boolean; has_audio: boolean;
  width: number; height: number; nominal_rate: string; channels: number; duration_us: number;
  offset_us: number; scale: number; audio_start_us: number; frames_us: number[];
  peaks: number[][]; peak_step_us: number;
};
export type Project = {
  recording_publication?:{id:string;version:string;source_sha256:string;gp_sha256:string};
  draft_evidence?:{schema:string;provisional:boolean;audio_sha256:string;gp_sha256:string;ledger_sha256:string};
  rhythm_grids?:Record<string,{bpm:number;origin_us:number;meter?:Meter;pickup_eighths?:number;beat_times:{beat:Rational;time_us:number}[]}>;
  id: string; name: string; revision: number; can_undo: boolean; can_redo: boolean;
  selected_track: number; fret_count: number; events: Event[]; original_events: Event[];
  score: { title: string; score_json: string; tracks: Track[]; tempo: {beat: number; bpm: number}[];
    diagnostics: { track: number; bar: number; message: string }[]; bar_count: number };
  assets: Asset[]; anchors: {beat: Rational; time_us: number}[];
  range: {start_us: number; end_us: number};
  range_auto?: boolean;
  vision?: {calibrations: import('./NeckGeometry').Calibration[];hand_ranges?:import('./HandRanges').HandRange[]};
};
export type Job = { id: string; status: string; stage: string; message: string; kind?:string; asset_id?:string;project_id?:string;project_revision?:number;tracking_id?:string;tracking_asset_id?:string;cache_hit?:boolean;analysis_id?:string;completed_units?:number;total_units?:number|null };

export type ResearchPreview={preview_id:string;status:string;observations:number;retained:number;excluded:number;subdivision:number;recognizer:string;provisional:boolean;write_authority:boolean};
export type DraftReceipt={preview_id:string;status:string;project_id?:string};
export type OriginalMediaStatus={status:string;asset_id?:string};

export const API = '/api/v1';
export async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API}${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({detail: response.statusText}));
    const detail = typeof body.detail === 'string' ? body.detail : 'Проверьте введённые значения';
    const error = new Error(detail) as Error & {status: number};
    error.status = response.status;
    throw error;
  }
  return response.json();
}
export const jsonPost = (body: unknown): RequestInit => ({method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
export const assetUrl = (p: Project, a: Asset, kind: string) => `${API}/projects/${p.id}/assets/${a.id}/file/${kind}`;
export const value = (r: Rational) => r.num / r.den;
export const seconds = (us: number) => (us / 1e6).toFixed(3);
export const pitch = (midi: number) => `${['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'][((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;

type ScoreClock = Pick<Project, "anchors"> & {score: Pick<Project["score"], "tempo">};

export function beatTime(beat: number, p: ScoreClock): number {
  const scoreTime = (b: number) => {
    let time = 0, previous = 0, bpm = p.score.tempo[0]?.bpm || 120;
    for (const t of p.score.tempo) {
      if (t.beat > b) break;
      time += (t.beat - previous) * 60 / bpm;
      previous = t.beat; bpm = t.bpm;
    }
    return time + (b - previous) * 60 / bpm;
  };
  const anchors = p.anchors;
  if (!anchors.length) return scoreTime(beat);
  if (anchors.length === 1) return anchors[0].time_us/1e6 + scoreTime(beat) - scoreTime(value(anchors[0].beat));
  let left=anchors[0], right=anchors[1];
  for (let i=1;i<anchors.length;i++) { left=anchors[i-1]; right=anchors[i]; if (beat<=value(right.beat)) break; }
  return (left.time_us + (beat-value(left.beat))*(right.time_us-left.time_us)/(value(right.beat)-value(left.beat)))/1e6;
}
export function timeBeat(time: number, p: ScoreClock): number {
  let lo=-100, hi=100000;
  for(let i=0;i<45;i++){const mid=(lo+hi)/2;if(beatTime(mid,p)<time)lo=mid;else hi=mid;}
  return (lo+hi)/2;
}
