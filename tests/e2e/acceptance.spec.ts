import {test,expect,type Page} from '@playwright/test';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';

// Private files are optional and never uploaded beyond the loopback test server.
const folder=resolve(process.env.TAB_REFINER_ACCEPTANCE_ARTIFACTS||'artifacts/stage6.13');
const python=resolve(process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python');
const real=process.env.TAB_REFINER_REAL_ACCEPTANCE==='1';
const execute=(args:string[])=>{
  const result=spawnSync(args[0],args.slice(1),{encoding:'utf8',windowsHide:true,env:{...process.env,PYTHONUTF8:'1'}});
  expect(result.status,result.stderr).toBe(0);return result.stdout;
};
const hash=(path:string)=>createHash('sha256').update(readFileSync(path)).digest('hex');
const get=async(page:Page,url:string)=>{
  const response=await page.request.get(url,{maxRetries:2});expect(response.ok(),await response.text()).toBeTruthy();return response.json();
};
const state=async(page:Page,id:string)=>get(page,`/api/v1/projects/${id}`);
const post=async(page:Page,url:string,data?:unknown)=>page.request.post(url,{headers:{Origin:new URL(page.url()).origin},data});
const command=async(page:Page,action:()=>Promise<unknown>)=>{
  const pending=page.waitForResponse(r=>r.url().endsWith('/commands')&&r.request().method()==='POST');
  await action();const response=await pending;expect(response.ok(),await response.text()).toBeTruthy();return response.json();
};
async function importDraft(page:Page,path:string){
  await page.goto('/');
  const pending=page.waitForResponse(r=>r.url().endsWith('/api/v1/projects')&&r.request().method()==='POST');
  await page.locator('input[type=file]').first().setInputFiles(path);
  const response=await pending;expect(response.ok(),await response.text()).toBeTruthy();
  const project=await response.json();await expect(page.locator('.noteRow').first()).toBeVisible();return project;
}
async function selectNote(page:Page,index:number){
  await page.getByRole('button',{name:'Ноты',exact:true}).click();
  const prev=page.getByRole('button',{name:'Предыдущие ноты',exact:true});
  while(await prev.count()&&await prev.isEnabled())await prev.click();
  for(let i=0;i<Math.floor(index/6);i++)await page.getByRole('button',{name:'Следующие ноты',exact:true}).click();
  await page.locator('.noteRow').nth(index%6).click();
}
async function edit(page:Page,index:number,string:number,fret:number){
  await selectNote(page,index);
  await page.getByRole('combobox',{name:'Струна',exact:true}).selectOption(String(string));
  await page.getByRole('spinbutton',{name:'Лад',exact:true}).fill(String(fret));
  return command(page,()=>page.getByRole('button',{name:'Применить правку',exact:true}).click());
}
const notation=(s:any)=>s.events.map((e:any)=>Object.fromEntries(['track','bar','voice','beat_position','duration_beats','string','fret','base_midi','tie','hammer','vibrato','palm_mute','bend_points','slide_out'].map(k=>[k,e[k]])));
const written=(s:any)=>s.events.map((e:any)=>[e.track,e.string,e.fret,e.base_midi]);
const acoustic=(s:any)=>written({events:s.events.filter((e:any)=>!e.tie_origin)});
async function download(page:Page,label:string,path:string){
  if(await page.locator('.exportMenu').getAttribute('open')===null)await page.locator('.exportMenu summary').click();
  const pending=page.waitForEvent('download');await page.getByRole('button',{name:label,exact:true}).click();
  await (await pending).saveAs(path);
  await expect(page.locator(".exportMenu")).not.toHaveAttribute("open", "");
}
async function reopenExport(page:Page,path:string){
  const response=await page.request.post('/api/v1/projects',{headers:{Origin:new URL(page.url()).origin},multipart:{file:{name:'acceptance-export.gp',mimeType:'application/octet-stream',buffer:readFileSync(path)}}});
  expect(response.ok(),await response.text()).toBeTruthy();return response.json();
}
async function backupRestore(page:Page,project:any,prefix:string){
  await page.getByRole('button',{name:'Файлы',exact:true}).click();
  const pending=page.waitForEvent('download');await page.getByRole('button',{name:'Скачать проект целиком',exact:true}).click();
  const path=resolve(folder,`${prefix}.gtrproject`);await (await pending).saveAs(path);
  const responsePromise=page.waitForResponse(r=>r.url().endsWith('/projects/restore')&&r.request().method()==='POST');
  await page.getByLabel('Резервная копия проекта',{exact:true}).setInputFiles(path);
  const response=await responsePromise;expect(response.ok(),await response.text()).toBeTruthy();
  const copy=await response.json();expect(copy.id).not.toBe(project.id);expect(copy.events).toEqual(project.events);
  expect(copy.score).toEqual(project.score);expect(copy.can_undo).toBe(true);
  expect((await state(page,project.id)).events).toEqual(project.events);
  await page.reload();await expect(page.getByRole('button',{name:'Отменить',exact:true})).toBeEnabled();
  return {copy,path};
}

test.beforeAll(()=>{
  mkdirSync(folder,{recursive:true});
  execute([process.execPath,'scripts/create-audio-fixture.mjs',resolve(folder,'two-tracks.gp')]);
  if(real)execute([python,'-m','scripts.real_acceptance_inputs',resolve(folder,'inputs.json')]);
});

test('full workflow preserves the complete untouched track and independent backup history',async({page})=>{
  const errors:string[]=[];page.on('pageerror',e=>errors.push(e.message));
  page.on('response',r=>{if(r.status()>=500)errors.push(`HTTP ${r.status()}: ${new URL(r.url()).pathname}`);});
  const project=await importDraft(page,resolve(folder,'two-tracks.gp'));
  const otherTrack=JSON.parse(project.score.score_json).tracks[1];
  const untouched=project.events.filter((e:any)=>e.track===1);
  const corrected=await edit(page,0,1,0);
  expect(JSON.parse(corrected.score.score_json).tracks[1]).toEqual(otherTrack);
  expect(corrected.events.filter((e:any)=>e.track===1)).toEqual(untouched);
  const undone=await command(page,()=>page.getByRole('button',{name:'Отменить',exact:true}).click());
  expect(undone.events).toEqual(project.events);
  await command(page,()=>page.getByRole('button',{name:'Повторить',exact:true}).click());
  await page.reload();await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('0');
  const gp=resolve(folder,'two-tracks-export.gp');await download(page,'Guitar Pro · .gp',gp);
  await download(page,'MIDI · .mid',resolve(folder,'two-tracks-export.mid'));
  const imported=await reopenExport(page,gp);expect(notation(imported)).toEqual(notation(corrected));
  expect(JSON.parse(imported.score.score_json).tracks[1]).toEqual(otherTrack);
  const {copy}=await backupRestore(page,await state(page,project.id),'two-tracks');
  const restoredUndo=await command(page,()=>page.getByRole('button',{name:'Отменить',exact:true}).click());
  expect(restoredUndo.events).toEqual(project.events);expect(restoredUndo.id).toBe(copy.id);
  await command(page,()=>page.getByRole('button',{name:'Повторить',exact:true}).click());
  expect((await state(page,project.id)).events).toEqual(corrected.events);expect(errors).toEqual([]);
});

for(let number=0;number<5;number++)test(`private recording ${number+1}: reference-assisted correction, undo, export and restore`,async({page})=>{
  test.skip(!real,'Opt in with TAB_REFINER_REAL_ACCEPTANCE=1; requires private real-test files.');
  test.setTimeout(600000);
  const input=JSON.parse(readFileSync(resolve(folder,'inputs.json'),'utf8'))[number];
  const errors:string[]=[];page.on('pageerror',e=>errors.push(e.message));
  page.on('response',r=>{if(r.status()>=500)errors.push(`HTTP ${r.status()}: ${new URL(r.url()).pathname}`);});
  const workflowStart=performance.now();
  const project=await importDraft(page,input.draft);const id=project.id;
  const mediaStart=performance.now();
  await page.locator('input[type=file]').nth(1).setInputFiles(input.video);
  await expect(page.locator('.mediaStrip')).toContainText(input.video.split(/[\\/]/).at(-1),{timeout:180000});
  await expect.poll(async()=>(await state(page,id)).assets[0]?.status,{timeout:180000}).toBe('ready');
  console.info(`${input.name}: media ready`);
  const mediaMs=performance.now()-mediaStart;
  const before=await state(page,id);expect(before.assets[0].has_video).toBe(true);
  await expect(page.locator('.saveStatus')).toContainText(`рев. ${before.revision}`);
  expect(before.assets[0].frames_us.length).toBeGreaterThan(0);
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  const analysisStart=performance.now();
  const analyze=page.waitForResponse(r=>r.url().endsWith('/analyze')&&r.request().method()==='POST');
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const started=await analyze;expect(started.ok(),await started.text()).toBeTruthy();const job=await started.json();
  await expect.poll(async()=>{
    const jobs=await get(page,`/api/v1/projects/${id}/jobs`);const item=jobs.find((j:any)=>j.id===job.id);
    if(item?.status==='failed')throw new Error(item.message);return item?.status;
  },{timeout:240000,intervals:[500,1000,2000]}).toBe('completed');
  const analysisMs=performance.now()-analysisStart;
  const analysisList=await get(page,`/api/v1/projects/${id}/analyses`);
  const result=await get(page,`/api/v1/projects/${id}/analyses/${analysisList.at(-1).id}?performance=true`);
  expect((await state(page,id)).events).toEqual(before.events);
  expect((await state(page,id)).revision).toBe(before.revision);
  console.info(`${input.name}: analysis complete, ${result.matches.length} matches`);
  const decisions:any[]=[];
  const reviewStart=performance.now();
  let manuallyChanged=false;
  for(const target of input.targets){
    const event=before.events.filter((e:any)=>e.track===before.selected_track)[target.index];
    const proposal=result.proposals.find((p:any)=>p.kind==='pitch'&&p.event_id===event.id&&(p.actionable||p.manual_reviewable)&&p.alternatives.some((a:any)=>a.string===target.string&&a.fret===target.fret&&a.midi===target.base_midi));
    // A manual edit invalidates the snapshot: never force-accept a stale proposal.
    if(proposal&&!manuallyChanged){
      await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
      await page.getByLabel('Фильтр предложений',{exact:true}).selectOption('all');
      const card=page.locator('.proposalCard[data-kind=pitch]').filter({has:page.getByRole('button',{name:`${(proposal.time_us/1e6).toFixed(3)} с ↗`,exact:true})});
      await expect(card).toHaveCount(1);
      const choice=proposal.alternatives.findIndex((a:any)=>a.string===target.string&&a.fret===target.fret&&a.midi===target.base_midi);
      await card.getByLabel('Аппликатура предложения',{exact:true}).selectOption(String(choice));
      const confirm=card.getByLabel('Подтверждение неоднозначной высоты',{exact:true});if(await confirm.count())await confirm.check();
      await command(page,()=>card.getByRole('button',{name:'Принять',exact:true}).click());
      decisions.push({index:target.index,method:'reference-assisted proposal',actionable:proposal.actionable,manual_reviewable:!!proposal.manual_reviewable});
    }else{
      await edit(page,target.index,target.string,target.fret);manuallyChanged=true;
      decisions.push({index:target.index,method:'reference-assisted manual editor',candidate_available:!!proposal});
    }
    const changed=await state(page,id);const actual=changed.events.find((e:any)=>e.id===event.id);
    expect([actual.string,actual.fret,actual.base_midi]).toEqual([target.string,target.fret,target.base_midi]);
  }
  console.info(`${input.name}: ${decisions.map(d=>d.method).join(', ')}`);
  const scriptedReviewMs=performance.now()-reviewStart;
  let corrected=await state(page,id);
  if(input.expected_written)expect(written(corrected)).toEqual(input.expected_written);
  const changedIDs=new Set(input.targets.map((t:any)=>before.events.filter((e:any)=>e.track===before.selected_track)[t.index].id));
  expect(corrected.events.filter((e:any)=>!changedIDs.has(e.id))).toEqual(before.events.filter((e:any)=>!changedIDs.has(e.id)));
  await command(page,()=>page.getByRole('button',{name:'Отменить',exact:true}).click());
  expect((await state(page,id)).events).not.toEqual(corrected.events);
  await command(page,()=>page.getByRole('button',{name:'Повторить',exact:true}).click());
  expect((await state(page,id)).events).toEqual(corrected.events);
  await page.reload();await expect(page.locator('.noteRow').first()).toBeVisible();
  expect((await state(page,id)).events).toEqual(corrected.events);
  corrected=await state(page,id);
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  const repeatStart=performance.now();
  const repeatResponse=page.waitForResponse(r=>r.url().endsWith('/analyze')&&r.request().method()==='POST');
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const repeat=await repeatResponse;expect(repeat.ok(),await repeat.text()).toBeTruthy();const repeatJob=await repeat.json();
  await expect.poll(async()=>{
    const jobs=await get(page,`/api/v1/projects/${id}/jobs`);const item=jobs.find((j:any)=>j.id===repeatJob.id);
    if(item?.status==='failed')throw new Error(item.message);return item?.status;
  },{timeout:240000,intervals:[500,1000,2000]}).toBe('completed');
  expect((await state(page,id)).events).toEqual(corrected.events);
  expect((await state(page,id)).revision).toBe(corrected.revision);
  const repeatMs=performance.now()-repeatStart;
  for(const kind of ['gp','midi']){
    const response=await post(page,`/api/v1/projects/${id}/export/${kind}?revision=${corrected.revision}`);
    expect(response.status()).toBe(422);
  }
  expect((await state(page,id)).events).toEqual(corrected.events);
  await page.getByRole('button',{name:'Ритм',exact:true}).click();
  await page.getByLabel('Источник времён ритма',{exact:true}).selectOption('manual');
  await page.getByLabel('Темп сетки',{exact:true}).fill(String(input.bpm));
  await page.getByLabel('Начало сетки',{exact:true}).fill('0');
  const pendingPlan=page.waitForResponse(r=>r.url().endsWith('/rhythm/preview')&&r.request().method()==='POST');
  await page.getByRole('button',{name:'Предпросмотр ритма',exact:true}).click();
  const planResponse=await pendingPlan;expect(planResponse.ok(),await planResponse.text()).toBeTruthy();const plan=await planResponse.json();
  const variant=plan.variants.findIndex((v:any)=>v.actionable);expect(variant).toBeGreaterThanOrEqual(0);
  await page.getByLabel('Вариант ритма',{exact:true}).selectOption(String(variant));
  const rhythmic=await command(page,()=>page.getByRole('button',{name:'Применить выбранный ритм',exact:true}).click());
  expect(rhythmic.score.diagnostics).toEqual([]);expect(acoustic(rhythmic)).toEqual(acoustic(corrected));
  console.info(`${input.name}: structural rhythm repaired`);
  const gp=resolve(folder,`${input.name}.gp`),midi=resolve(folder,`${input.name}.mid`),report=resolve(folder,`${input.name}-export.json`);
  await download(page,'Guitar Pro · .gp',gp);await download(page,'MIDI · .mid',midi);await download(page,'Отчёт · .json',report);
  expect(readFileSync(gp).subarray(0,2).toString()).toBe('PK');expect(readFileSync(midi).subarray(0,4).toString()).toBe('MThd');
  const exported=JSON.parse(readFileSync(report,'utf8'));expect(exported.events).toEqual(rhythmic.events);expect(exported.analyses.length).toBeGreaterThan(0);
  const reimported=await reopenExport(page,gp);expect(notation(reimported)).toEqual(notation(rhythmic));expect(reimported.score.diagnostics).toEqual([]);
  const {path}=await backupRestore(page,await state(page,id),input.name);
  const undone=await command(page,()=>page.getByRole('button',{name:'Отменить',exact:true}).click());expect(undone.events).toEqual(corrected.events);
  await command(page,()=>page.getByRole('button',{name:'Повторить',exact:true}).click());
  await page.reload();await expect(page.locator('.noteRow').first()).toBeVisible();
  // Archive members are streamed by Python; do not extract or trust manifest claims alone.
  execute([python,'-c','import hashlib,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); expected={"original.gp":sys.argv[2]}; media=[n for n in z.namelist() if n.startswith("assets/") and n.endswith("/source.mp4")]; assert len(media)==1; expected[media[0]]=sys.argv[3];\nfor name,value in expected.items():\n with z.open(name) as f: assert hashlib.file_digest(f,"sha256").hexdigest()==value',(path),input.hashes.draft,input.hashes.video]);
  for(const key of ['draft','video','reference'])expect(hash(input[key])).toBe(input.hashes[key]);
  expect(errors).toEqual([]);
  writeFileSync(resolve(folder,`${input.name}-result.json`),JSON.stringify({name:input.name,hashes:input.hashes,draft_notes:input.draft_notes,reference_notes:input.reference_notes,scope:input.scope,decisions,analysis_matches:result.matches.length,analysis_proposals:result.proposals.length,analysis_non_mutating:true,reanalysis_preserves_edits:true,undo_redo:true,reopen:true,invalid_bars_blocked:true,explicit_structural_rhythm_repair:true,rhythm_not_independently_validated:true,gp_midi_json_export:true,alphatab_reimport:true,backup_restore_history:true,archive_original_hashes:true,source_hashes_unchanged:true,page_errors:errors,timings_ms:{media_import_to_ready:Math.round(mediaMs),first_analysis:Math.round(analysisMs),scripted_reference_assisted_review:Math.round(scriptedReviewMs),repeat_analysis_to_verified_state:Math.round(repeatMs),workflow_to_verified_restore:Math.round(performance.now()-workflowStart)}},null,2));
  await page.screenshot({path:resolve(folder,`${input.name}.png`),fullPage:true});
});
