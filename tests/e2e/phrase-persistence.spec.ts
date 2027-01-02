import {test,expect} from '@playwright/test';
import {spawnSync} from 'node:child_process';
import {createRequire} from 'node:module';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';

const folder=resolve('artifacts/phrase-persistence');
const movie=resolve(folder,'recording.mp4');
let scoreJson:string,gpBase64:string;
test.beforeAll(()=>{
  mkdirSync(folder,{recursive:true});
  const gp=resolve(folder,'preview.gp');
  const generated=spawnSync(process.execPath,['scripts/create-audio-fixture.mjs',gp],{encoding:'utf8'});
  expect(generated.status,generated.stderr).toBe(0);
  gpBase64=readFileSync(gp).toString('base64');
  const inspected=spawnSync(process.execPath,['packages/gp-adapter/src/worker.mjs'],{
    input:JSON.stringify({action:'import',data:gpBase64}),encoding:'utf8',
  });
  expect(inspected.status,inspected.stderr).toBe(0);
  scoreJson=JSON.parse(inspected.stdout).result.score_json;
  const rate=44100,count=rate*3,buffer=Buffer.alloc(44+2*count);
  buffer.write('RIFF');buffer.writeUInt32LE(buffer.length-8,4);buffer.write('WAVEfmt ',8);buffer.writeUInt32LE(16,16);
  buffer.writeUInt16LE(1,20);buffer.writeUInt16LE(1,22);buffer.writeUInt32LE(rate,24);buffer.writeUInt32LE(rate*2,28);
  buffer.writeUInt16LE(2,32);buffer.writeUInt16LE(16,34);buffer.write('data',36);buffer.writeUInt32LE(2*count,40);
  for(const [i,midi] of [64,67,69,71].entries()){
    const start=Math.round((.3+i*.5)*rate);
    for(let j=0;j<.42*rate;j++){
      const t=j/rate,envelope=Math.min(1,t/.005,(.42-t)/.02);
      buffer.writeInt16LE(Math.round(Math.sin(2*Math.PI*440*2**((midi-69)/12)*t)*envelope*15000),44+2*(start+j));
    }
  }
  const wav=resolve(folder,'recording.wav');writeFileSync(wav,buffer);
  const ffmpeg=spawnSync((process.env.TAB_REFINER_FFMPEG || (process.platform==='win32'?resolve('.tools/media/ffmpeg.exe'):'ffmpeg')),[
    '-v','error','-y','-f','lavfi','-i','color=c=black:s=160x90:r=15:d=3','-i',wav,
    '-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac','-shortest',movie,
  ],{encoding:'utf8',windowsHide:true});
  expect(ffmpeg.status,ffmpeg.stderr).toBe(0);
});

test('video review restores the selected alternative after collapse and browser reload',async({page})=>{
  const id='4a224a00-80a4-47ea-b6db-81549d9cc892';
  const selected={midi:64,string:1,fret:0},choice={midi:65,string:1,fret:1};
  let saved={
    status:'prepared',preview_id:id,version:'0',name:'recording.mp4',tuning:'standard',requested_bpm:120,
    score_json:scoreJson,gp_base64:gpBase64,note_count:4,excluded_count:0,bar_count:1,subdivision:16,bpm:120,
    tempo_source:'manual',track_index:0,tempo:[{beat:0,bpm:120}],start_us:300000,end_us:2200000,
    anchors:[{beat:{num:0,den:1},time_us:300000},{beat:{num:4,den:1},time_us:2300000}],
    addresses:{},review_points:[{observation_id:'obs-0',onset_us:300000,offset_us:600000,selected,reasons:['pitch'],alternatives:[choice]}],
    choices:[] as ({observation_id:string}&typeof choice)[],reviewed:[] as string[],
  };
  let uploads=0;
  await page.route('**/api/v1/recording-preview**',async route=>{
    const path=new URL(route.request().url()).pathname;
    if(path.endsWith('/source')){
      await route.fulfill({path:movie,contentType:'video/mp4'});return;
    }
    if(path==='/api/v1/recording-preview'){uploads++;}
    else if(route.request().method()==='POST'){
      const decision=route.request().postDataJSON();
      expect(decision.expected_version).toBe(saved.version);
      saved={...saved,version:String(Number(saved.version)+1),reviewed:[decision.observation_id],
        choices:decision.choice?[{...decision.choice,observation_id:decision.observation_id}]:[]};
    }
    await route.fulfill({json:saved});
  });
  await page.goto('/');
  const open=page.getByRole('button',{name:'Создать из видео',exact:true});
  await open.click();
  await page.getByLabel('Запись MP4',{exact:true}).setInputFiles(movie);
  await page.getByRole('button',{name:'Собрать табулатуру',exact:true}).click();
  const review=page.getByRole('region',{name:'Спорные места партии'});
  await expect(review).toContainText('Проверить 1 из 1');
  await review.getByRole('combobox',{name:'Вариант в предпросмотре'}).selectOption('0');
  await review.getByRole('button',{name:'Заменить в предпросмотре'}).click();
  await expect(review).toContainText('Проверить 0 из 1');
  await open.click();
  await expect(review).toHaveCount(0);
  await open.click();
  await expect(review).toContainText('Проверить 0 из 1');
  await review.getByRole('button',{name:'Показать проверенные'}).click();
  await expect(review).toContainText('F4 · 1 струна · 1 лад');
  await page.reload();
  await expect(review).toContainText('Проверить 0 из 1');
  await review.getByRole('button',{name:'Показать проверенные'}).click();
  await expect(review).toContainText('F4 · 1 струна · 1 лад');
  expect(uploads).toBe(1);
});

test('saved MP4 preview survives reload and retries publication without duplicate projects',async({page})=>{
  await page.goto('/');
  await page.getByRole('button',{name:'Учебный проект',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible();
  await page.getByRole('button',{name:'Все проекты',exact:true}).click();
  const before=await (await page.request.get('/api/v1/projects')).json();
  await page.getByRole('button',{name:'Создать из видео',exact:true}).click();
  await page.getByLabel('Запись MP4',{exact:true}).setInputFiles(movie);
  await page.getByLabel('Темп (BPM)',{exact:true}).fill('120');
  let releaseCamera!:()=>void;
  const gate=new Promise<void>(resolve=>{releaseCamera=resolve;});
  await page.route('**/api/v1/recording-preview/*/camera',async route=>{
    await gate;
    await route.continue();
  },{times:1});
  await page.getByRole('button',{name:'Собрать табулатуру',exact:true}).click();
  const open=page.getByRole('button',{name:'Открыть партию в проекте',exact:true});
  try{
    await expect(page.getByText('Готов звуковой вариант.',{exact:false})).toBeVisible({timeout:120000});
    await expect(open).toBeDisabled();
  }finally{
    releaseCamera();
  }
  await expect(open).toBeEnabled({timeout:120000});
  const id=await page.evaluate(()=>localStorage.getItem('recordingPreviewPending'));
  expect(id).toBeTruthy();
  const path='/api/v1/recording-preview/'+id;
  let preview=await (await page.request.get(path)).json();
  expect(preview.status).toBe('prepared');
  expect(preview.vision.status).toBe('audio');
  await expect(page.getByText('По звуку',{exact:true})).toBeVisible();
  await page.reload();
  await expect(open).toBeEnabled({timeout:120000});
  expect(await (await page.request.get(path)).json()).toEqual(preview);
  await page.getByText('Темп, размер и затакт',{exact:true}).click();
  await page.getByLabel('Темп партии (BPM)',{exact:true}).fill('96');
  await page.getByRole('combobox',{name:'Размер партии',exact:true}).selectOption('3/4');
  await page.getByLabel('Затакт в восьмых',{exact:true}).fill('1');
  const changedRhythm=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/rhythm'));
  await page.getByRole('button',{name:'Обновить ритм',exact:true}).click();
  const rhythmResponse=await changedRhythm;
  expect(rhythmResponse.ok(),await rhythmResponse.text()).toBeTruthy();
  const adjusted=await rhythmResponse.json();
  expect(adjusted.version).not.toBe(preview.version);
  expect([adjusted.bpm,adjusted.meter,adjusted.pickup_eighths]).toEqual([96,'3/4',1]);
  expect(Object.values(adjusted.addresses)).toEqual(Object.values(preview.addresses));
  preview=adjusted;
  await expect(page.locator('.phraseSummary')).toContainText('3/4 · 96 BPM');
  await page.reload();
  await expect(open).toBeEnabled({timeout:120000});
  await expect(page.locator('.phraseSummary')).toContainText('3/4 · 96 BPM');
  expect(await (await page.request.get(path)).json()).toEqual(preview);
  let attempts=0;
  await page.route('**'+path+'/commit',async route=>{
    attempts++;
    if(attempts===1){
      await route.fulfill({status:503,json:{detail:'test synchronization unavailable'}});
    }else{
      const response=await route.fetch();
      expect((await response.json()).status).toBe('committed');
      await route.abort('failed');
    }
  });
  await open.click();
  await expect(page.getByRole('alert').filter({hasText:'test synchronization unavailable'})).toBeVisible();
  expect(await (await page.request.get('/api/v1/projects')).json()).toEqual(before);
  await open.click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  expect(attempts).toBe(2);
  const after=await (await page.request.get('/api/v1/projects')).json();
  expect(after.length).toBe(before.length+1);
  const project=await (await page.request.get('/api/v1/projects/'+id)).json();
  expect(project.score.score_json).toBe(preview.score_json);
  expect(project.anchors).toEqual(preview.anchors);
  const source=await page.request.get('/api/v1/projects/'+id+'/assets/'+project.assets[0].id+'/file/source');
  expect(source.headers()['content-type']).toBe('application/octet-stream');
  expect(source.headers()['content-disposition']).toMatch(/^attachment;/);
  expect(source.headers()['x-content-type-options']).toBe('nosniff');
  expect(await source.body()).toEqual(readFileSync(movie));
});

test('fragment preview plays the range, changes only checked notes and undoes after reload',async({page})=>{
  const id='d537d284-22ef-4030-80f5-880f29813b13';
  const original=[0,1,2].map(i=>({observation_id:'obs-'+i,midi:64+i,string:1,fret:i,onset_us:300000+i*500000}));
  const positions=original.map(n=>({midi:n.midi,string:2,fret:n.fret+5}));
  let version=0,applied=false;
  const errors:string[]=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/api/v1/recording-preview**',async route=>{
    const path=new URL(route.request().url()).pathname;
    if(path.endsWith('/source'))return route.fulfill({path:movie,contentType:'video/mp4'});
    if(path.endsWith(id)&&route.request().method()==='POST'){
      const cmd=route.request().postDataJSON();
      expect(cmd.expected_version).toBe(String(version));
      expect(cmd.observation_id).toBe('obs-0');
      expect(cmd.fragment).toBe(applied?-1:1);
      if(!applied)expect(cmd.fragment_indices).toEqual([0,2]);
      applied=!applied;
      version++;
    }
    await route.fulfill({json:{
      status:'prepared',preview_id:id,version:String(version),name:'recording.mp4',tuning:'standard',requested_bpm:120,
      score_json:scoreJson,gp_base64:gpBase64,note_count:3,excluded_count:0,bar_count:1,subdivision:16,bpm:120,
      tempo_source:'manual',track_index:0,tempo:[{beat:0,bpm:120}],start_us:300000,end_us:1800000,
      anchors:[{beat:{num:0,den:1},time_us:300000},{beat:{num:4,den:1},time_us:2300000}],
      addresses:{},review_points:[],choices:applied?[0,2].map(i=>({...positions[i],observation_id:'obs-'+i})):[],reviewed:[],
      fragments:[{observation_id:'obs-0',onset_us:300000,offset_us:1800000,original,routes:[{positions,unstable:true}]}],
      fragment_decisions:applied?{'obs-0':1}:{},
    }});
  });
  await page.setViewportSize({width:1280,height:720});
  await page.goto('/');
  const open=page.getByRole('button',{name:'Создать из видео',exact:true});
  await open.click();
  await page.getByLabel('Запись MP4',{exact:true}).setInputFiles(movie);
  await page.getByRole('button',{name:'Собрать табулатуру',exact:true}).click();
  const panel=page.locator('details.fragmentReview');
  await panel.locator('summary').click();
  await panel.getByRole('button',{name:'Прослушать фрагмент'}).click();
  await expect.poll(()=>page.locator('.phraseVideo').evaluate((v:HTMLVideoElement)=>v.currentTime)).toBeGreaterThan(1.7);
  await panel.getByRole('checkbox',{name:'Изменить ноту 2'}).uncheck();
  await expect(panel.getByText('Без изменений')).toHaveCount(1);
  expect(await panel.evaluate(el=>el.scrollWidth<=el.clientWidth+1)).toBeTruthy();
  await panel.screenshot({path:resolve(folder,'fragment-review.png')});
  await panel.getByRole('button',{name:'Заменить в предпросмотре (2)'}).click();
  await expect(panel.getByRole('status')).toContainText('Изменено нот — 2');
  await page.reload();
  await panel.locator('summary').click();
  await panel.getByRole('button',{name:'Отменить решение по фрагменту'}).click();
  await expect(panel.getByRole('checkbox')).toHaveCount(3);
  expect(version).toBe(2);
  expect(errors).toEqual([]);
});
