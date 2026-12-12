import {test,expect,type Page} from '@playwright/test';

async function prepare(page:Page){
  await page.goto('/');
  const before=await (await page.request.get('/api/v1/projects')).json();
  const rate=44100,samples=rate*2,buffer=Buffer.alloc(44+2*samples);
  buffer.write('RIFF',0);buffer.writeUInt32LE(buffer.length-8,4);buffer.write('WAVEfmt ',8);
  buffer.writeUInt32LE(16,16);buffer.writeUInt16LE(1,20);buffer.writeUInt16LE(1,22);
  buffer.writeUInt32LE(rate,24);buffer.writeUInt32LE(rate*2,28);
  buffer.writeUInt16LE(2,32);buffer.writeUInt16LE(16,34);buffer.write('data',36);
  buffer.writeUInt32LE(samples*2,40);
  [64,67,69].forEach((pitch,i)=>{
    const start=Math.round(rate*(.125+.5*i));
    for(let j=0;j<Math.round(rate*.35);j++)buffer.writeInt16LE(Math.round(16000*Math.sin(2*Math.PI*440*2**((pitch-69)/12)*j/rate)),44+2*(start+j));
  });
  await page.getByRole('button',{name:'Создать из записи',exact:true}).click();
  await page.getByLabel('Запись WAV', {exact:true}).setInputFiles({name:'recording.wav',mimeType:'audio/wav',buffer});
  await page.getByLabel('Темп (BPM)',{exact:true}).fill('120');
  await page.getByRole('button',{name:'Подготовить черновик',exact:true}).click();
  await expect(page.getByRole('status').filter({hasText:'Черновик готов'})).toBeVisible({timeout:120000});
  expect(await (await page.request.get('/api/v1/projects')).json()).toEqual(before);
  return {before,buffer};
}

test('audio-first preview opens a new project with the exact recording',async({page})=>{
  const {before,buffer}=await prepare(page);
  await page.getByRole('button',{name:'Открыть черновик',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  const after=await (await page.request.get('/api/v1/projects')).json();
  expect(after.length).toBe(before.length+1);
  const id=after.find((p:{id:string})=>!before.some((b:{id:string})=>b.id===p.id)).id;
  const current=async()=>await (await page.request.get(`/api/v1/projects/${id}`)).json();
  await expect.poll(async()=> (await current()).assets.map((a:{status:string})=>a.status),{timeout:120000}).toEqual(['ready']);
  const project=await current();
  expect(project.assets[0].name).toBe('recording.wav');
  expect(project.assets[0].has_audio).toBe(true);
  const saved=await page.request.get(`/api/v1/projects/${id}/assets/${project.assets[0].id}/file/source`);
  expect(saved.ok()).toBe(true);
  expect(await saved.body()).toEqual(buffer);
  await page.reload();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible();
  expect((await current()).assets).toHaveLength(1);
});

test('attachment failure preserves exactly one new draft and reports recovery',async({page})=>{
  const {before}=await prepare(page);
  await page.route('**/api/v1/projects/*/media',route=>route.fulfill({status:503,contentType:'application/json',body:JSON.stringify({detail:'test attachment unavailable'})}));
  await page.getByRole('button',{name:'Открыть черновик',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  await expect(page.getByText('Черновик создан, но запись не прикреплена.',{exact:false})).toBeVisible();
  const after=await (await page.request.get('/api/v1/projects')).json();
  expect(after.length).toBe(before.length+1);
  const id=after.find((p:{id:string})=>!before.some((b:{id:string})=>b.id===p.id)).id;
  expect((await (await page.request.get(`/api/v1/projects/${id}`)).json()).assets).toEqual([]);
});
