import {test,expect} from '@playwright/test';
import {spawnSync} from 'node:child_process';
import {mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';

const folder=resolve('artifacts/stage2');
test.beforeAll(()=>{
  mkdirSync(folder,{recursive:true});
  const result=spawnSync(process.execPath,['scripts/create-audio-fixture.mjs',resolve(folder,'ui-draft.gp')],{encoding:'utf8'});expect(result.status,result.stderr).toBe(0);
  const rate=44100,count=rate*3,data=Buffer.alloc(44+count*2);data.write('RIFF');data.writeUInt32LE(data.length-8,4);data.write('WAVEfmt ',8);data.writeUInt32LE(16,16);data.writeUInt16LE(1,20);data.writeUInt16LE(1,22);data.writeUInt32LE(rate,24);data.writeUInt32LE(rate*2,28);data.writeUInt16LE(2,32);data.writeUInt16LE(16,34);data.write('data',36);data.writeUInt32LE(count*2,40);
  for(const [i,midi] of [64,67,69,71].entries()){const start=Math.round((.3+i*.5)*rate);for(let j=0;j<.42*rate;j++){const t=j/rate,envelope=Math.min(1,t/.005,(.42-t)/.02);data.writeInt16LE(Math.round(Math.sin(2*Math.PI*440*2**((midi-69)/12)*t)*envelope*15000),44+(start+j)*2);}}
  writeFileSync(resolve(folder,'ui-audio.wav'),data);
  const octave=Buffer.from(data);octave.fill(0,44);
  for(const [i,midi] of [64,67,69,71].entries()){const start=Math.round((.3+i*.5)*rate);for(let j=0;j<.42*rate;j++){const t=j/rate,f=440*2**((midi-69)/12),envelope=Math.min(1,t/.005,(.42-t)/.02);const value=.12*Math.sin(2*Math.PI*f*t)+.35*Math.sin(4*Math.PI*f*t)+.5*Math.sin(6*Math.PI*f*t)+.55*Math.sin(8*Math.PI*f*t);octave.writeInt16LE(Math.round(value*envelope*12000),44+(start+j)*2);}}
  writeFileSync(resolve(folder,'ui-octave-audio.wav'),octave);
  const bass=spawnSync(process.execPath,['scripts/create-audio-fixture.mjs',resolve(folder,'ui-bass.gp'),'--bass'],{encoding:'utf8'});expect(bass.status,bass.stderr).toBe(0);
});

test('bass editor uses four strings and retains standard tuning',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-bass.gp'));
  const strings=page.getByRole('combobox',{name:'Струна',exact:true});
  await expect(strings.locator('option')).toHaveCount(4);
  await strings.selectOption('4');await page.getByRole('spinbutton',{name:'Лад',exact:true}).fill('0');
  await page.getByRole('button',{name:'Применить правку',exact:true}).click();
  await expect(page.locator('.noteRow').first()).toContainText('E1');
  await page.getByRole('button',{name:'Синхронизация',exact:true}).click();
  await page.getByText('Параметры инструмента',{exact:true}).click();
  await expect(page.getByLabel('Строй MIDI',{exact:true})).toHaveValue('43 38 33 28');
});

test('audio proposals require explicit review, survive reopening and respect locks',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const proposal=page.locator('.proposalCard[data-kind=pitch]');
  await expect(proposal).toHaveCount(1,{timeout:120000});
  await expect(proposal).toContainText('F♯4 → E4');
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await proposal.getByLabel('Аппликатура предложения').selectOption('0');
  await proposal.getByRole('button',{name:'Принять',exact:true}).click();
  await page.getByLabel('Фильтр предложений').selectOption('all');
  await expect(proposal).toContainText('ПРИНЯТО ВРУЧНУЮ');
  await page.reload();await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await page.getByLabel('Фильтр предложений').selectOption('all');
  await expect(proposal).toContainText('ПРИНЯТО ВРУЧНУЮ');
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect(proposal).not.toContainText('ПРИНЯТО ВРУЧНУЮ');
  await page.getByRole('button',{name:'Ноты',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.getByText('Закрепить поля для будущего анализа',{exact:true}).click();await page.locator('.locks').getByLabel('Высота',{exact:true}).check();
  await page.getByRole('button',{name:'Применить правку',exact:true}).click();
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await expect(page.getByText('Входы изменились после анализа.',{exact:false})).toBeVisible();
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  await expect(page.locator('.analysisSummary')).toContainText('из кэша',{timeout:120000});
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await page.screenshot({path:resolve(folder,'audio-review.png'),fullPage:true});
});

test('octave ambiguity exposes open string, requires confirmation and respects fret lock',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.getByRole('spinbutton',{name:'Лад',exact:true}).fill('24');
  await page.getByText('Закрепить поля для будущего анализа',{exact:true}).click();
  await page.locator('.locks').getByLabel('Лад',{exact:true}).check();
  await page.getByRole('button',{name:'Применить правку',exact:true}).click();
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-octave-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-octave-audio.wav',{timeout:120000});
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const proposal=page.locator('.proposalCard[data-kind=pitch]').first();
  await expect(proposal).toContainText('E6 → E4',{timeout:120000});
  await proposal.getByText('Кандидаты высоты и ограничения',{exact:true}).click();
  await expect(proposal).toContainText('1 струна · открытая — Закреплён лад 24');
  await page.getByRole('button',{name:'Ноты',exact:true}).click();
  await page.getByText('Закрепить поля для будущего анализа',{exact:true}).click();
  await page.locator('.locks').getByLabel('Лад',{exact:true}).uncheck();
  await page.getByRole('button',{name:'Применить правку',exact:true}).click();
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  await expect(page.locator('.analysisSummary')).toContainText('из кэша',{timeout:120000});
  await proposal.getByLabel('Аппликатура предложения').selectOption('0');
  await expect(proposal).toContainText('Будет записано: E4 · 1 струна · открытая');
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await proposal.getByLabel('Подтверждение неоднозначной высоты').check();
  await proposal.getByRole('button',{name:'Принять',exact:true}).click();
  await page.getByLabel('Фильтр предложений').selectOption('all');
  await expect(proposal).toContainText('ПРИНЯТО ВРУЧНУЮ');
  await page.reload();await page.getByRole('button',{name:'Ноты',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('0');
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('24');
});

test('first attack anchor is reviewed explicitly, keeps GP rhythm and requires fresh alignment',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await page.getByLabel('Режим выравнивания').selectOption('rhythm');
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  await expect(page.getByLabel('Диагностика синхронизации')).toContainText('Использован ритм и порядок',{timeout:120000});
  await expect(page.getByLabel('Диагностика синхронизации')).toContainText('предварительный сдвиг');
  await page.getByRole('button',{name:/Первая распознанная атака:/}).click();
  const anchor=page.locator('.proposalCard[data-kind=sync_anchor]');
  await expect(anchor).toContainText('ритм GP и ручные метки сохраняются');
  await anchor.getByRole('button',{name:'Сохранить якорь начала',exact:true}).click();
  await expect(page.getByText('Входы изменились после анализа.',{exact:false})).toBeVisible();
  const after=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  expect(after.anchors).toHaveLength(1);expect(after.score.score_json===before.score.score_json).toBe(true);
  expect(after.anchors[0].time_us).toBeGreaterThan(200000);
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  await expect(page.locator('.analysisSummary')).toContainText('из кэша',{timeout:120000});
  await expect(page.getByText('Входы изменились после анализа.',{exact:false})).toHaveCount(0);
  await expect(anchor).toHaveCount(0);
  await page.reload();await page.getByRole('button',{name:'Синхронизация',exact:true}).click();
  await expect(page.locator('.anchorList>div')).toHaveCount(1);
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect(page.locator('.anchorList>div')).toHaveCount(0);
});


test('selected note inspector explains evidence without changing the score or bypassing review',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  await page.locator('.noteRow').first().click();
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const inspector=page.getByRole('region',{name:'Свидетельства выбранной ноты'});
  await expect(inspector).toContainText('Черновик: F♯4',{timeout:120000});
  await expect(inspector).toContainText('Сопоставленная высота');
  await expect(inspector).toContainText('Сопоставление не доказывает правильность');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const read=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const before=await read();
  await inspector.getByRole('button',{name:'К сопоставленному звуку',exact:true}).click();
  expect(await read()).toEqual(before);
  const proposal=page.locator('.proposalCard[data-kind=pitch]');
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await proposal.getByLabel('Аппликатура предложения').selectOption('0');
  await proposal.getByRole('button',{name:'Принять',exact:true}).click();
  await expect(inspector).toContainText('Для сопоставления с текущей партитурой повторите анализ.');
  await expect(inspector.getByRole('button',{name:'К сопоставленному звуку',exact:true})).toHaveCount(0);
  await page.getByLabel('Фильтр предложений',{exact:true}).selectOption('all');
  await expect(proposal).toContainText('ПРИНЯТО ВРУЧНУЮ');
});
