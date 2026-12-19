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
  const overview=page.getByLabel('Сводка проверки',{exact:true}),filter=page.getByLabel('Фильтр предложений',{exact:true});
  await expect(overview).toContainText('Принято: 0');
  await overview.getByRole('button',{name:/Доступны для принятия/}).click();
  await expect(filter).toHaveValue('actionable');
  await expect(proposal).toHaveCount(1);
  await expect(proposal).toContainText('Черновик:');
  await overview.getByRole('button',{name:/Проверены/}).click();
  await expect(filter).toHaveValue('decided');
  await expect(page.getByText('В этой категории нет предложений.',{exact:true})).toBeVisible();
  // The actionable category includes non-pitch proposals. Select the exact
  // category for this real-analysis pitch fixture before focusing one card.
  await filter.selectOption('pitch');
  const nav=page.getByLabel('Навигация по предложениям',{exact:true});
  await nav.getByRole('checkbox',{name:'Проверять по одному',exact:true}).check();
  await expect(proposal).toHaveCount(1);
  await nav.getByRole('button',{name:'К предложению',exact:true}).click();
  const navWave=page.getByRole('slider',{name:/Звуковая волна/});
  const at=Number(await navWave.getAttribute('aria-valuenow'));
  await nav.getByRole('button',{name:'Перед атакой',exact:true}).click();
  await expect.poll(async()=>Number(await navWave.getAttribute('aria-valuenow'))).toBeLessThanOrEqual(at);
  await nav.getByRole('checkbox',{name:'Проверять по одному',exact:true}).uncheck();
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await proposal.getByLabel('Аппликатура предложения').selectOption('0');
  const preview=proposal.getByRole('region',{name:'Изменение после принятия'});
  await expect(preview).toContainText('F♯4 · 1 струна · 2 лад');
  await expect(preview).toContainText('E4 · 1 струна · открытая (0 лад)');
  await expect(preview).toContainText('0.000 с — 0.500 с · сохраняются');
  await expect(preview).toContainText('Длительности, точки и темп сохраняются');
  await expect(preview).toContainText('Струна: автоматически не подтверждена');
  await proposal.getByRole('button',{name:'Принять',exact:true}).click();
  await expect(overview).toContainText('Принято: 1');
  await overview.getByRole('button',{name:/Проверены/}).click();
  await expect(proposal).toContainText('ПРИНЯТО ВРУЧНУЮ');
  await expect(preview).toContainText('Применённая правка');
  await expect(preview).toContainText('E4 · 1 струна · открытая (0 лад)');
  await page.getByLabel('Фильтр предложений').selectOption('all');
  await expect(proposal).toContainText('ПРИНЯТО ВРУЧНУЮ');
  await page.reload();await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await page.getByLabel('Фильтр предложений').selectOption('all');
  await expect(proposal).toContainText('ПРИНЯТО ВРУЧНУЮ');
  await expect(preview).toContainText('E4 · 1 струна · открытая (0 лад)');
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


test('manual anchors can be revisited and invalid points cannot change the project',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  await page.getByRole('button',{name:'Синхронизация',exact:true}).click();
  const beat=page.getByLabel('Доля точки'),time=page.getByLabel('Время точки');
  const add=page.getByRole('button',{name:'Добавить точку',exact:true});
  await beat.fill('0');await time.fill('0.3');await add.click();
  await expect(page.locator('.anchorList>div')).toHaveCount(1);
  await expect(add).toBeDisabled();
  await beat.fill('3');await time.fill('0.1');await expect(add).toBeDisabled();
  await expect(page.getByText('Порядок точек противоречит времени записи.',{exact:true})).toBeVisible();
  await time.fill('1.8');await add.click();await expect(page.locator('.anchorList>div')).toHaveCount(2);
  await expect(page.getByText('Сохранённые точки: 2',{exact:true})).toBeVisible();
  await page.getByRole('button',{name:'Перейти к точке 2',exact:true}).click();
  await expect(page.getByRole('slider',{name:/Звуковая волна/})).toHaveAttribute('aria-valuenow','1.8');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  await page.getByRole('button',{name:'Перейти к точке 1',exact:true}).click();
  await expect(page.getByRole('slider',{name:/Звуковая волна/})).toHaveAttribute('aria-valuenow','0.3');
  await beat.fill('');await expect(add).toBeDisabled();
  const after=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  expect(after.revision).toBe(before.revision);expect(after.anchors).toEqual(before.anchors);
  await page.getByRole('button',{name:'Редактировать точку 2',exact:true}).click();
  const save=page.getByRole('button',{name:'Сохранить время точки',exact:true});
  await expect(beat).toHaveAttribute('readonly','');
  await expect(save).toBeDisabled();
  await time.fill('0.2');await expect(save).toBeDisabled();
  await time.fill('1.6');await expect(save).toBeEnabled();
  await page.getByRole('button',{name:'Отменить редактирование',exact:true}).click();
  const cancelled=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  expect(cancelled.revision).toBe(after.revision);expect(cancelled.anchors).toEqual(after.anchors);
  await page.getByRole('button',{name:'Редактировать точку 2',exact:true}).click();
  await time.fill('1.6');await save.click();
  await expect(page.locator('.anchorList>div').nth(1)).toContainText('1.600');
  const edited=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  expect(edited.anchors).toEqual([after.anchors[0],{...after.anchors[1],time_us:1600000}]);
  expect(edited.score.score_json).toBe(after.score.score_json);
  await page.reload();await page.getByRole('button',{name:'Синхронизация',exact:true}).click();
  await expect(page.locator('.anchorList>div')).toHaveCount(2);
  await expect(page.locator('.anchorList>div').nth(1)).toContainText('1.600');
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect(page.locator('.anchorList>div').nth(1)).toContainText('1.800');
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect(page.locator('.anchorList>div')).toHaveCount(1);
});


test('waveform zoom and precise navigation do not persist changes to the analysis range',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const wave=page.getByRole('slider',{name:/Звуковая волна/});
  await wave.focus();await wave.press('Home');await expect(wave).toHaveAttribute('aria-valuenow','0');
  await page.getByRole('button',{name:'+100 мс',exact:true}).click();
  await expect(wave).toHaveAttribute('aria-valuenow','0.1');
  await wave.press('ArrowRight');await expect(wave).toHaveAttribute('aria-valuenow','0.11');
  await wave.press('Shift+ArrowRight');await expect(wave).toHaveAttribute('aria-valuenow','0.21');
  await page.getByLabel('Масштаб волны',{exact:true}).selectOption('8');
  await expect(page.getByRole('button',{name:'Сдвинуть вид вправо',exact:true})).toBeEnabled();
  const window=page.getByLabel('Видимый интервал',{exact:true});
  const initial=await window.innerText();
  await page.getByRole('button',{name:'Сдвинуть вид вправо',exact:true}).click();
  await expect(window).not.toHaveText(initial);
  await page.getByRole('button',{name:'К курсору',exact:true}).click();await expect(window).toHaveText(initial);
  await wave.press('End');await expect(wave).toHaveAttribute('aria-valuenow','3');
  await expect(page.getByRole('button',{name:'+10 мс',exact:true})).toBeDisabled();
  await wave.press('Home');await expect(wave).toHaveAttribute('aria-valuenow','0');
  await expect(page.getByRole('button',{name:'−10 мс',exact:true})).toBeDisabled();
  const after=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  expect(after.revision).toBe(before.revision);expect(after.range).toEqual(before.range);
  expect(after.anchors).toEqual(before.anchors);expect(after.score.score_json).toBe(before.score.score_json);
});


test('phrase range captures cursor boundaries and requires explicit commit',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const wave=page.getByRole('slider',{name:/Звуковая волна/}),start=page.getByLabel('Начало участка',{exact:true}),end=page.getByLabel('Конец участка',{exact:true});
  const apply=page.getByRole('button',{name:'Задать',exact:true});
  await wave.press('Home');await wave.press('Shift+ArrowRight');
  await page.getByRole('button',{name:'Взять левую границу из курсора',exact:true}).click();
  await expect(start).toHaveValue('0.1');
  await wave.press('Shift+ArrowRight');await wave.press('Shift+ArrowRight');
  await page.getByRole('button',{name:'Взять правую границу из курсора',exact:true}).click();
  await expect(end).toHaveValue('0.3');await expect(page.getByText('Длительность: 0.200 с',{exact:true})).toBeVisible();
  await end.fill('0.05');await expect(apply).toBeDisabled();
  await end.fill('601');await expect(apply).toBeDisabled();
  await end.fill('0.3');await expect(apply).toBeEnabled();
  const draft=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  expect(draft.revision).toBe(before.revision);expect(draft.range).toEqual(before.range);
  await page.getByRole('button',{name:'Сбросить ввод',exact:true}).click();
  await expect(start).toHaveValue(String(before.range.start_us/1e6));
  await expect(end).toHaveValue(String(before.range.end_us/1e6));
  await start.fill('0.1');await end.fill('0.3');await apply.click();
  await expect(page.getByText('Границы сохранены. Повтор использует этот участок.',{exact:true})).toBeVisible();
  const saved=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  expect(saved.range).toEqual({start_us:100000,end_us:300000});
  expect(saved.anchors).toEqual(before.anchors);expect(saved.score.score_json).toBe(before.score.score_json);
  await page.getByRole('button',{name:'К началу участка',exact:true}).click();await expect(wave).toHaveAttribute('aria-valuenow','0.1');
  await page.getByRole('button',{name:'К концу участка',exact:true}).click();await expect(wave).toHaveAttribute('aria-valuenow','0.3');
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect(end).toHaveValue(String(before.range.end_us/1e6));
});


test('focused review navigates a deterministic multi-proposal presentation fixture without writes',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  // Read-only API presentation fixture, not an algorithm accuracy test.
  const id='review-navigation-fixture';
  const proposals=[0,1,2].map(i=>({
    id:`proposal-${i}`,kind:'pitch',event_id:before.events[i].id,
    time_us:500000+i*500000,status:'pending',reason:`Fixture ${i+1}`,
    actionable:i!==1,pitch_status:i===1?'insufficient':'strong_audio',
    target_midi:64+i,before:{base_midi:66+i,string:1,fret:2+i,onset_us:i*500000},
    alternatives:[{string:1,fret:i,midi:64+i}],
  }));
  await page.route(`**/api/v1/projects/${pid}/analyses`,route=>route.fulfill({json:[{id,created_at:'2026-12-11T00:00:00Z'}]}));
  await page.route(`**/api/v1/projects/${pid}/analyses/${id}?performance=true`,route=>route.fulfill({json:{
    id,project_id:pid,asset_id:before.assets[0].id,stale:false,input_revision:before.revision,warnings:[],config:{profile:'mono-clean',alignment:'order',fmin:65,fmax:1400,a4:440},
    proposals,matches:[],alignment:{matched:3,unmatched:0,observations:3},
    features:{frames:[{time_us:0,midi:null,raw_midi:null},{time_us:2000000,midi:64,raw_midi:64}],start_us:0,step_us:10000,spectrogram:[],spectrogram_step_us:10000,tuning_cents:null,cache_hit:false,preprocess:{pitch_scale:1},channel:{selected:0},warnings:[]},
  }}));
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await expect(page.locator('.proposalCard')).toHaveCount(3);
  const nav=page.getByLabel('Навигация по предложениям',{exact:true});
  const next=nav.getByRole('button',{name:'Следующее предложение',exact:true}),prev=nav.getByRole('button',{name:'Предыдущее предложение',exact:true});
  const wave=page.getByRole('slider',{name:/Звуковая волна/});
  await nav.getByRole('checkbox',{name:'Проверять по одному',exact:true}).check();
  await expect(page.locator('.proposalCard')).toHaveCount(1);
  await expect(page.locator('.proposalCard')).toContainText('Fixture 1');
  await expect(prev).toBeDisabled();
  await next.click();await expect(page.locator('.proposalCard')).toContainText('Fixture 2');
  await expect(wave).toHaveAttribute('aria-valuenow','1');
  await nav.getByRole('button',{name:'Перед атакой',exact:true}).click();await expect(wave).toHaveAttribute('aria-valuenow','0.75');
  await next.click();await expect(page.locator('.proposalCard')).toContainText('Fixture 3');await expect(next).toBeDisabled();
  await prev.click();await expect(page.locator('.proposalCard')).toContainText('Fixture 2');
  await page.getByLabel('Фильтр предложений',{exact:true}).selectOption('actionable');
  await expect(page.locator('.proposalCard')).toContainText('Fixture 1');
  await next.click();await expect(page.locator('.proposalCard')).toContainText('Fixture 3');await expect(next).toBeDisabled();
  await page.getByLabel('Фильтр предложений',{exact:true}).selectOption('decided');
  await expect(page.locator('.proposalCard')).toHaveCount(0);await expect(next).toBeDisabled();await expect(prev).toBeDisabled();
  const after=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  expect(after.revision).toBe(before.revision);expect(after.range).toEqual(before.range);
  expect(after.anchors).toEqual(before.anchors);expect(after.score.score_json).toBe(before.score.score_json);
});


test('history keyboard shortcuts work with note button focus without capturing editable fields',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  const fret=page.getByRole('spinbutton',{name:'Лад',exact:true});
  await expect(fret).toHaveValue('2');
  await fret.fill('3');
  await page.getByRole('button',{name:'Применить правку',exact:true}).click();
  await expect(page.locator('.noteRow').first()).toContainText('3 лад');
  const note=page.locator('.noteRow').first();
  await note.click();await expect(note).toBeFocused();
  await page.keyboard.press('Control+z');
  await expect(fret).toHaveValue('2');
  await expect(page.locator('.noteRow').first()).toContainText('2 лад');
  await note.focus();await expect(note).toBeFocused();
  await page.keyboard.press('Control+Shift+z');
  await expect(fret).toHaveValue('3');
  await expect(page.locator('.noteRow').first()).toContainText('3 лад');
  await note.focus();
  await page.keyboard.press('Meta+z');
  await expect(fret).toHaveValue('2');
  await expect(page.locator('.noteRow').first()).toContainText('2 лад');
  await note.focus();
  await page.keyboard.press('Meta+Shift+z');
  await expect(fret).toHaveValue('3');
  await expect(page.locator('.noteRow').first()).toContainText('3 лад');

  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const historyRequests:string[]=[];
  page.on('request',req=>{
    if(req.method()==='POST'&&req.url().endsWith('/commands')){
      const kind=req.postDataJSON()?.kind;
      if(kind==='undo'||kind==='redo')historyRequests.push(kind);
    }
  });
  await fret.focus();await expect(fret).toBeFocused();
  await page.keyboard.press('Control+z');
  await page.keyboard.press('Control+Shift+z');
  await page.keyboard.press('Meta+z');
  await page.keyboard.press('Meta+Shift+z');
  const after=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  expect(historyRequests).toEqual([]);
  expect(after.revision).toBe(before.revision);
  expect(after.score.score_json).toBe(before.score.score_json);
});


test('explicitly applying unchanged initial range persists manual intent across history and first import',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const read=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const initial=await read();
  expect(initial.range).toEqual({start_us:0,end_us:20000000});
  expect(initial.range_auto).toBe(true);
  expect(initial.assets).toHaveLength(0);
  const apply=page.getByRole('button',{name:'Задать',exact:true});
  await expect(page.getByLabel('Начало участка',{exact:true})).toHaveValue('0');
  await expect(page.getByLabel('Конец участка',{exact:true})).toHaveValue('20');
  await apply.click();
  // Numbers alone are not the complete state: this explicitly disables automatic range.
  await expect.poll(async()=>(await read()).range_auto).toBe(false);
  const manual=await read();
  expect(manual.range).toEqual(initial.range);
  expect(manual.revision).toBeGreaterThan(initial.revision);
  expect(manual.score.score_json).toBe(initial.score.score_json);
  expect(manual.anchors).toEqual(initial.anchors);

  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect.poll(async()=>(await read()).range_auto).toBe(true);
  expect((await read()).range).toEqual(initial.range);
  await page.getByRole('button',{name:'Повторить',exact:true}).click();
  await expect.poll(async()=>(await read()).range_auto).toBe(false);
  expect((await read()).range).toEqual(initial.range);
  await page.reload();
  await expect(page.getByLabel('Конец участка',{exact:true})).toHaveValue('20');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  await expect.poll(async()=>(await read()).assets.some((a:{status:string})=>a.status==='ready'),{timeout:120000}).toBe(true);
  const imported=await read();
  expect(imported.assets[0].duration_us).toBe(3000000);
  expect(imported.range_auto).toBe(false);
  expect(imported.range).toEqual(initial.range);
  expect(imported.score.score_json).toBe(initial.score.score_json);
  expect(imported.anchors).toEqual(initial.anchors);
  await page.reload();
  await expect(page.getByLabel('Конец участка',{exact:true})).toHaveValue('20');
});

test('untouched automatic range still follows duration of first imported media',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const read=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const initial=await read();
  expect(initial.range_auto).toBe(true);
  await page.getByLabel('Конец участка',{exact:true}).fill('10');
  await page.getByRole('button',{name:'Сбросить ввод',exact:true}).click();
  expect((await read()).revision).toBe(initial.revision);
  expect((await read()).range_auto).toBe(true);
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  await expect.poll(async()=>(await read()).assets.some((a:{status:string})=>a.status==='ready'),{timeout:120000}).toBe(true);
  const imported=await read();
  expect(imported.range_auto).toBe(true);
  expect(imported.range).toEqual({start_us:0,end_us:imported.assets[0].duration_us});
  await expect(page.getByLabel('Конец участка',{exact:true})).toHaveValue('3');
});


test('range reset restores all edited text including empty zero-bound drafts without writing history',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const read=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const initial=await read();
  expect(initial.range).toEqual({start_us:0,end_us:20000000});
  expect(initial.range_auto).toBe(true);
  const start=page.getByLabel('Начало участка',{exact:true}),end=page.getByLabel('Конец участка',{exact:true});
  const reset=page.getByRole('button',{name:'Сбросить ввод',exact:true}),apply=page.getByRole('button',{name:'Задать',exact:true});
  await expect(start).toHaveValue('0');await expect(end).toHaveValue('20');
  await expect(reset).toBeDisabled();await expect(apply).toBeEnabled();
  const cases=[{s:'',e:'20',valid:false},{s:'   ',e:'20',valid:false},{s:'-0.0000001',e:'20',valid:false},{s:'NaN',e:'20',valid:false},{s:'0',e:'',valid:false},{s:'20',e:'20',valid:false},{s:'0',e:'601',valid:false},{s:'0.0',e:'20.000',valid:true},{s:'0',e:'10',valid:true}];
  const commands:string[]=[];
  page.on('request',req=>{if(req.method()==='POST'&&req.url().endsWith('/commands'))commands.push(req.postDataJSON()?.kind);});
  for(const c of cases){
    await start.fill(c.s);await end.fill(c.e);
    if(c.valid)await expect(apply).toBeEnabled();else await expect(apply).toBeDisabled();
    await expect(reset).toBeEnabled();
    await reset.click();
    await expect(start).toHaveValue('0');await expect(end).toHaveValue('20');
    await expect(reset).toBeDisabled();await expect(apply).toBeEnabled();
  }
  const after=await read();
  expect(commands).toEqual([]);
  expect(after.revision).toBe(initial.revision);
  expect(after.range).toEqual(initial.range);
  expect(after.range_auto).toBe(true);
  expect(after.score.score_json).toBe(initial.score.score_json);
  expect(after.anchors).toEqual(initial.anchors);
});


test('waveform controls and phrase editor remain inside the panel across viewport sizes',async({page})=>{
  await page.setViewportSize({width:1280,height:720});
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const panel=page.locator('.wavePanel');
  const targets=[
    page.getByRole('slider',{name:/Звуковая волна/}),
    page.getByLabel('Масштаб волны',{exact:true}),
    page.getByRole('button',{name:'+100 мс',exact:true}),
    page.getByRole('button',{name:'Воспроизвести',exact:true}),
    page.getByRole('button',{name:'Повтор участка',exact:true}),
    page.getByLabel('Начало участка',{exact:true}),
    page.getByLabel('Конец участка',{exact:true}),
    page.getByRole('button',{name:'Задать',exact:true}),
    page.getByRole('button',{name:'Сбросить ввод',exact:true}),
  ];
  for(const size of [{width:1280,height:720},{width:1920,height:1080},{width:1024,height:768},{width:801,height:600},{width:390,height:844}]){
    await page.setViewportSize(size);
    for(const target of targets){
      await expect(target).toBeVisible();
      // Check actual clipping, not merely DOM visibility/action auto-scroll.
      await expect.poll(()=>target.evaluate(el=>{
        const outer=el.closest('.wavePanel')!;
        const a=el.getBoundingClientRect(),b=outer.getBoundingClientRect();
        return a.width>0&&a.height>0&&a.top>=b.top-1&&a.bottom<=b.bottom+1&&a.left>=b.left-1&&a.right<=b.right+1;
      }),{message:`Control must fit inside waveform panel at ${size.width}x${size.height}`}).toBe(true);
    }
    await expect.poll(()=>panel.evaluate(el=>el.scrollHeight<=el.clientHeight+1&&el.scrollWidth<=el.clientWidth+1)).toBe(true);
    const loop=page.getByRole('button',{name:'Повтор участка',exact:true});
    await loop.scrollIntoViewIfNeeded();
    await expect.poll(()=>loop.evaluate(el=>{
      const r=el.getBoundingClientRect();
      return el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));
    })).toBe(true);
    await loop.click();await expect(loop).toHaveAttribute('aria-pressed','true');
    await loop.click();await expect(loop).toHaveAttribute('aria-pressed','false');
    const apply=page.getByRole('button',{name:'Задать',exact:true});
    await apply.scrollIntoViewIfNeeded();
    await expect.poll(()=>apply.evaluate(el=>{
      const r=el.getBoundingClientRect();
      return el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));
    })).toBe(true);
  }
});


test('waveform drag selects a sub-120ms range at maximum zoom and short pointer jitter only seeks',async({page})=>{
  await page.setViewportSize({width:1280,height:720});
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const read=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const before=await read();
  const wave=page.getByRole('slider',{name:/Звуковая волна/});
  await wave.press('Home');
  await page.getByLabel('Масштаб волны',{exact:true}).selectOption('32');
  await wave.scrollIntoViewIfNeeded();
  const box=await wave.boundingBox();
  if(!box)throw Error('Waveform must have geometry');
  const y=box.y+box.height/2;
  const x1=box.x+box.width*.2,x2=box.x+box.width*.8;
  await page.mouse.move(x1,y);await page.mouse.down();await page.mouse.move(x1+3,y);await page.mouse.up();
  expect((await read()).revision).toBe(before.revision);
  expect((await read()).range).toEqual(before.range);
  await page.mouse.move(x2,y);await page.mouse.down();await page.mouse.move(x1,y,{steps:8});await page.mouse.up();
  await expect.poll(async()=>(await read()).revision).toBe(before.revision+1);
  const saved=await read();
  expect(saved.range.start_us).toBeGreaterThanOrEqual(0);
  expect(saved.range.end_us).toBeLessThanOrEqual(93750);
  expect(saved.range.end_us-saved.range.start_us).toBeGreaterThan(50000);
  expect(saved.range.end_us-saved.range.start_us).toBeLessThan(120000);
  expect(saved.range_auto).toBe(false);
  expect(saved.score.score_json).toBe(before.score.score_json);
  expect(saved.anchors).toEqual(before.anchors);
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect.poll(async()=>(await read()).range).toEqual(before.range);
  expect((await read()).range_auto).toBe(before.range_auto);
});


test('guided score review exposes one next action while keeping settings and explicit review available',async({page})=>{
  await page.setViewportSize({width:1280,height:800});
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const read=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const before=await read();
  const guide=page.getByRole('button',{name:'Проверить исполнение',exact:true});
  await guide.click();
  const flow=page.getByRole('region',{name:'Пошаговая сверка'});
  await expect(flow).toBeVisible();
  await expect(flow.getByText('Добавьте запись со звуком.',{exact:true})).toBeVisible();
  const analyze=page.getByRole('button',{name:'Анализировать участок',exact:true});
  await expect(analyze).toBeDisabled();
  await expect(page.getByLabel('Профиль аудио',{exact:true})).toBeVisible();
  const advanced=page.getByRole('button',{name:'Дополнительные параметры',exact:true});
  await expect(advanced).toHaveAttribute('aria-expanded','false');
  await expect(page.getByLabel('Канал анализа',{exact:true})).toBeHidden();
  await advanced.click();
  await expect(page.getByLabel('Канал анализа',{exact:true})).toBeVisible();
  await page.getByLabel('Канал анализа',{exact:true}).selectOption('left');
  await advanced.click();
  await expect(flow).toBeVisible();
  await advanced.click();
  await expect(page.getByLabel('Канал анализа',{exact:true})).toHaveValue('left');
  await page.getByLabel('Канал анализа',{exact:true}).selectOption('auto');
  await advanced.click();
  expect((await read()).revision).toBe(before.revision);

  const requests:string[]=[];
  page.on('request',req=>{
    if(req.method()==='POST'&&(req.url().endsWith('/analyze')||req.url().endsWith('/commands')))requests.push(req.url());
  });
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  await expect(analyze).toBeEnabled();
  expect(requests).toEqual([]);
  const imported=await read();
  await analyze.click();
  const draftReview=page.getByRole('button',{name:'Предложения для черновика',exact:true});
  await expect(draftReview).toBeVisible({timeout:120000});
  await expect(page.getByLabel('Фильтр предложений',{exact:true})).toBeHidden();
  await draftReview.click();
  const nav=page.getByLabel('Навигация по предложениям',{exact:true});
  await expect(nav.getByRole('checkbox',{name:'Проверять по одному',exact:true})).toBeChecked({timeout:120000});
  await page.getByLabel('Фильтр предложений',{exact:true}).selectOption('pitch');
  const proposal=page.locator('.proposalCard[data-kind=pitch]');
  await expect(proposal).toContainText('F♯4 → E4');
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await nav.getByRole('button',{name:'К предложению',exact:true}).click();
  const diagnostics=page.getByRole('button',{name:'Подробности анализа',exact:true});
  await expect(diagnostics).toHaveAttribute('aria-expanded','false');
  await diagnostics.click();
  await expect(diagnostics).toHaveAttribute('aria-expanded','true');
  expect(requests.filter(x=>x.endsWith('/commands'))).toEqual([]);
  const reviewed=await read();
  expect(reviewed.score.score_json).toBe(imported.score.score_json);
  expect(reviewed.range).toEqual(imported.range);
  expect(reviewed.anchors).toEqual(imported.anchors);
  await page.getByRole('button',{name:'Обычный режим',exact:true}).click();
  await expect(flow).toHaveCount(0);
  await expect(page.getByLabel('Канал анализа',{exact:true})).toBeVisible();
  expect(requests.filter(x=>x.endsWith('/commands'))).toEqual([]);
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

test('manual-only review is neither blocked nor automatically actionable in guided review',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const id='manual-category-fixture';
  const proposals=[0,1,2].map(i=>({
    id:`manual-category-${i}`,kind:'pitch',event_id:before.events[i].id,time_us:500000+i*500000,
    status:'pending',reason:`Category ${i+1}`,actionable:i===0,manual_reviewable:i===1,
    pitch_status:i===0?'strong_audio':'alternatives',target_midi:64+i,
    before:{base_midi:66+i,string:1,fret:2+i,onset_us:i*500000},
    alternatives:[{string:1,fret:i,midi:64+i,requires_pitch_confirmation:i===1}]
  }));
  await page.route(`**/api/v1/projects/${pid}/analyses`,route=>route.fulfill({json:[{id,created_at:'2026-12-12T00:00:00Z'}]}));
  await page.route(`**/api/v1/projects/${pid}/analyses/${id}?performance=true`,route=>route.fulfill({json:{
    id,project_id:pid,asset_id:before.assets[0].id,stale:false,input_revision:before.revision,warnings:[],
    config:{profile:'mono-clean',alignment:'order',fmin:65,fmax:1400,a4:440},proposals,matches:[],
    alignment:{matched:3,unmatched:0,observations:3},
    features:{frames:[{time_us:0,midi:null,raw_midi:null},{time_us:2000000,midi:64,raw_midi:64}],start_us:0,step_us:10000,spectrogram:[],spectrogram_step_us:10000,tuning_cents:null,cache_hit:false,preprocess:{pitch_scale:1},channel:{selected:0},warnings:[]}
  }}));
  await page.getByRole('button',{name:'Проверить исполнение',exact:true}).click();
  const overview=page.getByLabel('Сводка проверки',{exact:true});
  const proposal=page.locator('.proposalCard');
  for(const [name,reason] of [['Доступны для принятия','Category 1'],['Ручное подтверждение','Category 2'],['Заблокированы','Category 3']]){
    await overview.getByRole('button',{name:new RegExp(name)}).click();
    await expect(proposal).toHaveCount(1);await expect(proposal).toContainText(reason);
  }
  await overview.getByRole('button',{name:/Ручное подтверждение/}).click();
  await proposal.getByLabel('Аппликатура предложения').selectOption('0');
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await proposal.getByLabel('Подтверждение неоднозначной высоты').check();
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeEnabled();
  expect(await (await page.request.get(`/api/v1/projects/${pid}`)).json()).toEqual(before);
});


test('audio review waits for a current snapshot after media preparation',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const endpoint=`/api/v1/projects/${pid}`;
  const read=async()=>await (await page.request.get(endpoint)).json();
  for(const name of ['ui-audio.wav','ui-octave-audio.wav']){
    await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,name));
    await expect.poll(async()=>(await read()).assets.some((a:{name:string;status:string})=>a.name===name&&a.status==='ready'),{timeout:120000}).toBe(true);
    await expect.poll(async()=>(await (await page.request.get(`${endpoint}/jobs`)).json()).some((j:{status:string})=>['queued','running'].includes(j.status)),{timeout:120000}).toBe(false);
    const current=await read();
    await expect(page.locator('.header')).toContainText(`рев. ${current.revision}`,{timeout:120000});
  }
  const current=await read();
  // Simulate the observed client-side lag: the media job is terminal but the
  // project snapshot still describes the second recording as preparing.
  // The backend, original recording and analysis endpoint remain real.
  const stale={...current,revision:current.revision-1,assets:current.assets.map((a:{name:string;status:string})=>a.name==='ui-octave-audio.wav'?{...a,status:'preparing'}:a)};
  const pattern=`**${endpoint}`;
  await page.route(pattern,route=>route.fulfill({json:stale}));
  const analyze=page.getByRole('button',{name:'Анализировать участок',exact:true});
  try{
    await page.reload();
    await expect(page.locator('.header')).toContainText(`рев. ${stale.revision}`);
    await expect(page.getByRole('button',{name:'Все проекты'})).toBeEnabled();
    await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
    await expect(page.locator('.audioReview')).toContainText('ui-audio.wav');
    await expect(page.locator('.jobStatus')).toHaveCount(0);
    await expect(analyze).toBeDisabled();
  }finally{
    await page.unroute(pattern);
  }
  await page.getByRole('button',{name:'Обновить проект',exact:true}).click();
  await expect(page.locator('.header')).toContainText(`рев. ${current.revision}`);
  await expect(analyze).toBeEnabled();
  await analyze.click();
  await expect(page.locator('.proposalCard[data-kind=pitch]')).toContainText('F♯4 → E4',{timeout:120000});
});

test('saved analysis requires its own recording before review or evidence navigation',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const read=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  for(const name of ['ui-audio.wav','ui-octave-audio.wav']){
    await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,name));
    await expect.poll(async()=>(await read()).assets.some((a:{name:string;status:string})=>a.name===name&&a.status==='ready'),{timeout:120000}).toBe(true);
    // Worker completion precedes the SSE-driven refresh of the visible revision.
    await expect(page.locator('.saveStatus')).toContainText(`рев. ${(await read()).revision}`);
  }
  const chooseSound=async(name:string)=>{
    await page.getByRole('button',{name:'Файлы',exact:true}).click();
    await page.locator('.assetCard').filter({hasText:name}).getByRole('button',{name:'Звук',exact:true}).click();
    await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
    await expect(page.locator('.audioReview')).toContainText(name);
  };
  await chooseSound('ui-audio.wav');
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const proposal=page.locator('.proposalCard[data-kind=pitch]');
  await expect(proposal).toContainText('F♯4 → E4',{timeout:120000});
  const before=await read();
  await chooseSound('ui-octave-audio.wav');
  const warning=page.getByRole('status').filter({hasText:'Анализ относится к другой записи'});
  await expect(warning).toContainText('ui-audio.wav');
  await expect(page.locator('.proposalCard')).toHaveCount(0);
  await expect(page.getByRole('region',{name:'Свидетельства выбранной ноты'})).toHaveCount(0);
  expect(await read()).toEqual(before);
  await chooseSound('ui-audio.wav');
  await expect(proposal).toContainText('F♯4 → E4');
  await proposal.getByLabel('Аппликатура предложения').selectOption('0');
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeEnabled();
  expect(await read()).toEqual(before);
});


test('review panel resizes by pointer and keyboard, persists preferences and avoids nested scrollers',async({page})=>{
  await page.setViewportSize({width:1280,height:720});
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const errors:string[]=[];page.on('pageerror',e=>errors.push(e.message));
  const divider=page.getByRole('separator',{name:'Ширина правой панели'}),panel=page.getByLabel('Панель редактирования и проверки',{exact:true});
  await divider.press('Enter');await expect(divider).toHaveAttribute('aria-valuenow','440');
  const box=await divider.boundingBox();if(!box)throw Error('Divider geometry required');
  await page.mouse.move(box.x+box.width/2,box.y+box.height/2);await page.mouse.down();await page.mouse.move(box.x-80,box.y+box.height/2,{steps:5});await page.mouse.up();
  const dragged=Number(await divider.getAttribute('aria-valuenow'));expect(dragged).toBeGreaterThan(500);
  await divider.press('ArrowRight');await expect(divider).toHaveAttribute('aria-valuenow',String(dragged-16));
  const saved=await divider.getAttribute('aria-valuenow');
  await page.reload();await expect(divider).toHaveAttribute('aria-valuenow',saved!);
  await page.getByRole('button',{name:'Обновить проект',exact:true}).click();
  await expect(page.getByText('Проект обновлён с диска',{exact:true})).toBeVisible();
  await page.evaluate(()=>window.scrollTo(0,0));
  await expect.poll(()=>panel.evaluate(el=>el.getBoundingClientRect().bottom<=window.innerHeight-15)).toBe(true);
  for(const size of [{width:1280,height:720},{width:1024,height:768},{width:801,height:600},{width:390,height:844}]){
    await page.setViewportSize(size);
    await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1)).toBe(true);
    if(size.width>800){
      await page.evaluate(()=>window.scrollTo(0,0));
      await expect.poll(()=>panel.evaluate(el=>el.getBoundingClientRect().bottom<=window.innerHeight-15)).toBe(true);
    }
    await page.getByRole('button',{name:'Ноты',exact:true}).click();
    await expect.poll(()=>panel.evaluate(el=>[...el.querySelectorAll('*')].every(n=>{
      const style=getComputedStyle(n);return !['auto','scroll'].includes(style.overflowY)||n.scrollHeight<=n.clientHeight+1;
    }))).toBe(true);
    await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
    await expect(page.getByLabel('Источники анализа')).toBeVisible();
    await expect(page.getByLabel('Источники анализа').locator('option[value=auto]')).toHaveCount(1);
    if(size.width<=800){await expect(divider).toBeHidden();expect(await panel.evaluate(el=>getComputedStyle(el).maxHeight)).toBe('none');}
    else{await expect(divider).toBeVisible();await divider.press('End');await expect.poll(async()=>Number(await divider.getAttribute('aria-valuenow'))).toBeLessThanOrEqual(size.width-428);}
  }
  await page.setViewportSize({width:1280,height:720});
  await divider.press('Enter');await page.getByRole('button',{name:'Ноты',exact:true}).click();
  await page.evaluate(()=>window.scrollTo(0,0));await panel.evaluate(el=>{el.scrollTop=0;});
  await page.screenshot({path:resolve(folder,'stage6.12-panel.png')});
  expect(errors).toEqual([]);
  const after=await (await page.request.get(`/api/v1/projects/${pid}`)).json();expect(after).toEqual(before);
});

test('timing and unlinked audio cards explain exact changes without inventing note insertion',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json(),id='card-preview-fixture';
  await page.route(`**/api/v1/projects/${pid}/analyses`,r=>r.fulfill({json:[{id,created_at:'2026-12-12T00:00:00Z'}]}));
  await page.route(`**/api/v1/projects/${pid}/analyses/${id}?performance=true`,r=>r.fulfill({json:{
    id,project_id:pid,asset_id:before.assets[0].id,stale:false,input_revision:before.revision,warnings:[],config:{profile:'mono-clean',alignment:'order',fmin:65,fmax:1400,a4:440},
    proposals:[{id:'timing',kind:'timing',event_id:before.events[0].id,time_us:300000,status:'pending',reason:'Измеренная атака',actionable:true,pitch_status:'strong_audio',alternatives:[],before:{base_midi:66,string:1,fret:2,onset_us:0,offset_us:500000},target_onset_us:300000,target_offset_us:720000},
    {id:'extra',kind:'extra_audio',event_id:null,time_us:1000000,status:'pending',reason:'Нет надёжного соответствия',actionable:false,pitch_status:'insufficient',alternatives:[]}],
    matches:[],alignment:{matched:1,unmatched:1,observations:2},features:{frames:[],start_us:0,step_us:10000,spectrogram:[],spectrogram_step_us:10000,tuning_cents:null,cache_hit:false,preprocess:{pitch_scale:1},channel:{selected:0},warnings:[]}
  }}));
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  const timing=page.locator('.proposalCard[data-kind=timing]'),extra=page.locator('.proposalCard[data-kind=extra_audio]');
  await expect(timing).toContainText('0.000 с — 0.500 с → 0.300 с — 0.720 с');
  await expect(timing).toContainText('Длительности, точки и темп сохраняются');
  await expect(extra).toContainText('Оно не добавляет и не удаляет ноту автоматически');
  await expect(extra.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await timing.scrollIntoViewIfNeeded();await page.screenshot({path:resolve(folder,'stage6.12-card-preview.png')});
  expect(await (await page.request.get(`/api/v1/projects/${pid}`)).json()).toEqual(before);
});


test('structural review shows a possible omission and keeps background sounds in its own filter',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json(),id='gap-preview-fixture';
  const common={kind:'extra_audio',event_id:null,status:'pending',actionable:false,pitch_status:'insufficient'};
  await page.route(`**/api/v1/projects/${pid}/analyses`,r=>r.fulfill({json:[{id,created_at:'2026-12-14T00:00:00Z'}]}));
  await page.route(`**/api/v1/projects/${pid}/analyses/${id}?performance=true`,r=>r.fulfill({json:{
    id,project_id:pid,asset_id:before.assets[0].id,stale:false,input_revision:before.revision,warnings:[],
    config:{profile:'mono-clean',alignment:'order',fmin:65,fmax:1400,a4:440},
    proposals:[
      {...common,id:'possible-omission',time_us:1250000,reason:'Между совпавшими нотами слышна отдельная атака.',
        gap:{status:'possible_missing_draft',midi:64,start_us:1250000,end_us:1500000},alternatives:[{string:1,fret:0,midi:64}]},
      {...common,id:'tail',time_us:1680000,reason:'Самостоятельная атака не установлена.',
        gap:{status:'uncertain_audio',midi:62,start_us:1680000,end_us:1740000},alternatives:[]},
    ],
    matches:[],alignment:{matched:2,unmatched:0,observations:4},
    features:{frames:[],start_us:0,step_us:10000,spectrogram:[],spectrogram_step_us:10000,tuning_cents:null,cache_hit:false,preprocess:{pitch_scale:1},channel:{selected:0},warnings:[]}
  }}));
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  const missing=page.locator('.proposalCard[data-gap=possible_missing_draft]');
  const tail=page.locator('.proposalCard[data-gap=uncertain_audio]');
  await expect(missing).toContainText('Возможный пропуск в черновике');
  await expect(missing).toContainText('1 струна · открытая');
  await expect(missing.getByRole('button',{name:'Принять',exact:true})).toHaveCount(0);
  await expect(tail).toHaveCount(0);
  await expect(page.getByText('Звуки без уверенной атаки и звуки вне сопоставленного фрагмента (1)',{exact:false})).toBeVisible();
  await page.getByLabel('Фильтр предложений').selectOption('structure');
  await expect(tail).toContainText('Звук без уверенной атаки');
  await missing.getByRole('button',{name:'1.250 с ↗'}).click();
  await expect(page.locator('.timecode')).toContainText('1.250');
  expect(await (await page.request.get(`/api/v1/projects/${pid}`)).json()).toEqual(before);
});


test('disputed review groups one attack, plays bounded original sound and opens the source frame',async({page})=>{
  const python=resolve(process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python');
  const video=resolve(folder,'disputed-review.mp4');
  const rendered=spawnSync(python,['-m','scripts.fusion_fixture',video],{encoding:'utf8',windowsHide:true});
  expect(rendered.status,rendered.stderr).toBe(0);
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(video);
  await expect(page.locator('.mediaStrip')).toContainText('disputed-review.mp4',{timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const read=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  const before=await read(),asset=before.assets[0],id='disputed-review-fixture';
  const [first,second,third]=before.events;
  const base={event_id:first.id,time_us:650000,status:'pending',reason:'Проверочное предложение',before:first};
  const proposals=[
    {...base,id:'pitch',kind:'pitch',pitch_status:'alternatives',target_midi:64,actionable:false,manual_reviewable:true,
      alternatives:[{string:1,fret:0,midi:64,requires_pitch_confirmation:true}]},
    {...base,id:'timing',kind:'timing',pitch_status:'alternatives',target_onset_us:650000,target_offset_us:850000,actionable:true,alternatives:[]},
    {...base,id:'confirmed',kind:'pitch',event_id:second.id,time_us:1100000,pitch_status:'strong_audio',target_midi:67,actionable:true,
      alternatives:[{string:1,fret:3,midi:67}]},
  ];
  const segments=[
    {event_id:first.id,onset_us:650000,path_conflict:false,candidates:[],visual:{weight:.5,reason:'Рука около открытой позиции'}},
    {event_id:third.id,onset_us:1350000,path_conflict:true,candidates:[],visual:{
      weight:.5,reason:'Область руки у атаки',conflict:true,
      contact:{status:'possible',time_us:1370000,occluded_strings:[1],candidates:[{string:1,physical_fret:5}]},
    }},
  ];
  await page.route(`**/api/v1/projects/${pid}/analyses`,r=>r.fulfill({json:[{id,created_at:'2026-12-14T00:00:00Z'}]}));
  await page.route(`**/api/v1/projects/${pid}/analyses/${id}?performance=true`,r=>r.fulfill({json:{
    id,project_id:pid,asset_id:asset.id,stale:false,input_revision:before.revision,warnings:[],
    range:{start_us:500000,end_us:1800000},config:{profile:'mono-clean',alignment:'order',fmin:65,fmax:1400,a4:440},proposals,
    matches:[{event_id:first.id,midi:64,onset_us:650000,offset_us:850000},{event_id:third.id,midi:71,onset_us:1350000,offset_us:1600000}],
    fusion:{mode:'auto',video_asset_id:asset.id,visual_segments:2,segments,paths:[]},
    alignment:{matched:3,unmatched:0,observations:3},
    features:{frames:[],start_us:500000,step_us:10000,spectrogram:[],spectrogram_step_us:10000,tuning_cents:null,cache_hit:false,preprocess:{pitch_scale:1},channel:{selected:0},warnings:[]}
  }}));
  await page.getByRole('button',{name:'Проверить исполнение',exact:true}).click();
  await expect(page.getByLabel('Фильтр предложений')).toHaveValue('disputed');
  const listen=page.getByRole('group',{name:'Прослушивание спорного места'});
  const play=listen.getByRole('button',{name:'Прослушать фрагмент'});
  const nav=page.getByRole('region',{name:'Навигация по предложениям'});
  const audio=page.locator('audio');
  await expect(nav.getByText('1 из 2')).toBeVisible();
  await expect(page.locator('.proposalCard')).toHaveCount(2);
  await expect(page.getByRole('region',{name:'Свидетельства спорного места'})).toContainText('E4');
  await expect(listen).toContainText('0.500–1.000 с · оригинал');
  await expect(page.locator('.proposalCard[data-kind=pitch]').getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await page.getByRole('button',{name:'Повтор участка',exact:true}).click();
  await page.getByLabel('Источник звучания',{exact:true}).selectOption('tab');
  await play.click();
  await expect(audio).toHaveJSProperty('paused',false);
  await expect(play).toBeVisible();
  await expect(audio).toHaveJSProperty('paused',true);
  await expect.poll(async()=>Number(await page.getByRole('slider',{name:/Звуковая волна/}).getAttribute('aria-valuenow'))).toBeCloseTo(1,2);
  await expect(page.getByLabel('Источник звучания',{exact:true})).toHaveValue('tab');
  await expect(page.getByRole('button',{name:'Повтор участка',exact:true})).toHaveAttribute('aria-pressed','true');

  await listen.getByRole('checkbox',{name:'Повторять фрагмент'}).check();
  const restarts=await audio.evaluateHandle(el=>{
    const times:number[]=[];
    el.addEventListener('seeked',()=>times.push((el as HTMLAudioElement).currentTime));
    return times;
  });
  await play.click();
  await expect.poll(async()=>(await restarts.jsonValue()).filter(t=>Math.abs(t-.5)<.03).length).toBeGreaterThanOrEqual(2);
  await nav.getByRole('button',{name:'Следующее предложение'}).click();
  await expect(audio).toHaveJSProperty('paused',true);
  await expect(nav.getByText('2 из 2')).toBeVisible();
  await expect(page.locator('.proposalCard')).toHaveCount(0);
  const evidence=page.getByRole('region',{name:'Свидетельства спорного места'});
  await expect(evidence).toContainText('Путь аппликатуры расходится');
  const frame=page.waitForResponse(r=>r.url().includes(`/assets/${asset.id}/frame?`));
  await evidence.getByRole('button',{name:'Показать исходный кадр'}).click();
  expect((await frame).ok()).toBe(true);
  await expect.poll(()=>evidence.getByRole('img',{name:'Кадр возможного прижатия'}).evaluate(img=>(img as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
  await evidence.getByRole('button',{name:'Отметить место просмотренным'}).click();
  await expect(nav.getByText('1 из 1')).toBeVisible();
  expect(await read()).toEqual(before);
});

test('phrase review keeps clear notes out of the queue and applies only the selected preview change',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const snapshot=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  await expect.poll(async()=> (await snapshot()).assets[0]?.status).toBe('ready');
  const before=await snapshot(), id='phrase-review-fixture';
  const chosen={midi:64,string:1,fret:0};
  const option={midi:65,string:1,fret:1};
  const pulse={observation_id:'obs-0',onset_us:300000,offset_us:600000,selected:chosen,reasons:['pitch'],alternatives:[option]};
  const missing={observation_id:'obs-3',onset_us:1700000,offset_us:1900000,selected:null,reasons:['missing'],alternatives:[]};
  const preview={
    score_json:before.score.score_json, note_count:4, excluded_count:1, bar_count:1,
    subdivision:16,bpm:120,tempo_source:'estimated',addresses:{},
    anchors:[{beat:{num:0,den:1},time_us:300000},{beat:{num:4,den:1},time_us:2300000}],
    review_points:[pulse,missing],
  };
  await page.route(`**/api/v1/projects/${pid}/analyses`,route=>route.fulfill({json:[{id}]}));
  await page.route(`**/api/v1/projects/${pid}/analyses/${id}?performance=true`,route=>route.fulfill({json:{
    id,project_id:pid,asset_id:before.assets[0].id,stale:false,input_revision:before.revision,warnings:[],
    transcription:{status:'provisional',notes:[{}],excluded:[]},
    config:{profile:'mono-clean',alignment:'order',fmin:65,fmax:1400,a4:440},proposals:[],matches:[],
    alignment:{matched:4,unmatched:0,observations:5},
    features:{frames:[],start_us:0,step_us:10000,spectrogram:[],spectrogram_step_us:10000,tuning_cents:null,cache_hit:false,preprocess:{pitch_scale:1},channel:{selected:0},warnings:[]}
  }}));
  const decisions:unknown[]=[];
  let saved={...preview,version:'0',reviewed:[] as string[],choices:[] as ({observation_id:string}&typeof option)[],
    project_revision:before.revision,can_apply:false};
  await page.route(`**/api/v1/projects/${pid}/analyses/${id}/phrase-preview`,async route=>{
    if(route.request().method()==='POST'){
      const decision=route.request().postDataJSON();
      decisions.push({observation_id:decision.observation_id,choice:decision.choice});
      const choices=saved.choices.filter(c=>c.observation_id!==decision.observation_id);
      if(decision.choice)choices.push({...decision.choice,observation_id:decision.observation_id});
      saved={...saved,version:String(decisions.length),choices,reviewed:[...new Set([...saved.reviewed,decision.observation_id])]};
    }
    await route.fulfill({json:saved});
  });
  await page.getByRole('button',{name:'Проверить исполнение',exact:true}).click();
  const review=page.getByRole('region',{name:'Спорные места партии'});
  await expect(review).toContainText('Проверить 2 из 2');
  await expect(review.getByRole('checkbox')).toHaveCount(0);
  await review.getByRole('combobox',{name:'Вариант в предпросмотре',exact:true}).selectOption('0');
  await review.getByRole('button',{name:'Заменить в предпросмотре',exact:true}).click();
  await expect(review).toContainText('Проверить 1 из 2');
  expect(decisions).toEqual([{observation_id:'obs-0',choice:option}]);
  // Leaving the analysis page used to unmount and erase both the selected
  // alternative and the reviewed flag. The backend now owns the decisions.
  await page.getByRole('button',{name:'Ноты',exact:true}).click();
  await page.getByRole('button',{name:'Проверить исполнение',exact:true}).click();
  await expect(review).toContainText('Проверить 1 из 2');
  await review.getByRole('button',{name:'Показать проверенные',exact:true}).click();
  await expect(review).toContainText('F4 · 1 струна · 1 лад');
  await page.reload();
  await page.getByRole('button',{name:'Проверить исполнение',exact:true}).click();
  await expect(review).toContainText('Проверить 1 из 2');
  await review.getByRole('button',{name:'Отметить просмотренным',exact:true}).click();
  await expect(review).toContainText('Проверить 0 из 2');
  await review.getByRole('button',{name:'Показать проверенные',exact:true}).click();
  await expect(review).toContainText('F4 · 1 струна · 1 лад');
  await review.getByRole('button',{name:'Вернуть исходный вариант',exact:true}).click();
  await expect(review).toContainText('E4 · 1 струна · открытая');
  expect(decisions).toEqual([{observation_id:'obs-0',choice:option},{observation_id:'obs-3',choice:null},{observation_id:'obs-0',choice:null}]);
  expect(await snapshot()).toEqual(before);
});


test('applying the displayed recognized score updates the saved project and enables its export',async({page})=>{
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'ui-draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'ui-audio.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('ui-audio.wav',{timeout:120000});
  const read=async()=>await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  await expect.poll(async()=> (await read()).assets[0]?.status).toBe('ready');
  const before=await read();
  await page.getByRole('button',{name:'Проверить исполнение',exact:true}).click();
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const apply=page.getByRole('button',{name:'Применить партию к дорожке',exact:true});
  await expect(apply).toBeEnabled({timeout:120000});
  await expect(page.locator('.scorePanel .notation')).toHaveCount(1);
  const analyses=await (await page.request.get(`/api/v1/projects/${pid}/analyses`)).json();
  const preview=await (await page.request.get(`/api/v1/projects/${pid}/analyses/${analyses.at(-1).id}/phrase-preview`)).json();
  await page.locator('.exportMenu summary').click();
  await expect(page.getByRole('button',{name:'Guitar Pro · .gp',exact:true})).toBeDisabled();
  await page.locator('.exportMenu summary').click();
  await apply.click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  const after=await read();
  expect(after.score.score_json).toBe(preview.score_json);
  expect(after.events.filter((event:{track:number})=>event.track!==after.selected_track))
    .toEqual(before.events.filter((event:{track:number})=>event.track!==before.selected_track));
  await page.locator('.exportMenu summary').click();
  const download=page.waitForEvent('download');
  await page.getByRole('button',{name:'Guitar Pro · .gp',exact:true}).click();
  expect((await download).suggestedFilename()).toMatch(/-corrected\.gp$/);
  await page.reload();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible();
  expect((await read()).score.score_json).toBe(preview.score_json);
});
