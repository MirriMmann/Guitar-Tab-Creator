import {test,expect} from '@playwright/test';
import {spawnSync} from 'node:child_process';
import {mkdirSync,readFileSync} from 'node:fs';
import {resolve} from 'node:path';

const folder=resolve('artifacts/stage4'),video=resolve(folder,'joint.mp4');
let matrix:number[][];
test.beforeAll(()=>{
  mkdirSync(folder,{recursive:true});
  const python=resolve(process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python');
  const clip=spawnSync(python,['-m','scripts.fusion_fixture',video],{encoding:'utf8',windowsHide:true});expect(clip.status,clip.stderr).toBe(0);
  matrix=JSON.parse(readFileSync(video.replace('.mp4','.json'),'utf8')).truth[0].matrix;
  const gp=spawnSync(process.execPath,['scripts/create-audio-fixture.mjs',resolve(folder,'draft.gp')],{encoding:'utf8'});expect(gp.status,gp.stderr).toBe(0);
});

test('paired manual hand fusion, alternative paths, stale protection and explicit review',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(video);
  await expect(page.locator('.mediaStrip')).toContainText('joint.mp4',{timeout:120000});
  await page.getByRole('button',{name:'Гриф',exact:true}).click();
  await page.getByRole('button',{name:'Разметить текущий кадр',exact:true}).click();
  const svg=page.getByLabel('Разметка ладов на кадре'),box=(await svg.boundingBox())!;
  for(const f of [0,12]){
    await page.getByLabel('Номер размечаемого лада',{exact:true}).fill(String(f));
    for(const y of [0,1]){const x=1-2**(-f/12),d=matrix[2][0]*x+matrix[2][1]*y+matrix[2][2];await svg.click({position:{x:(matrix[0][0]*x+matrix[0][1]*y+matrix[0][2])/d*box.width,y:(matrix[1][0]*x+matrix[1][1]*y+matrix[1][2])/d*box.height}});}
  }
  await expect(page.getByRole('button',{name:'Сохранить ключевой кадр',exact:true})).toBeEnabled();
  await page.getByRole('button',{name:'Проверить сетку',exact:true}).click();
  await page.getByRole('button',{name:'Сохранить ключевой кадр',exact:true}).click();
  await page.getByRole('button',{name:'Отследить гриф на участке',exact:true}).click();
  await expect(page.locator('.neckPanel .analysisSummary')).toBeVisible({timeout:120000});
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await expect(page.getByLabel('Источники анализа')).toHaveValue('off');
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const proposal=page.locator('.proposalCard[data-kind=pitch]');
  await expect(proposal).toContainText('F♯4 → E4',{timeout:120000});
  await page.getByLabel('Источники анализа').selectOption('manual');
  await page.getByLabel('Рука конец').fill('3.5');await page.getByLabel('Рука последний лад').fill('12');
  await page.getByRole('button',{name:'Сохранить область',exact:true}).click();
  await expect(page.locator('.handRanges .proposalCard')).toHaveCount(1);
  await expect(page.getByLabel('Ручная область руки',{exact:true})).toBeVisible();
  await expect(page.getByText('Входы изменились после анализа.',{exact:false})).toHaveCount(0);
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  await expect(page.getByLabel('Вариант пути')).toBeVisible({timeout:120000});
  await expect(page.getByLabel('Вариант пути').locator('option')).toHaveCount(3);
  await expect(page.locator('.analysisSummary')).toContainText('из кэша');
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await page.getByLabel('Вариант пути').selectOption('1');
  await page.getByRole('button',{name:'Удалить область',exact:true}).click();
  await expect(page.getByText('Входы изменились после анализа.',{exact:false})).toBeVisible();
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect(page.getByText('Входы изменились после анализа.',{exact:false})).toHaveCount(0);
  await proposal.getByLabel('Аппликатура предложения').selectOption('0');
  await proposal.getByRole('button',{name:'Принять',exact:true}).click();
  await page.getByLabel('Фильтр предложений').selectOption('all');
  await expect(proposal).toContainText('ПРИНЯТО ВРУЧНУЮ');
  await page.reload();await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await expect(page.getByLabel('Вариант пути')).toBeVisible();
  await page.getByLabel('Фильтр предложений').selectOption('all');await expect(proposal).toContainText('ПРИНЯТО ВРУЧНУЮ');
  await page.screenshot({path:resolve(folder,'fusion-review.png'),fullPage:true});
});


test('automatic hand analysis is explicit, preserves baseline candidates and reports unknown contact',async({page})=>{
  const python=resolve(process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python');
  const automatic=resolve(folder,'automatic-joint.mp4');
  const clip=spawnSync(python,['-m','scripts.fusion_fixture',automatic,'--automatic-hand'],{encoding:'utf8',windowsHide:true});expect(clip.status,clip.stderr).toBe(0);
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'draft.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('2');
  await page.locator('input[type=file]').nth(1).setInputFiles(automatic);
  await expect(page.locator('.mediaStrip')).toContainText('automatic-joint.mp4',{timeout:120000});
  await page.getByRole('button',{name:'Гриф',exact:true}).click();
  await page.getByRole('button',{name:'Разметить текущий кадр',exact:true}).click();
  const svg=page.getByLabel('Разметка ладов на кадре'),box=(await svg.boundingBox())!;
  for(const f of [0,12]){
    await page.getByLabel('Номер размечаемого лада',{exact:true}).fill(String(f));
    for(const y of [0,1]){const x=1-2**(-f/12),d=matrix[2][0]*x+matrix[2][1]*y+matrix[2][2];await svg.click({position:{x:(matrix[0][0]*x+matrix[0][1]*y+matrix[0][2])/d*box.width,y:(matrix[1][0]*x+matrix[1][1]*y+matrix[1][2])/d*box.height}});}
  }
  await page.getByRole('button',{name:'Сохранить ключевой кадр',exact:true}).click();
  await page.getByRole('button',{name:'Отследить гриф на участке',exact:true}).click();
  await expect(page.locator('.neckPanel .analysisSummary')).toBeVisible({timeout:120000});
  const pid=await page.evaluate(()=>localStorage.getItem('lastProject'));
  const before=await (await page.request.get(`/api/v1/projects/${pid}`)).json();
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await expect(page.getByLabel('Источники анализа')).toHaveValue('off');
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const proposal=page.locator('.proposalCard[data-kind=pitch]');
  await expect(proposal).toContainText('F♯4 → E4',{timeout:120000});
  const baselineOptions=await proposal.getByLabel('Аппликатура предложения').locator('option').allTextContents();
  await page.getByLabel('Источники анализа').selectOption('auto');
  await expect(page.locator('.handRanges')).toHaveCount(0);
  await expect(page.getByText('Экспериментальная оценка области руки по цвету и краям грифа.',{exact:false})).toBeVisible();
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  await expect(page.locator('.fingeringPaths')).toContainText('Контакт пальца не подтверждён',{timeout:120000});
  await expect(page.locator('.analysisSummary')).toContainText('из кэша');
  expect((await proposal.getByLabel('Аппликатура предложения').locator('option').allTextContents()).sort()).toEqual(baselineOptions.sort());
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  const fingering=page.locator('.proposalCard[data-kind=fingering]').first();
  await fingering.getByLabel('Аппликатура предложения').selectOption('0');
  await expect(fingering).toContainText('АППЛИКАТУРА НЕ ПОДТВЕРЖДЕНА');
  await expect(fingering.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  await fingering.getByLabel('Подтверждение аппликатуры',{exact:true}).check();
  await expect(fingering.getByRole('button',{name:'Принять',exact:true})).toBeEnabled();
  const after=await (await page.request.get(`/api/v1/projects/${pid}`)).json();expect(after).toEqual(before);
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  await expect(page.locator('.fingeringPaths')).toContainText('кадров · из кэша',{timeout:120000});
  await page.reload();await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  await expect(page.locator('.fingeringPaths')).toContainText('Контакт пальца не подтверждён');
  await expect(page.locator('.analysisSummary').first()).toContainText('Источники результата: звук + видео · автоматическая область');
  await page.screenshot({path:resolve(folder,'automatic-review.png'),fullPage:true});
  // Simulate a visible tip to verify display and seek independently of the real-video detector.
  await page.route(/\/api\/v1\/projects\/[^/]+\/analyses\/[^/?]+\?performance=true$/, async route=>{
    const response=await route.fetch();
    const analysis=await response.json();
    if(analysis.fusion?.segments.length){
      analysis.fusion.segments[0].visual.contact={
        status:'possible',time_us:1_234_000,occluded_strings:[1],
        candidates:[{string:1,physical_fret:5}],
      };
      analysis.fusion.automatic_hand.summary.contact_possible_frames=2;
    }
    await route.fulfill({response,json:analysis});
  });
  await page.reload();
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();
  const frame=page.getByRole('button',{name:'Кадр 1.234 с',exact:true});
  await expect(frame).toBeVisible();
  await expect(page.locator('.fingeringPaths')).toContainText('Возможное прижатие — 1 струна · 5 физ. лад');
  await frame.click();
  await expect(page.locator('.timecode')).toContainText('1.234');
  await expect(proposal.getByRole('button',{name:'Принять',exact:true})).toBeDisabled();
  expect(await (await page.request.get(`/api/v1/projects/${pid}`)).json()).toEqual(before);

});
