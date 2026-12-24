import {test,expect} from '@playwright/test';
import {spawnSync} from 'node:child_process';
import {mkdirSync} from 'node:fs';
import {resolve} from 'node:path';

const folder=resolve('artifacts/stage5');
test.beforeAll(()=>{
  mkdirSync(folder,{recursive:true});
  const python=resolve(process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python');
  const pcm=spawnSync(python,['-m','scripts.expressive_fixture',resolve(folder,'bend.wav')],{encoding:'utf8',windowsHide:true});expect(pcm.status,pcm.stderr).toBe(0);
  const gp=spawnSync(process.execPath,['scripts/create-audio-fixture.mjs',resolve(folder,'expressive.gp'),'--expressive'],{encoding:'utf8'});expect(gp.status,gp.stderr).toBe(0);
});

test('continuous bend review, guarded rhythm alternatives, export and undo',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve(folder,'expressive.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('0');
  const times=[[.3,1.3],[1.5,1.92],[2,2.42],[2.5,2.92]];
  for(let i=0;i<4;i++){
    await page.locator('.noteRow').nth(i).click();await page.getByLabel('Начало ноты').fill(String(times[i][0]));await page.getByLabel('Конец ноты').fill(String(times[i][1]));
    await page.getByRole('button',{name:'Применить правку',exact:true}).click();await expect(page.getByLabel('Начало ноты')).toHaveValue(times[i][0].toFixed(3));
  }
  await page.locator('input[type=file]').nth(1).setInputFiles(resolve(folder,'bend.wav'));
  await expect(page.locator('.mediaStrip')).toContainText('bend.wav',{timeout:120000});
  await page.getByRole('button',{name:'Аудиосверка',exact:true}).click();await page.getByLabel('Кандидаты техник').check();
  await page.getByRole('button',{name:'Анализировать участок',exact:true}).click();
  const technique=page.locator('.proposalCard[data-kind=technique]');
  await expect(technique).toHaveCount(1,{timeout:120000});await expect(technique.getByLabel('Измеренная кривая высоты')).toBeVisible();
  await expect(technique.getByRole('button',{name:'Подтвердить технику'})).toBeDisabled();
  await technique.getByLabel('Представление техники').selectOption('notation');await technique.getByRole('button',{name:'Подтвердить технику'}).click();
  await page.getByLabel('Фильтр предложений').selectOption('all');await expect(technique).toContainText('ПРИНЯТО ВРУЧНУЮ');
  await page.getByRole('button',{name:'Ритм',exact:true}).click();
  await expect(page.getByLabel('Оценить BPM и начало по атакам')).toBeChecked();
  const pendingPlan=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/rhythm/preview'));
  await page.getByRole('button',{name:'Предпросмотр ритма'}).click();
  const planResponse=await pendingPlan;expect(planResponse.ok(),await planResponse.text()).toBeTruthy();
  const plan=await planResponse.json();
  expect(plan.auto_grid).toBe(true);expect(plan.stale).toBe(false);
  expect(Number.isFinite(plan.grid.bpm)).toBe(true);
  const variants=page.getByLabel('Вариант ритма');
  await expect(variants).toBeVisible({timeout:120000});
  expect(await variants.locator('option').count()).toBeGreaterThanOrEqual(3);
  // The same bend can fit its acoustic duration but cannot be extended
  // across a notated duration split without redistributing its curve.
  const blocked=plan.variants.findIndex((v:{subdivision:number;sustain:string})=>v.subdivision===16&&v.sustain==='next');
  const allowed=plan.variants.findIndex((v:{subdivision:number;sustain:string})=>v.subdivision===16&&v.sustain==='acoustic');
  expect(blocked).toBeGreaterThanOrEqual(0);expect(allowed).toBeGreaterThanOrEqual(0);
  expect(plan.variants[blocked].actionable).toBe(false);
  expect(plan.variants[blocked].blocked_reason).toContain('Бенд пересекает разбиение длительности');
  expect(plan.variants[allowed].actionable).toBe(true);
  const apply=page.getByRole('button',{name:'Применить выбранный ритм'});
  await variants.selectOption(String(blocked));
  await expect(page.getByText(plan.variants[blocked].blocked_reason,{exact:true})).toBeVisible();
  await expect(apply).toBeDisabled();
  await variants.selectOption(String(allowed));
  await expect(apply).toBeEnabled();
  await apply.click();
  await expect(page.locator('.diagnostics')).toHaveCount(0);await expect(page.getByText('План ритма устарел.',{exact:false})).toBeVisible();
  await page.locator('.exportMenu summary').click();const download=page.waitForEvent('download');await page.getByRole('button',{name:'Guitar Pro · .gp',exact:true}).click();await (await download).saveAs(resolve(folder,'ui-expression-rhythm.gp'));
  await page.reload();await page.getByRole('button',{name:'Ритм',exact:true}).click();await expect(page.getByLabel('Темп сетки')).toHaveValue(String(plan.grid.bpm));
  await page.getByRole('button',{name:'Отменить',exact:true}).click();await expect(page.getByText('План ритма устарел.',{exact:false})).toHaveCount(0);
  await page.getByRole('button',{name:'Ноты',exact:true}).click();await expect(page.locator('.noteRow')).toHaveCount(4);
  await page.screenshot({path:resolve(folder,'expression-rhythm.png'),fullPage:true});
});
