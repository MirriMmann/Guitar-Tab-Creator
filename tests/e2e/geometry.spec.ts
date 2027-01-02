import {test,expect} from '@playwright/test';
import type {Page} from '@playwright/test';
import {spawnSync} from 'node:child_process';
import {mkdirSync,readFileSync} from 'node:fs';
import {resolve} from 'node:path';

const folder=resolve('artifacts/stage3'),video=resolve(folder,'ui-board.mp4');
let truth:{truth:{pts_us:number;matrix:number[][]}[]};
test.beforeAll(()=>{
  mkdirSync(folder,{recursive:true});
  const python=resolve(process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python');
  const r=spawnSync(python,['scripts/vision_fixture.py',video],{encoding:'utf8',windowsHide:true});expect(r.status,r.stderr).toBe(0);
  truth=JSON.parse(readFileSync(video.replace('.mp4','.json'),'utf8'));
});

async function mark(page:Page,index:number){
  const svg=page.getByLabel('Разметка ладов на кадре'),box=(await svg.boundingBox())!;
  const h=truth.truth[index].matrix;
  const project=(f:number,y:number)=>{const x=1-2**(-f/12),d=h[2][0]*x+h[2][1]*y+h[2][2];return [(h[0][0]*x+h[0][1]*y+h[0][2])/d,(h[1][0]*x+h[1][1]*y+h[1][2])/d];};
  for(const f of [0,6,12]){
    await expect(page.getByLabel('Номер размечаемого лада',{exact:true})).toHaveValue(String(f));
    for(const y of [0,1]){const p=project(f,y);await svg.click({position:{x:p[0]*box.width,y:p[1]*box.height}});}
    if(f===6){await expect(page.locator('.previewGrid text')).toHaveCount(7);await expect(page.getByLabel('Тип разметки')).toHaveValue('fit');}
  }
  await expect(page.locator('.previewGrid text')).toHaveCount(13);
  // A held-out line checks the whole grid and can be explicitly promoted to a fit.
  await page.getByLabel('Тип разметки').selectOption('check');
  await page.getByLabel('Номер размечаемого лада',{exact:true}).fill('9');
  for(const y of [0,1]){const p=project(9,y);await svg.click({position:{x:p[0]*box.width,y:p[1]*box.height}});}
  await expect(page.getByRole('button',{name:'Сохранить ключевой кадр',exact:true})).toBeEnabled();
  await page.getByLabel('Назначение лада 9',{exact:true}).selectOption('fit');
  await expect(page.getByRole('button',{name:'Сохранить ключевой кадр',exact:true})).toBeEnabled();
  await page.getByLabel('Назначение лада 9',{exact:true}).selectOption('check');
  await expect(page.getByRole('button',{name:'Сохранить ключевой кадр',exact:true})).toBeEnabled();
  await page.getByRole('button',{name:'Проверить сетку',exact:true}).click();
  await expect(page.getByRole('button',{name:'Сохранить ключевой кадр',exact:true})).toBeEnabled();
  await page.getByRole('button',{name:'Сохранить ключевой кадр',exact:true}).click();
  await expect(page.locator('dialog')).not.toBeVisible();
}

test('fretboard calibration, loss, keyframe recovery, history and stale overlay',async({page})=>{
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve('tests/fixtures/stage0/reference.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible();
  await page.locator('input[type=file]').nth(1).setInputFiles(video);
  await expect(page.locator('.mediaStrip')).toContainText('ui-board.mp4',{timeout:120000});
  // With no audio track the timeline still spans the actual 70-frame clip.
  await expect(page.locator('.waveform')).toHaveAttribute('aria-valuemax', '3.5');
  await page.getByRole('button',{name:'Гриф',exact:true}).click();
  await page.getByRole('button',{name:'Разметить текущий кадр',exact:true}).click();await mark(page,0);
  await expect(page.locator('.keyframeList article')).toHaveCount(1);
  await page.getByRole('button',{name:'Отследить гриф на участке',exact:true}).click();
  await expect(page.locator('.neckPanel .analysisSummary')).toBeVisible({timeout:120000});
  await expect(page.locator('.neckPanel .analysisSummary')).toContainText('Исходное видео: 70 кадров; на участке: 70');
  await expect(page.locator('.neckPanel .analysisSummary')).toContainText('15 кадров/с + ключи и границы');
  await expect(page.locator('.neckPanel .analysisSummary')).toContainText('% проверенных кадров');
  await expect(page.locator('.neckPanel .analysisSummary')).toContainText('% времени участка');
  const history=page.getByLabel('Сохранённый трекинг'),first=await history.inputValue();
  await page.getByRole('button',{name:'Отследить гриф на участке',exact:true}).click();
  await expect(page.locator('.trackingJob')).toContainText('использован кэш',{timeout:120000});
  await expect(history).not.toHaveValue(first);
  await expect(page.locator('.neckPanel .analysisSummary')).toContainText('результат из кэша');
  // Selecting an earlier run must not pin the display to it after the next launch.
  await history.selectOption(first);
  await expect(page.locator('.neckPanel .analysisSummary')).toContainText('новый расчёт');
  await page.getByRole('button',{name:'Отследить гриф на участке',exact:true}).click();
  await expect(history.locator('option')).toHaveCount(3,{timeout:120000});
  await expect(history).not.toHaveValue(first);
  await expect(page.locator('.neckPanel .analysisSummary')).toContainText('результат из кэша');
  await expect(page.getByLabel('Сетка грифа',{exact:true})).toBeVisible();
  await page.locator('.lossList button').first().click();
  await expect(page.getByLabel('Сетка грифа',{exact:true})).toHaveCount(0);
  await expect(page.locator('.gridState.lost')).toContainText('отключена');
  // The deliberately blank interval starts at 1.5 s; the second key is 2.0 s.
  for(let i=0;i<10;i++)await page.getByRole('button',{name:'Следующий кадр',exact:true}).click();
  await page.getByRole('button',{name:'Разметить текущий кадр',exact:true}).click();
  const heading=await page.locator('.calibrationHeading').innerText();const pts=Number(heading.match(/PTS\s+([\d.]+)/)![1]);
  await mark(page,Math.round(pts*20));
  await expect(page.locator('.neckPanel')).toContainText('Сетка отключена; повторите трекинг.');
  await page.getByRole('button',{name:'Отследить гриф на участке',exact:true}).click();
  await expect(page.locator('.neckPanel')).not.toContainText('Сетка отключена; повторите трекинг.',{timeout:120000});
  await expect(page.getByLabel('Сетка грифа',{exact:true})).toBeVisible();
  await page.reload();await page.getByRole('button',{name:'Гриф',exact:true}).click();
  await expect(page.locator('.keyframeList article')).toHaveCount(2);
  await page.locator('.keyframeList article').first().getByRole('button',{name:'Изменить',exact:true}).click();
  await expect(page.getByLabel('Назначение лада 6',{exact:true})).toHaveValue('fit');
  await expect(page.getByLabel('Назначение лада 9',{exact:true})).toHaveValue('check');
  await expect(page.locator('.previewGrid text')).toHaveCount(13);
  await page.getByLabel('Закрыть разметку').click();
  await page.locator('.keyframeList article').last().getByRole('button',{name:'Удалить',exact:true}).click();
  await expect(page.locator('.neckPanel')).toContainText('Сетка отключена; повторите трекинг.');
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect(page.locator('.keyframeList article')).toHaveCount(2);
  await expect(page.locator('.neckPanel')).not.toContainText('Сетка отключена; повторите трекинг.');
  await page.screenshot({path:resolve(folder,'geometry-review.png'),fullPage:true});
});
