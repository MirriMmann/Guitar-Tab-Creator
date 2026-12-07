import {test,expect} from '@playwright/test';
import {mkdirSync,readFileSync} from 'node:fs';
import {resolve} from 'node:path';

test('whole project backup, independent restore, history and private diagnostics work offline',async({page})=>{
  const folder=resolve('artifacts/stage6');mkdirSync(folder,{recursive:true});
  const external:string[]=[];
  page.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith('http://127.0.0.1:8766/'))external.push(r.url());});
  await page.route(/^https?:\/\/(?!127\.0\.0\.1:8766\/)/,r=>r.abort());
  await page.goto('/');await page.locator('input[type=file]').first().setInputFiles(resolve('tests/fixtures/stage0/reference.gp'));
  const fret=page.getByRole('spinbutton',{name:'Лад',exact:true});await expect(fret).toHaveValue('0');
  await fret.fill('4');await page.getByRole('button',{name:'Применить правку',exact:true}).click();await expect(fret).toHaveValue('4');
  await page.getByRole('button',{name:'Файлы',exact:true}).click();
  let download=page.waitForEvent('download');await page.getByRole('button',{name:'Скачать проект целиком'}).click();
  const backup=resolve(folder,'ui-project.gtrproject');await (await download).saveAs(backup);
  const first=(await page.request.get('/api/v1/projects')).json();
  await page.getByLabel('Резервная копия проекта').setInputFiles(backup);
  await expect(page.getByText('Проект восстановлен отдельной копией. История сохранена.')).toBeVisible();
  expect((await (await page.request.get('/api/v1/projects')).json()).length).toBe((await first).length+1);
  await page.getByRole('button',{name:'Ноты',exact:true}).click();await expect(fret).toHaveValue('4');
  await page.getByRole('button',{name:'Отменить',exact:true}).click();await expect(fret).toHaveValue('0');
  await page.reload();await expect(fret).toHaveValue('0');
  await page.getByRole('button',{name:'Файлы',exact:true}).click();await page.getByText('О приложении и диагностике',{exact:true}).click();
  download=page.waitForEvent('download');await page.getByRole('button',{name:'Скачать диагностику'}).click();
  const diagnostic=resolve(folder,'ui-diagnostics.json');await (await download).saveAs(diagnostic);
  const data=JSON.parse(readFileSync(diagnostic,'utf8'));expect(data.telemetry).toBe(false);expect(data.version).toBe('0.6.0-preview.1');expect(data).not.toHaveProperty('projects');
  expect(external).toEqual([]);await page.screenshot({path:resolve(folder,'backup-restored.png'),fullPage:true});
});
