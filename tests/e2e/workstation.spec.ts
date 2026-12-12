import { test, expect } from '@playwright/test';
import { spawnSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
const require=createRequire(import.meta.url);
const clip=resolve('artifacts/stage1/synthetic.mp4');

test.beforeAll(()=>{
  mkdirSync(resolve('artifacts/stage1'),{recursive:true});
  const result=spawnSync(require('@ffmpeg-installer/ffmpeg').path,[
    '-v','error','-nostdin','-y','-f','lavfi','-i','testsrc=size=320x180:rate=20',
    '-f','lavfi','-i','sine=frequency=440:sample_rate=44100','-t','6','-c:v','libx264',
    '-pix_fmt','yuv420p','-c:a','aac','-shortest',clip,
  ],{encoding:'utf8'});
  expect(result.status,result.stderr).toBe(0);
});

test('manual edit, history, reopening, synchronization and checked export',async({page})=>{
  const external:string[]=[];page.on('request',r=>{if(!r.url().startsWith('http://127.0.0.1:8766')&&!r.url().startsWith('blob:'))external.push(r.url());});
  await page.goto('/');
  await page.locator('input[type=file]').first().setInputFiles(resolve('tests/fixtures/stage0/reference.gp'));
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('0');
  await expect(page.locator('.notation svg').first()).toBeVisible();
  await page.getByRole('spinbutton',{name:'Лад',exact:true}).fill('3');
  await page.getByRole('button',{name:'Применить правку',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('3');
  await page.getByRole('button',{name:'Отменить',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('0');
  await page.getByRole('button',{name:'Повторить',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('3');
  await page.reload();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toHaveValue('3');
  await page.getByRole('button',{name:'Синхронизация',exact:true}).click();
  await page.getByLabel('Доля точки').fill('0');await page.getByLabel('Время точки').fill('1.25');
  await page.getByRole('button',{name:'Добавить точку',exact:true}).click();
  await expect(page.locator('.anchorList')).toContainText('1.250');
  await page.getByRole('button',{name:'Ноты',exact:true}).click();
  await expect(page.getByLabel('Начало ноты')).toHaveValue('1.250');
  await page.getByText('Закрепить поля для будущего анализа',{exact:true}).click();
  await page.locator('.locks').getByLabel('Лад',{exact:true}).check();
  await page.getByRole('button',{name:'Применить правку',exact:true}).click();
  await page.reload();
  await page.getByText('Закрепить поля для будущего анализа',{exact:true}).click();
  await expect(page.locator('.locks').getByLabel('Лад',{exact:true})).toBeChecked();
  await page.locator('.exportMenu summary').click();
  const download=page.waitForEvent('download');await page.getByRole('button',{name:'Guitar Pro · .gp',exact:true}).click();
  const file=await download;await file.saveAs(resolve('artifacts/stage1/ui-corrected.gp'));
  expect(await file.failure()).toBeNull();
  expect(external).toEqual([]);
  await page.screenshot({path:'artifacts/stage1/manual-workspace.png',fullPage:true});
});

test('media preparation, real PTS frame navigation, audio transport, loop and cancellation',async({page})=>{
  await page.goto('/');await page.getByRole('button',{name:'Учебный проект',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible();
  await page.locator('input[type=file]').nth(1).setInputFiles(clip);
  await expect(page.locator('.videoCaption')).toContainText('ПРОКСИ',{timeout:120000});
  await expect(page.locator('.mediaStrip')).toContainText('исходных кадров');
  await page.getByRole('button',{name:'Следующий кадр',exact:true}).click();
  await expect(page.getByAltText('Исходный кадр по PTS')).toBeVisible();
  await expect.poll(()=>page.getByAltText('Исходный кадр по PTS').evaluate((el:HTMLImageElement)=>el.naturalWidth)).toBe(320);
  await page.getByRole('button',{name:'Воспроизвести',exact:true}).click();
  await expect(page.getByRole('button',{name:'Пауза',exact:true})).toBeVisible();
  await expect.poll(()=>page.locator('.timecode').innerText()).not.toContain('0.000');
  await page.getByRole('button',{name:'Пауза',exact:true}).click();
  for(const mode of ['tab','both']){
    await page.getByLabel('Источник звучания').selectOption(mode);
    const before=await page.locator('.timecode').innerText();
    await page.getByRole('button',{name:'Воспроизвести',exact:true}).click();
    await expect(page.getByRole('button',{name:'Пауза',exact:true})).toBeVisible();
    await expect.poll(()=>page.locator('.timecode').innerText()).not.toBe(before);
    // A very slow CI machine can reach the natural end while polling.
    const pause=page.getByRole('button',{name:'Пауза',exact:true});
    if(await pause.count())await pause.click();
  }
  await page.getByLabel('Источник звучания').selectOption('original');
  await page.getByLabel('Начало участка').fill('0.25');await page.getByLabel('Конец участка').fill('1');
  await page.getByRole('button',{name:'Задать',exact:true}).click();
  await page.getByRole('button',{name:'Повтор участка',exact:true}).click();
  await expect(page.getByRole('button',{name:'Повтор участка',exact:true})).toHaveAttribute('aria-pressed','true');
  await expect(page.getByRole('button',{name:'Задать',exact:true})).toBeEnabled();
  await page.getByRole('button',{name:'Воспроизвести',exact:true}).click();
  const wrapped=await page.evaluate(()=>new Promise<boolean>(resolve=>{
    const audio=document.querySelector('audio')!;let previous=audio.currentTime;const started=performance.now();
    const check=()=>{const now=audio.currentTime;if(previous>.8&&now<.4){resolve(true);return;}if(performance.now()-started>5000){resolve(false);return;}previous=now;requestAnimationFrame(check);};check();
  }));
  expect(wrapped).toBe(true);
  await page.getByRole('button',{name:'Пауза',exact:true}).click();
  await page.screenshot({path:'artifacts/stage1/media-workspace.png',fullPage:true});
  await page.setViewportSize({width:390,height:844});
  await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
  await page.screenshot({path:'artifacts/stage1/mobile-layout.png',fullPage:true});
  await page.setViewportSize({width:1440,height:1000});
  await page.locator('input[type=file]').nth(1).setInputFiles(clip);
  await page.getByRole('button',{name:'Отмена',exact:true}).click();
  await expect(page.getByRole('alert')).toContainText('отменена',{timeout:15000});
});


test('frame arrow shortcuts remain available while frame buttons have focus',async({page})=>{
  await page.goto('/');
  await page.getByRole('button',{name:'Учебный проект',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible();
  await page.locator('input[type=file]').nth(1).setInputFiles(clip);
  await expect(page.locator('.videoCaption')).toContainText('ПРОКСИ',{timeout:120000});
  const next=page.getByRole('button',{name:'Следующий кадр',exact:true});
  const previous=page.getByRole('button',{name:'Предыдущий кадр',exact:true});
  const wave=page.getByRole('slider',{name:/Звуковая волна/});
  await next.click();
  await expect(next).toBeFocused();
  const first=Number(await wave.getAttribute('aria-valuenow'));
  await next.press('ArrowRight');
  await expect.poll(async()=>Number(await wave.getAttribute('aria-valuenow'))).toBeCloseTo(first+0.05,3);
  await next.press('ArrowLeft');
  await expect.poll(async()=>Number(await wave.getAttribute('aria-valuenow'))).toBeCloseTo(first,3);
  await previous.click();
  await expect(previous).toBeFocused();
  await previous.press('ArrowRight');
  await expect.poll(async()=>Number(await wave.getAttribute('aria-valuenow'))).toBeCloseTo(first,3);
});
