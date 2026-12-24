import {test,expect} from '@playwright/test';
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {randomUUID} from 'node:crypto';

test('cache cleanup and confirmed project deletion preserve other projects',async({page})=>{
  await page.goto('/');
  const names=[`Cleanup remove ${randomUUID()}`,`Cleanup keep ${randomUUID()}`];
  const ids:string[]=[];
  for(const name of names){
    const r=await page.request.post(`/api/v1/projects?name=${encodeURIComponent(name)}`,{
      headers:{Origin:'http://127.0.0.1:8766'},
      multipart:{file:{name:'reference.gp',mimeType:'application/octet-stream',buffer:readFileSync(resolve('tests/fixtures/stage0/reference.gp'))}}
    });expect(r.ok()).toBeTruthy();ids.push((await r.json()).id);
  }
  const cache=resolve(process.env.TAB_REFINER_E2E_DATA!,ids[0],'assets',randomUUID(),'analysis-cache');
  mkdirSync(cache,{recursive:true});writeFileSync(resolve(cache,'features.json'),'cached features');
  await page.reload();await page.getByRole('button',{name:names[0],exact:false}).click();
  await page.getByRole('button',{name:'Файлы',exact:true}).click();
  await page.getByText('Очистка места',{exact:true}).click();
  await page.getByRole('button',{name:'Показать проекты и размеры',exact:true}).click();
  await page.getByRole('button',{name:'Очистить кэш анализа',exact:true}).click();
  await expect(page.getByText('Удалены файлы объёмом',{exact:false})).toBeVisible();
  expect(existsSync(cache)).toBe(false);
  expect((await page.request.get(`/api/v1/projects/${ids[0]}`)).ok()).toBeTruthy();
  await page.getByRole('checkbox',{name:`Выбрать проект ${names[0]}`,exact:true}).check();
  await page.getByRole('button',{name:'Удалить выбранные проекты (1)',exact:true}).click();
  const dialog=page.getByRole('alertdialog',{name:'Подтверждение удаления проектов'});
  await expect(dialog).toContainText(names[0]);
  await page.getByRole('button',{name:'Отмена удаления',exact:true}).click();
  await expect(dialog).toHaveCount(0);
  expect((await page.request.get(`/api/v1/projects/${ids[0]}`)).ok()).toBeTruthy();
  await page.getByRole('button',{name:'Удалить выбранные проекты (1)',exact:true}).click();
  await page.getByRole('button',{name:'Да, удалить проекты',exact:true}).click();
  await expect(page.getByRole('button',{name:'Открыть Guitar Pro',exact:false})).toBeVisible();
  await expect(page.getByRole('button',{name:names[0],exact:false})).toHaveCount(0);
  await expect(page.getByRole('button',{name:names[1],exact:false})).toBeVisible();
  expect((await page.request.get(`/api/v1/projects/${ids[0]}`)).status()).toBe(404);
  expect((await page.request.get(`/api/v1/projects/${ids[1]}`)).ok()).toBeTruthy();
  expect(await page.evaluate(()=>localStorage.getItem('lastProject'))).toBeNull();
  await page.reload();await expect(page.getByRole('button',{name:names[1],exact:false})).toBeVisible();
});
