import { test, expect } from '@playwright/test';

test.use({storageState:{cookies:[],origins:[]}});

test('launcher link pairs the browser and disappears from the address',async({page,baseURL})=>{
  await page.goto('/');
  await expect(page.getByText(/Откройте рабочее место через лаунчер/)).toBeVisible();
  expect((await page.request.get('/api/v1/projects')).status()).toBe(401);
  const issued=await page.request.post('/api/v1/session-ticket',{
    headers:{Authorization:'Bearer '+process.env.TAB_REFINER_TEST_SESSION},maxRedirects:0,
  });
  expect(issued.ok()).toBeTruthy();
  const {ticket}=await issued.json();
  await page.goto('/#session='+ticket);
  await expect(page.getByRole('button',{name:'Учебный проект',exact:true})).toBeVisible();
  await expect(page).toHaveURL(baseURL+'/');
  await page.reload();
  await expect(page.getByRole('button',{name:'Учебный проект',exact:true})).toBeVisible();
});
