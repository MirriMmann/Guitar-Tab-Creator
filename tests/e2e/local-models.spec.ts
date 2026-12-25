import {test,expect} from '@playwright/test';

test('Basic Pitch requires opt-in and explains a damaged offline pack',async({page})=>{
  let valid=true;
  await page.route('**/api/v1/local-models',route=>route.fulfill({json:{
    audio:valid,hand:false,reasons:valid?{hand:'Пакет не установлен'}:{audio:'Повреждён компонент модели'}
  }}));
  const open=async()=>{
    await page.goto('/');
    await page.getByRole('button',{name:'Создать из видео',exact:true}).click();
  };
  await open();
  const toggle=page.getByLabel('Локальная модель для видео',{exact:true});
  await expect(toggle).toBeEnabled();
  await expect(toggle).not.toBeChecked();
  await toggle.check();
  await expect(page.getByLabel('Тип исполнения видео',{exact:true})).toBeVisible();
  valid=false;
  await open();
  await expect(page.getByText(/Повреждён компонент модели/)).toBeVisible();
  await expect(toggle).toBeDisabled();
  await expect(toggle).not.toBeChecked();
  await expect(page.getByLabel('Тип исполнения видео',{exact:true})).toHaveCount(0);
});
