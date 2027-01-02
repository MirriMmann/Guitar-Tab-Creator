import { test, expect } from '@playwright/test';

test('the library filters locally, clears a search and opens the selected project',async({page})=>{
  await page.goto('/');
  const button=(name:string)=>page.getByRole('button',{name,exact:true});
  await button('Учебный проект').click();
  await expect(page.locator('.notation svg').first()).toBeVisible();
  await button('Все проекты').click();
  const search=page.getByRole('searchbox',{name:'Поиск по названию'});
  await search.fill('no-such-project-72671');
  await expect(page.locator('.projectCard')).toHaveCount(0);
  await button('Сбросить поиск').click();
  await search.fill('УЧЕБНЫЙ');
  await page.getByLabel('Порядок проектов').selectOption('name');
  const cards=page.locator('.projectCard');
  await expect(cards.first()).toBeVisible();
  expect((await cards.allTextContents()).every(t=>/учебный/i.test(t))).toBe(true);
  await cards.first().click();
  await expect(page.locator('.projectTitle')).toContainText('Учебный');
});

test('the stage fits side by side, restores layout and preserves an unsaved edit',async({page})=>{
  await page.setViewportSize({width:1280,height:720});
  await page.goto('/');
  const button=(name:string)=>page.getByRole('button',{name,exact:true});
  await button('Учебный проект').click();
  await expect(page.locator('.notation svg').first()).toBeVisible();
  const fret=page.getByRole('spinbutton',{name:'Лад',exact:true});
  await fret.fill('4');
  const video=page.locator('#recording'),score=page.locator('#score');
  const split=async()=> {
    const a=await video.boundingBox(), b=await score.boundingBox();
    return !!(a&&b&&Math.abs(a.y-b.y)<2&&a.x+a.width<=b.x&&b.y+b.height<720);
  };
  await expect.poll(split).toBe(true);
  await expect(page.locator('.play')).toBeInViewport();
  await button('К табам').click();
  await expect(button('К табам')).toHaveAttribute('aria-pressed','true');
  await expect(page.locator('#score')).toBeFocused();
  await button('Вместе').click();
  await expect.poll(split).toBe(true);
  await expect(fret).toHaveValue('4');
  await button('Скрыть правую панель').click();
  await expect(page.locator('#review-panel')).toBeHidden();
  await button('Ноты').click();
  await expect(fret).toBeVisible();
  await expect(fret).toHaveValue('4');
  await expect(page.locator('.scoreComments summary')).toBeVisible();
  await page.locator('.scoreComments summary').click();
  await expect(page.locator('.scoreComments button').first()).toBeVisible();
  await page.setViewportSize({width:375,height:812});
  await button('Ноты').click();
  await expect(page.locator('.inspectorTitle')).toBeInViewport();
  await expect(fret).toHaveValue('4');
  await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1)).toBe(true);
});

test('video setup and library fit narrow viewports',async({page})=>{
  await page.goto('/');
  await page.getByRole('button',{name:'Создать из видео',exact:true}).click();
  for(const width of [1440,1024,768,375]) {
    await page.setViewportSize({width,height:820});
    const box=await page.getByLabel('Уточнить аппликатуру по видео').boundingBox();
    expect(box?.width).toBeLessThanOrEqual(24);
    expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width+1);
  }
});
