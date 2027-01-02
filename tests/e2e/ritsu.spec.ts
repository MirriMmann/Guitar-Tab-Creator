import { test, expect } from '@playwright/test';

test('RITSU keeps the editor position and theme across views', async ({page}) => {
  await page.setViewportSize({width:1366, height:768});
  await page.goto('/');
  await expect(page).toHaveTitle(/RITSU/);
  const root = page.locator('html');
  await expect(root).toHaveAttribute('data-theme','light');
  await expect.poll(() => page.locator('.wordmark img').evaluateAll(images =>
    images.every(image => (image as HTMLImageElement).naturalWidth > 0))).toBe(true);
  const icon = await page.request.get('/assets/ritsu/favicon.svg');
  expect(icon.headers()['content-type']).toContain('image/svg+xml');
  const button = (name:string) => page.getByRole('button',{name,exact:true});
  await button('Учебный проект').click();
  await expect(page.locator('.notation svg').first()).toBeVisible();
  const row = page.locator('.noteRow').nth(1);
  await row.click();
  const before = await page.locator('.timecode').innerText();
  await button('К табам').click();
  await expect(page.locator('#score')).toBeFocused();
  await button('К записи ↑').click();
  await expect(page.locator('#recording')).toBeFocused();
  await button('Включить тёмную тему').click();
  await expect(root).toHaveAttribute('data-theme','dark');
  await expect(row).toHaveAttribute('aria-pressed','true');
  await expect(page.locator('.timecode')).toHaveText(before);
  await page.reload();
  await expect(root).toHaveAttribute('data-theme','dark');
  await expect(page.locator('.wordmark .night')).toBeVisible();
  for (const width of [1366, 1024, 390]) {
    await page.setViewportSize({width,height:768});
    await expect(button('Ноты')).toBeVisible();
    await expect.poll(() => page.evaluate(() =>
      document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(1);
    expect(await page.locator('.tabs button').evaluateAll(items =>
      items.filter(node => node.scrollWidth > node.clientWidth + 1).map(node => node.textContent))).toEqual([]);
  }
  await button('Включить светлую тему').click();
  await button('Все проекты').click();
  await expect(root).toHaveAttribute('data-theme','light');
});

test('RITSU text and status colors meet AA in both themes', async ({page}) => {
  await page.goto('/');
  for (const theme of ['light','dark']) {
    await expect(page.locator('html')).toHaveAttribute('data-theme',theme);
    const values = await page.evaluate(() => {
      const css = getComputedStyle(document.documentElement);
      function luminance(name:string) {
        const value = css.getPropertyValue('--'+name).trim();
        const hex = value.length===4 ? value.slice(1).split('').map(s => s+s).join('') : value.slice(1);
        const rgb = [0,2,4].map(i => parseInt(hex.slice(i,i+2),16)/255)
          .map(c => c<=0.04045 ? c/12.92 : ((c+0.055)/1.055)**2.4);
        return rgb[0]*0.2126+rgb[1]*0.7152+rgb[2]*0.0722;
      }
      const pairs = ['panel','canvas','field','soft','hover','selected'].flatMap(bg =>
        ['text','muted','accent'].map(fg => [fg,bg]));
      pairs.push(['on-action','accent'],['on-action','action-hover']);
      for (const color of ['danger','warning','success']) {
        pairs.push([color,color+'-bg'],[color,'panel'],[color,'soft']);
      }
      return pairs.map(([fg,bg]) => {
        const a=luminance(fg), b=luminance(bg);
        return {fg,bg,ratio:(Math.max(a,b)+0.05)/(Math.min(a,b)+0.05)};
      });
    });
    for (const {ratio,fg,bg} of values)
      expect(ratio,theme+' '+fg+' on '+bg).toBeGreaterThanOrEqual(4.5);
    if (theme==='light') await page.getByRole('button',{name:'Включить тёмную тему'}).click();
  }
});
