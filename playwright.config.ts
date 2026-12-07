import { defineConfig } from '@playwright/test';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';

export default defineConfig({
  testDir: './tests/e2e', workers: 1, timeout: 180000,
  expect: { timeout: 15000 },
  use: { baseURL:'http://127.0.0.1:8766', viewport:{width:1440,height:1000},
    channel: process.env.PLAYWRIGHT_BROWSER_CHANNEL || (process.platform==='win32'&&existsSync('C:/Program Files/Google/Chrome/Application/chrome.exe')?'chrome':undefined),
    screenshot:'only-on-failure', trace:'retain-on-failure',
  },
  webServer: { command:process.platform==='win32'?'.\\.venv\\Scripts\\python.exe -m tab_refiner':'.venv/bin/python -m tab_refiner',
    env:{TAB_REFINER_PORT:'8766',TAB_REFINER_DATA:resolve('.local/e2e-projects'),PYTHONUTF8:'1'},
    url:'http://127.0.0.1:8766/', reuseExistingServer:!process.env.CI, timeout:30000 },
});
