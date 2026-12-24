import { defineConfig } from '@playwright/test';
import { randomBytes, randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';

process.env.TAB_REFINER_TEST_SESSION??=randomBytes(32).toString('base64url');
const data=process.env.TAB_REFINER_E2E_DATA??=resolve('.local/e2e',randomUUID(),'projects');

export default defineConfig({
  globalSetup: './tests/e2e/session-setup.ts',
  testDir: './tests/e2e', workers: 1, timeout: 180000,
  expect: { timeout: 15000 },
  use: { storageState:resolve(data,'../session.json'), baseURL:'http://127.0.0.1:8766', viewport:{width:1440,height:1000},
    channel: process.env.PLAYWRIGHT_BROWSER_CHANNEL || (process.platform==='win32'&&existsSync('C:/Program Files/Google/Chrome/Application/chrome.exe')?'chrome':undefined),
    screenshot:'only-on-failure', trace:'retain-on-failure',
  },
  webServer: { command:'node scripts/python.mjs -m tab_refiner',
    env:{TAB_REFINER_SESSION:process.env.TAB_REFINER_TEST_SESSION,TAB_REFINER_PORT:'8766',TAB_REFINER_DATA:data,PYTHONUTF8:'1'},
    url:'http://127.0.0.1:8766/health', reuseExistingServer:false, timeout:30000 },
});
