import { existsSync } from 'node:fs';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { root, python } from './python.mjs';
const port=process.env.TAB_REFINER_PORT||'8765';
const url=`http://127.0.0.1:${port}`;
const env={...process.env,PYTHONUTF8:'1',TAB_REFINER_NODE:process.execPath};
if(!existsSync(python)){throw Error('Не найдена .venv: сначала выполните подготовку Python из README.');}
let running=false;
try{
  const response=await fetch(url+'/health',{signal:AbortSignal.timeout(1500),redirect:'error'});
  running=response.ok&&(await response.json()).application==='Guitar Tab Refiner';
}catch{}
if(running){
  const result=spawnSync(python,['-m','tab_refiner','--browser-url'],{cwd:root,stdio:'inherit',windowsHide:true,env});
  process.exit(result.status??1);
}
const build=spawnSync(process.execPath,[fileURLToPath(new URL('../node_modules/vite/bin/vite.js',import.meta.url)),'build'],{cwd:fileURLToPath(new URL('../apps/web',import.meta.url)),stdio:'inherit'});
if(build.status!==0)process.exit(build.status||1);
const child=spawn(python,['-m','tab_refiner'],{cwd:root,stdio:'inherit',windowsHide:true,
  env});
console.log(`\nGuitar Tab Refiner запускается.\nОстановить: Ctrl+C. Проекты сохраняются автоматически.`);
for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>child.kill(signal));
child.on('exit',code=>{process.exitCode=code||0;});
