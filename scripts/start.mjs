import { existsSync } from 'node:fs';
import { spawn, spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { root, python } from './python.mjs';
const require=createRequire(import.meta.url);
const port=process.env.TAB_REFINER_PORT||'8765';
const url=`http://127.0.0.1:${port}`;
try{
  const existing=await fetch(url,{signal:AbortSignal.timeout(1500)});
  if(existing.ok&&(await existing.text()).includes('<title>Guitar Tab Refiner</title>')){
    console.log(`Guitar Tab Refiner уже запущен: ${url}`);process.exit(0);
  }
}catch{}
if(!existsSync(python)){throw Error('Не найдена .venv: сначала выполните подготовку Python из README.');}
const ffmpeg=require('@ffmpeg-installer/ffmpeg').path,ffprobe=require('@ffprobe-installer/ffprobe').path;
const build=spawnSync(process.execPath,[fileURLToPath(new URL('../node_modules/vite/bin/vite.js',import.meta.url)),'build'],{cwd:fileURLToPath(new URL('../apps/web',import.meta.url)),stdio:'inherit'});
if(build.status!==0)process.exit(build.status||1);
const child=spawn(python,['-m','tab_refiner'],{cwd:root,stdio:'inherit',windowsHide:true,
  env:{...process.env,PYTHONUTF8:'1',TAB_REFINER_NODE:process.execPath,TAB_REFINER_FFMPEG:ffmpeg,TAB_REFINER_FFPROBE:ffprobe}});
console.log(`\nGuitar Tab Refiner: ${url}\nОстановить: Ctrl+C. Проекты сохраняются автоматически.`);
for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>child.kill(signal));
child.on('exit',code=>{process.exitCode=code||0;});
