import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
export const root=fileURLToPath(new URL('../',import.meta.url));
export const python=fileURLToPath(new URL(process.platform==='win32'?'../.venv/Scripts/python.exe':'../.venv/bin/python',import.meta.url));
if(process.argv[1]===fileURLToPath(import.meta.url)){
  if(!existsSync(python)){console.error('Подготовьте среду по README: uv sync --locked');process.exitCode=1;}
  else{const result=spawnSync(python,process.argv.slice(2),{cwd:root,stdio:'inherit',env:{...process.env,PYTHONUTF8:'1'}});process.exitCode=result.status??1;}
}
