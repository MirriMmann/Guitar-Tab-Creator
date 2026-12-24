// Reproducible development bootstrap; all Python files remain inside the repo.
import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
const root=fileURLToPath(new URL('../',import.meta.url));
const run=(program,args,env=process.env)=>{const r=spawnSync(program,args,{cwd:root,stdio:'inherit',env,windowsHide:true});if(r.status!==0)throw Error(`Не выполнено: ${program} ${args.join(' ')}`);};
const npm=process.env.npm_execpath;if(!npm)throw Error('Запустите через npm run setup');
run(process.execPath,[npm,'ci','--ignore-scripts','--no-audit','--no-fund']);
const localUv=fileURLToPath(new URL(process.platform==='win32'?'../.tools/bootstrap/bin/uv.exe':'../.tools/bootstrap/bin/uv',import.meta.url));
let uv=localUv;
if(!existsSync(uv)){
  const installed=spawnSync('uv',['--version'],{stdio:'ignore'});
  if(installed.status===0)uv='uv';
  else{
    const bootstrap=process.env.TAB_REFINER_BOOTSTRAP_PYTHON||(process.platform==='win32'?'python':'python3');
    run(bootstrap,['-m','pip','install','uv==0.13.13','--target','.tools/bootstrap','--disable-pip-version-check','--no-compile']);
  }
}
run(uv,['sync','--locked','--python','3.12'],{...process.env,UV_PYTHON_INSTALL_DIR:root+'/.tools/python',UV_CACHE_DIR:root+'/.tools/uv-cache'});
if(process.platform==='win32'){
  const python=fileURLToPath(new URL('../.venv/Scripts/python.exe',import.meta.url));
  run(python,['scripts/build_windows.py','--media-only','--fetch'],{...process.env,PYTHONUTF8:'1'});
}
console.log('\nГотово. Запуск: npm start\n');
