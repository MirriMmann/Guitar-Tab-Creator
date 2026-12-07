// Replays a recorded native GP7 re-save, never launches GP7 or certifies audio.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {differences,loadGp,semanticSnapshot} from '../packages/gp-adapter/src/adapter.mjs';
const folder=new URL('../tests/fixtures/stage6/gp7/',import.meta.url);
const manifest=JSON.parse(await readFile(new URL('manifest.json',folder),'utf8'));
const cases=[];
for(const c of manifest.cases){
  const source=await readFile(new URL(c.source,folder)),native=await readFile(new URL(c.native,folder));
  assert.equal(createHash('sha256').update(source).digest('hex'),c.source_sha256);
  assert.equal(createHash('sha256').update(native).digest('hex'),c.native_sha256);
  const changes=differences(semanticSnapshot(loadGp(source)),semanticSnapshot(loadGp(native)));
  cases.push({...c,semantic_differences:changes});
}
const result={...manifest,cases,scope:'Recorded native GP7 opening and re-save; independent listening and mobile acceptance pending'};
await mkdir(new URL('../docs/reports/',import.meta.url),{recursive:true});
await writeFile(new URL('../docs/reports/stage6-gp7.json',import.meta.url),JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify(result,null,2));
assert.ok(cases.every(c=>c.semantic_differences.length===0),'Native GP7 changes must be reviewed, not hidden');
