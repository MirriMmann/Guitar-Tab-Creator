import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { exportGp, loadGp, semanticSnapshot } from './adapter.mjs';

const [command, input, output, ...extra] = process.argv.slice(2);

async function main() {
  if (!input || extra.length || !['inspect', 'roundtrip'].includes(command) ||
      (command === 'inspect' && output) || (command === 'roundtrip' && !output)) {
    throw new Error('Usage: inspect INPUT | roundtrip INPUT OUTPUT.gp');
  }
  const score = loadGp(await readFile(input));
  if (command === 'inspect') {
    console.log(JSON.stringify(semanticSnapshot(score), null, 2));
    return;
  }
  if (resolve(input) === resolve(output)) throw new Error('Input must remain unchanged; choose a separate output path.');
  const bytes = exportGp(score);
  // Never overwrite an existing file or original, including through a path alias.
  await writeFile(output, bytes, { flag: 'wx' });
  console.log(`Wrote ${output} (${bytes.length} bytes); checked semantic fields preserved.`);
}

main().catch((error) => {
  console.error(error.message);
  if (error.differences) console.error(JSON.stringify(error.differences, null, 2));
  process.exitCode = 1;
});
