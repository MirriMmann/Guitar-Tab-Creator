import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

export const root = new URL('../', import.meta.url);
export const manifest = JSON.parse(await readFile(new URL('tests/fixtures/upstream-manifest.json', root), 'utf8'));
export const fixturePath = (file) => new URL(`.cache/alphatab/${file.name}`, root);

export function verifyFixture(bytes, file) {
  const hash = createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex');
  if (bytes.length !== file.size || hash !== file.git_blob_sha1) {
    throw new Error(`Fixture integrity mismatch: ${file.name}`);
  }
}

async function main() {
  for (const file of manifest.files) {
    const destination = fixturePath(file);
    try {
      verifyFixture(await readFile(destination), file);
      console.log(`cached ${file.name}`);
      continue;
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
    const url = `https://raw.githubusercontent.com/${manifest.repository}/${manifest.ref}/${file.path}`;
    const response = await fetch(url, { signal: AbortSignal.timeout(20000) });
    if (!response.ok) throw new Error(`${response.status} fetching ${file.name}`);
    const bytes = Buffer.from(await response.arrayBuffer());
    verifyFixture(bytes, file);
    await mkdir(dirname(fileURLToPath(destination)), { recursive: true });
    await writeFile(destination, bytes, { flag: 'wx' });
    console.log(`downloaded ${file.name} (${bytes.length} bytes)`);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  main().catch((error) => { console.error(error.message); process.exitCode = 1; });
}
