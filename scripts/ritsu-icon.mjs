// Render supplied SVGs into a Windows icon. Run from the repository root.
import { chromium } from 'playwright';
import { readFileSync, writeFileSync } from 'node:fs';

const sizes = [16, 24, 32, 48, 64, 128, 256];
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const page = await browser.newPage();
  const header = Buffer.alloc(6 + 16 * sizes.length);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(sizes.length, 4);
  const blocks = [header];
  let offset = header.length;
  for (const [i, size] of sizes.entries()) {
    const file = size === 16 ? 'favicon' : 'ritsu-app-icon';
    const svg = readFileSync('apps/web/public/assets/ritsu/' + file + '.svg', 'base64');
    const data = await page.evaluate(async ({ svg, size }) => {
      const source = new Image(size, size);
      source.src = 'data:image/svg+xml;base64,' + svg;
      await source.decode();
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = size;
      canvas.getContext('2d').drawImage(source, 0, 0, size, size);
      return canvas.toDataURL().split(',')[1];
    }, { svg, size });
    const png = Buffer.from(data, 'base64');
    const entry = 6 + i * 16;
    header[entry] = header[entry + 1] = size % 256;
    header.writeUInt16LE(1, entry + 4);
    header.writeUInt16LE(32, entry + 6);
    header.writeUInt32LE(png.length, entry + 8);
    header.writeUInt32LE(offset, entry + 12);
    blocks.push(png);
    offset += png.length;
  }
  writeFileSync('packaging/windows/ritsu.ico', Buffer.concat(blocks));
} finally {
  await browser.close();
}
