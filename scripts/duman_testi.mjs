// Duman testi: siteyi başsız Chromium'da açar; küre açılmazsa, konsola hata düşerse veya bir dosya eksikse kırılır.
// Kullanım: node scripts/duman_testi.mjs [site_klasörü]
import { createServer } from 'node:http';
import { createReadStream, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { extname, join, resolve, sep } from 'node:path';

const { chromium } = createRequire(import.meta.url)('playwright');
const root = resolve(process.argv[2] || '.');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'application/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png' };

const server = createServer((req, res) => {
  let file = join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (file !== root && !file.startsWith(root + sep)) return res.writeHead(403).end();
  try {
    if (statSync(file).isDirectory()) file = join(file, 'index.html');
    statSync(file);
  } catch {
    return res.writeHead(404).end();
  }
  res.writeHead(200, { 'Content-Type': TYPES[extname(file)] || 'application/octet-stream' });
  createReadStream(file).pipe(res);
});
await new Promise((ok) => server.listen(0, '127.0.0.1', ok));

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const errors = [];
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  page.on('pageerror', (e) => errors.push(`sayfa hatası: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(`konsol: ${m.text()}`); });
  page.on('response', (r) => { if (r.status() >= 400) errors.push(`${r.status()} ${r.url()}`); });

  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(
    () => window.__agViewer || document.getElementById('status-title')?.textContent === 'Başlatma Hatası',
    null, { timeout: 180_000 },
  );
  if (!await page.evaluate(() => Boolean(window.__agViewer))) {
    errors.push(`başlatma: ${await page.textContent('#status-desc')}`);
  }
  await page.waitForTimeout(5000); // ilk kareler ve arka planda yüklenen veri
} catch (e) {
  errors.push(e.message);
} finally {
  await browser.close();
  server.close();
}

if (errors.length) {
  console.error(errors.join('\n'));
  process.exit(1);
}
console.log('duman testi geçti');
