// node run.mjs <Datenordner> <Region> webgl|webgpu [Bild.png Blick]
// VIEW=x,y,z,dx,dy,dz: Bildvergleich, siehe bench/look
// Braucht: npm i three puppeteer-core, Chromium. Daten: pyrit-demo --region N --export Ordner
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
const [data, region, ...rest] = process.argv.slice(2);
const mode = rest.includes('webgpu') ? 'webgpu' : 'webgl';
const shot = rest.find((x) => x.endsWith('.png'));
const at = Number(rest.at(-1)) || 0;
const here = path.dirname(new URL(import.meta.url).pathname);
const three = path.resolve('node_modules/three');
const type = { '.js': 'text/javascript', '.html': 'text/html', '.json': 'application/json' };
const server = http.createServer((q, a) => {
  const url = decodeURIComponent(q.url.split('?')[0]);
  const file = url === '/' ? path.join(here, 'index.html') : url.startsWith('/three/') ? path.join(three, url.slice(7)) : url.startsWith('/data/') ? path.join(data, url.slice(6)) : null;
  if (!file || !fs.existsSync(file)) return a.writeHead(404).end();
  a.writeHead(200, { 'content-type': type[path.extname(file)] ?? 'application/octet-stream' });
  fs.createReadStream(file).pipe(a);
}).listen(0, '127.0.0.1');
await new Promise((r) => server.once('listening', r));
const browser = await puppeteer.launch({
  executablePath: process.env.CHROMIUM ?? '/usr/bin/chromium', headless: true, protocolTimeout: 600000,
  args: [...(process.env.FLAGS ?? '').split(' ').filter(Boolean), '--ignore-gpu-blocklist', '--enable-gpu', '--enable-unsafe-webgpu', '--disable-gpu-vsync', '--disable-frame-rate-limit'],
});
try {
  const page = await browser.newPage();
  page.on('console', (m) => /error|lost/i.test(m.type() + m.text()) && console.log('Seite:', m.text().slice(0, 300)));
  page.on('pageerror', (e) => console.log('Fehler:', String(e).slice(0, 300)));
  await page.setViewport({ width: 1920, height: 1080 });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction('window.run', { polling: 100 });
  const r = await page.evaluate((o) => window.run(o), { dir: '/data', region: Number(region), mode, width: 1920, height: 1080, frames: 240, view: process.env.VIEW?.split(',').map(Number) });
  console.log(JSON.stringify({ region: Number(region), mode, ...r }));
  if (shot) {
    await page.evaluate(async (s) => { for (let i = 0; i < 40; i++) await window.draw(s); }, at);
    if (mode === 'webgpu') fs.writeFileSync(shot, Buffer.from(await page.evaluate(() => window.picture())));
    else await page.screenshot({ path: shot });
  }
} finally {
  await browser.close();
  server.close();
}
