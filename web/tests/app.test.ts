// Uses the page in Chrome like a person:  node web/tests/app.test.ts SCENE_FOLDER [--shots DIR] [--url URL] [--native PROGRAM]
// Trains with the page's defaults, changes nothing in the scene folder. --url tests a page that is already served.
// --native compares saved models and scores with that instantgs binary.
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';
import { checkOutput, checkPicker, watchWorker } from './output.ts';

const web = dirname(dirname(fileURLToPath(import.meta.url))), args = process.argv.slice(2);
const option = (name: string) => { const at = args.indexOf(name); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
const shots = option('--shots'), url = option('--url'), native = option('--native'), scene = resolve(args[0]);

const server = url ? undefined : await createServer({ root: web, logLevel: 'error',
  server: { port: 0, host: '127.0.0.1', hmr: false }, optimizeDeps: { noDiscovery: true } });
await server?.listen();
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
await watchWorker(page);
const complaints: string[] = [];
page.on('pageerror', e => complaints.push(e.message));
page.on('console', m => { if (m.type() === 'error') complaints.push(m.text()); });

const hosts = new Set<string>();
page.on('request', r => { if (/^\w+:\/\//.test(r.url())) hosts.add(new URL(r.url()).host); });

let failures = 0;
function check(what: string, ok: boolean, detail = '') {
  if (!ok) ++failures;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'}  ${what}${detail && `  (${detail})`}`);
}
const status = () => page.locator('#status').innerText();
async function until(pattern: RegExp, seconds: number) {
  const end = Date.now() + seconds * 1000;
  for (;;) {
    const text = await status();
    if (pattern.test(text)) return text;
    if (/^Error/.test(text) || Date.now() > end) throw new Error(`waiting for ${pattern}: "${text}" ${complaints.join('; ')}`);
    await page.waitForTimeout(50);
  }
}
/** Mean and spread of the canvas, to tell a picture from a blank one. */
async function picture(name: string) {
  const png = await page.locator('#view').screenshot(shots ? { path: join(shots, `${name}.png`) } : {});
  return page.evaluate(async data => {
    const image = await createImageBitmap(await (await fetch(`data:image/png;base64,${data}`)).blob());
    const c = new OffscreenCanvas(image.width, image.height).getContext('2d')!;
    c.drawImage(image, 0, 0);
    const d = c.getImageData(0, 0, image.width, image.height).data;
    let sum = 0, square = 0;
    for (let i = 0; i < d.length; i += 4) { sum += d[i + 1]; square += d[i + 1] ** 2; }
    const n = d.length / 4, mean = sum / n;
    return { mean, spread: Math.sqrt(square / n - mean * mean) };
  }, png.toString('base64'));
}

try {
  await page.goto(url ?? `${server!.resolvedUrls!.local[0]}`);
  await until(/version/, 20);
  await page.locator('#folder').setInputFiles(scene);
  check('reads the scene', /photos/.test(await until(/photos/, 20)), await status());
  await page.locator('#train').click();
  await until(/training [1-9]/, 60);
  const during = await picture('during');
  check('shows a picture while training', during.spread > 10, JSON.stringify(during));
  const text = await until(/Trained/, 90);
  check('trains', !/stopped/.test(text), text);
  await page.waitForTimeout(300);
  const after = await picture('after');
  check('shows the result', after.spread > 10, JSON.stringify(after));

  const download = page.waitForEvent('download');
  await page.locator('#save').click();
  const file = await download, ply = readFileSync(await file.path());
  const head = ply.subarray(0, 2000).toString('latin1'), count = Number(/element vertex (\d+)/.exec(head)?.[1]);
  check('saves a complete PLY', ply.length === head.indexOf('end_header\n') + 11 + count * 248, `${count} Gaussians`);

  await page.locator('#train').click();
  await until(/training [1-9]\d/, 60);
  await page.locator('#stop').click();
  check('stops and trains a second time', /stopped/.test(await until(/Trained/, 20)), await status());

  await checkOutput(page, check, scene, native);
  if (!url) await checkPicker(page, check);
} catch (e) {
  check('finishes', false, (e as Error).message);
}
check('talks to no other server', hosts.size === 1, [...hosts].join(' '));
check('no errors on the console', !complaints.length, complaints.slice(0, 3).join('; '));
await browser.close();
await server?.close();
process.exit(failures ? 1 : 0);
