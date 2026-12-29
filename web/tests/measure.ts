// Trains scenes with the page and prints the results:
//   node web/tests/measure.ts [--size 4] [--preset high] [--view none|still|moving] [--runs N] [--shots DIR] SCENE...
// Photos are held back for scoring. The first run in a page also compiles the shaders.
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';

const args = process.argv.slice(2);
const option = (name: string) => { const at = args.indexOf(name); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
const size = option('--size') ?? 'auto', preset = option('--preset') ?? 'standard', view = option('--view') ?? 'still';
const runs = Number(option('--runs') ?? 1), shots = option('--shots');
const web = dirname(dirname(fileURLToPath(import.meta.url)));
const server = await createServer({ root: web, logLevel: 'error', server: { port: 0, host: '127.0.0.1', hmr: false },
  optimizeDeps: { noDiscovery: true } });
await server.listen();
const browser = await chromium.launch({ channel: 'chrome', headless: true });
let failed = false;
for (const scene of args) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  page.on('crash', () => { console.log('PAGE CRASHED'); process.exit(1); });
  page.on('console', m => { if (m.type() === 'error') console.log(`  console: ${m.text()}`); });
  if (view === 'none') await page.addInitScript(() => {
    const post = Worker.prototype.postMessage as (...a: unknown[]) => void;
    Worker.prototype.postMessage = function (m: any, ...rest: unknown[]) { if (m?.type !== 'view') post.call(this, m, ...rest); };
  });
  await page.goto(server.resolvedUrls!.local[0]);
  const text = (id: string) => page.locator(`#${id}`).innerText();
  const start = Date.now();
  await page.locator('#folder').setInputFiles(resolve(scene));
  const ready = () => page.waitForFunction(() => !(document.querySelector('#train') as HTMLButtonElement).disabled, null,
    { timeout: 120000 });
  await ready();
  const read = (Date.now() - start) / 1000;
  await page.locator('#preset').selectOption(preset);
  await page.locator('#eval').check();
  await page.locator('#size').selectOption(size);
  await page.waitForTimeout(1500);
  await ready();
  console.log(`${basename(scene)}: read in ${read.toFixed(1)} s. ${await text('memory')}`);
  for (let run = 0; run < runs; ++run) {
    const begun = Date.now();
    await page.locator('#train').click();
    let training = 0, angle = 0;
    for (;;) {
      const status = await text('status');
      if (!training && /training/i.test(status)) training = Date.now();
      if (/^(trained|stopped)/i.test(status) && Date.now() - begun > 1000) break;
      if (await page.locator('#error').isVisible()) { console.log(`  ERROR ${await text('error')}`); failed = true; break; }
      if (Date.now() - begun > 160000) { console.log(`  TIMEOUT ${status}`); failed = true; break; }
      if (view === 'moving' && training) {
        const at = await page.locator('#view').boundingBox();
        await page.mouse.move(at!.x + 300, at!.y + 300);
        await page.mouse.down();
        for (let k = 0; k < 20; ++k) {
          await page.mouse.move(at!.x + 300 + 60 * Math.sin(angle += 0.1), at!.y + 300);
          await page.waitForTimeout(16);
        }
        await page.mouse.up();
      } else await page.waitForTimeout(100);
    }
    const everything = (Date.now() - begun) / 1000;
    if (!failed) await page.waitForFunction(() => /\d/.test(document.querySelector('#psnr')!.textContent!) ||
      !(document.querySelector('#error') as HTMLElement).hidden, null, { timeout: 100000 });
    const parts = await Promise.all(['seconds', 'count', 'peak', 'psnr', 'ssim'].map(id => text(id).catch(() => '-')));
    console.log(`  training ${parts[0]}, ${parts[1]} Gaussians, peak ${parts[2]}, PSNR ${parts[3]}, SSIM ${parts[4]}, ` +
      `photos ${((training - begun) / 1000).toFixed(1)} s, everything but scoring ${everything.toFixed(1)} s`);
    if (failed) break;
  }
  if (shots) {
    await page.waitForTimeout(500);
    await page.screenshot({ path: join(shots, `${basename(scene)}.png`) });
  }
  await page.close();
}
await browser.close();
await server.close();
process.exit(failed ? 1 : 0);
