// What can go wrong while training, in Chrome:  node web/tests/failures.ts SCENE_FOLDER
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';

const web = dirname(dirname(fileURLToPath(import.meta.url))), scene = resolve(process.argv[2]);
const server = await createServer({ root: web, logLevel: 'error', server: { port: 0, host: '127.0.0.1', hmr: false },
  optimizeDeps: { noDiscovery: true } });
await server.listen();
const browser = await chromium.launch({ channel: 'chrome', headless: true }), context = await browser.newContext();
const page = await context.newPage(), text = (id: string) => page.locator(`#${id}`).innerText();
let failures = 0;
const check = (what: string, ok: boolean, detail = '') => {
  if (!ok) ++failures;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'}  ${what}  (${detail.replace(/\s+/g, ' ')})`);
};
page.on('crash', () => { check('the page survives', false); process.exit(1); });
/** Starts training and waits for its end or an error; `during` runs once steps are counted. */
async function train(during = async () => {}) {
  await page.waitForFunction(() => !(document.querySelector('#train') as HTMLButtonElement).disabled, null, { timeout: 30000 });
  const begun = Date.now();
  await page.locator('#train').click();
  let once = false;
  for (;;) {
    await page.waitForTimeout(100);
    const status = await text('status');
    if (Date.now() - begun > 800 && await page.locator('#error').isVisible()) return `error: ${await text('error-text')}`;
    if (Date.now() - begun > 800 && /^(trained|stopped)/i.test(status)) return status;
    if (!once && /training/i.test(status)) { once = true; await page.waitForTimeout(3000); await during(); }
    if (Date.now() - begun > 90000) return `timeout: ${status}`;
  }
}

await page.goto(server.resolvedUrls!.local[0]);
await page.locator('#folder').setInputFiles(scene);
let result = await train(async () => {
  const session = await browser.newBrowserCDPSession();
  await session.send('Browser.crashGpuProcess');
});
check('a GPU crash is explained', /^error/.test(result) && /GPU|graphics/i.test(result), result);
result = await train();
check('training works again after it', /^trained/i.test(result), result);

result = await train(async () => {
  const other = await context.newPage();
  await other.goto('about:blank');
  await other.bringToFront();
  await other.waitForTimeout(8000);
  await other.close();
});
check('training goes on in a background tab', /^trained/i.test(result), result);

await page.locator('#advanced > summary').click();
const usual = await page.locator('#options').inputValue();
await page.locator('#options').fill('--initial_capacity 40000000');
await page.waitForTimeout(1500);
result = await train();
check('too much memory is explained', /^error/.test(result) && /memory|larger/i.test(result), result);
await page.locator('#options').fill(usual);
await page.waitForTimeout(1500);
result = await train();
check('training works again after it', /^trained/i.test(result), result);
await browser.close();
await server.close();
process.exit(failures ? 1 : 0);
