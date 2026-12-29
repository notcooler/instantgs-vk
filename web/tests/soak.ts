// Repeats training to find leaks and crashes:  node web/tests/soak.ts SCENE_FOLDER [--runs N] [--same-page]
import { execSync } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';

const args = process.argv.slice(2), same = args.includes('--same-page'), at = args.indexOf('--runs');
const runs = at >= 0 ? Number(args.splice(at, 2)[1]) : 6, scene = resolve(args.find(a => !a.startsWith('--'))!);
const web = dirname(dirname(fileURLToPath(import.meta.url)));
const server = await createServer({ root: web, logLevel: 'error', server: { port: 0, host: '127.0.0.1', hmr: false },
  optimizeDeps: { noDiscovery: true } });
await server.listen();
const browser = await chromium.launch({ channel: 'chrome', headless: true }), page = await browser.newPage();
const session = await browser.newBrowserCDPSession();
page.on('crash', () => { console.log('PAGE CRASHED'); process.exit(1); });
page.on('console', m => { if (m.type() === 'error') console.log(`  console: ${m.text()}`); });

/** Working set in MB of this browser's own processes, by kind (Windows). */
async function memory() {
  const { processInfo } = await session.send('SystemInfo.getProcessInfo');
  const list = execSync('tasklist /FI "IMAGENAME eq chrome.exe" /FO CSV /NH', { encoding: 'utf8' }), sums: Record<string, number> = {};
  const size = new Map([...list.matchAll(/^"[^"]+","(\d+)",.*"([\d.,]+) K"/gm)].map(m => [Number(m[1]), Number(m[2].replace(/[.,]/g, ''))]));
  for (const p of processInfo) if (/GPU|renderer/i.test(p.type)) sums[p.type] = (sums[p.type] ?? 0) + (size.get(p.id) ?? 0) / 1024;
  return Object.entries(sums).map(([k, v]) => `${k} ${Math.round(v)} MB`).join(', ');
}
const until = (pattern: string) => page.waitForFunction(p =>
  new RegExp(p, 'i').test(document.querySelector('#status')!.textContent!), pattern, { timeout: 100000, polling: 100 });

for (let run = 1; run <= runs; ++run) {
  if (run === 1 || !same) {
    await page.goto(server.resolvedUrls!.local[0]);
    await page.waitForFunction(() => document.querySelector('#folder'));
    await page.locator('#folder').setInputFiles(scene);
  }
  await page.waitForFunction(() => !(document.querySelector('#train') as HTMLButtonElement).disabled, null, { timeout: 30000 });
  await page.locator('#train').click();
  await until('training|step');
  await until('^trained|error');
  console.log(`run ${run}: ${(await page.locator('#status').innerText()).split('\n')[0]}, ${await memory()}`);
}
await browser.close();
await server.close();
process.exit(0);
