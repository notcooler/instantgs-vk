// Runs the C++ tests on WebGPU:  node --experimental-wasm-jspi web/tests/run.ts [--chrome] [--build DIR] test_core ...
// Without names, every test in the list. Node uses Dawn (npm webgpu), --chrome an installed Chrome with its own profile.
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import type { Result } from './harness.ts';

const web = dirname(dirname(fileURLToPath(import.meta.url)));
const READY = ['test_core', 'test_primitives', 'test_packed', 'test_data'];  // grows as shaders are ported

const args = process.argv.slice(2), chrome = args.includes('--chrome'), at = args.indexOf('--build');
const folder = at >= 0 ? args.splice(at, 2)[1] : 'build';
const names = args.filter(a => !a.startsWith('--'));
const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => k.startsWith('INSTANTGS_'))) as Record<string, string>;

async function nodeRunner() {
  if (typeof (WebAssembly as any).Suspending !== 'function') throw new Error('start node with --experimental-wasm-jspi');
  const { create, globals } = await import('webgpu');
  Object.assign(globalThis, globals);
  Object.defineProperty(navigator, 'gpu', { value: create([]) });
  const { runProgram } = await import('./harness.ts');
  const root = join(web, 'shaders'), sources = new Map<string, string>();
  for (const f of readdirSync(root, { recursive: true, encoding: 'utf8' }))
    if (f.endsWith('.wgsl')) sources.set(f.replaceAll('\\', '/'), readFileSync(join(root, f), 'utf8'));
  return {
    run: async (name: string) =>
      runProgram((await import(pathToFileURL(join(web, folder, `${name}.js`)).href)).default, sources, [], env),
    close: async () => {},
  };
}

async function chromeRunner() {
  const { createServer } = await import('vite'), { chromium } = await import('playwright-core');
  const server = await createServer({ root: web, configFile: false, logLevel: 'error', server: { port: 0, host: '127.0.0.1' },
    optimizeDeps: { noDiscovery: true } });
  await server.listen();
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  const page = await browser.newPage();
  page.on('pageerror', e => console.error(`[page] ${e.message}`));
  await page.goto(`${server.resolvedUrls!.local[0]}tests/page.html`);
  await page.waitForFunction('window.runTest');
  console.log(`Chrome ${browser.version()}`);
  return {
    run: (name: string) => page.evaluate(job => (window as any).runTest(job),
      { name, folder: relative(web, join(web, folder)).replaceAll('\\', '/'), args: [], env }) as Promise<Result>,
    close: async () => { await browser.close(); await server.close(); },
  };
}

const runner = await (chrome ? chromeRunner() : nodeRunner());
let failed = 0;
for (const name of names.length ? names : READY) {
  if (!existsSync(join(web, folder, `${name}.js`))) throw new Error(`${name} is not built in web/${folder}`);
  const r = await runner.run(name), ok = r.code === 0 && !r.messages.length;
  if (!ok) ++failed;
  console.log(r.output.trimEnd());
  for (const m of r.messages.slice(0, 5)) console.log(`  [webgpu] ${m}`);
  console.log(`${ok ? 'pass' : 'FAIL'}  ${name}  ${r.seconds.toFixed(1)} s\n`);
}
await runner.close();
process.exit(failed ? 1 : 0);
