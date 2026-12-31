// Runs C++ programs on WebGPU, in Node with Dawn (npm webgpu) or in an installed Chrome with a profile of its own:
//   node --experimental-wasm-jspi web/tests/run.ts [--chrome] [--build DIR] [test_core ...]     default: every test
//   INSTANTGS_STORAGE_BUFFERS=10 node ...            as on a GPU that allows only 10 storage buffers per shader (Macs)
//   ... [--scene FOLDER] instantgs -- train -s /scene -m /out --eval                             one program
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import type { Result } from './harness.ts';

const web = dirname(dirname(fileURLToPath(import.meta.url)));
const READY = ['test_core', 'test_primitives', 'test_packed', 'test_data', 'test_densify', 'test_init',
  'test_loss', 'test_optimizer', 'test_stats', 'test_metrics', 'test_raster'];

const args = process.argv.slice(2), split = args.indexOf('--'), program = split >= 0 ? args.splice(split).slice(1) : [];
const option = (name: string) => {
  const at = args.indexOf(name);
  return at >= 0 ? args.splice(at, 2)[1] : undefined;
};
const folder = option('--build') ?? 'build', sceneFolder = option('--scene'), chrome = args.includes('--chrome');
const scene = sceneFolder && resolve(sceneFolder), names = args.filter(a => !a.startsWith('--'));
const env: Record<string, string> = {};
for (const [k, v] of Object.entries(process.env)) if (k.startsWith('INSTANTGS_')) env[k] = v!;
const echo = program.length ? (line: string) => console.log(line) : undefined;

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
    run: async (name: string) => {
      const { default: factory } = await import(pathToFileURL(join(web, folder, `${name}.js`)).href);
      return runProgram(factory, sources, program, env, scene, echo);
    },
    close: async () => {},
  };
}

async function chromeRunner() {
  const { createServer } = await import('vite'), { chromium } = await import('playwright-core');
  const server = await createServer({ root: web, configFile: false, logLevel: 'error',
    server: { port: 0, host: '127.0.0.1', hmr: false }, optimizeDeps: { noDiscovery: true } });
  await server.listen();
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  const page = await browser.newPage();
  page.on('pageerror', e => console.error(`[page] ${e.message}`));
  if (echo) await page.exposeFunction('echo', echo);
  await page.goto(`${server.resolvedUrls!.local[0]}tests/page.html`);
  await page.waitForFunction('window.runTest');
  if (scene) await page.locator('#scene').setInputFiles(scene);
  console.log(`Chrome ${browser.version()}`);
  return {
    run: (name: string) => page.evaluate(job => (window as any).runTest(job),
      { name, folder: folder.replaceAll('\\', '/'), args: program, env }) as Promise<Result>,
    close: async () => { await browser.close(); await server.close(); },
  };
}

const runner = await (chrome ? chromeRunner() : nodeRunner());
let failed = 0;
for (const name of names.length ? names : READY) {
  if (!existsSync(join(web, folder, `${name}.js`))) throw new Error(`${name} is not built in web/${folder}`);
  const r = await runner.run(name), ok = r.code === 0 && !r.messages.length;
  if (!ok) ++failed;
  if (!echo) console.log(r.output.trimEnd());
  for (const m of r.messages.slice(0, 5)) console.log(`  [webgpu] ${m}`);
  console.log(`${ok ? 'pass' : 'FAIL'}  ${name}  ${r.seconds.toFixed(1)} s\n`);
}
await runner.close();
process.exit(failed ? 1 : 0);
