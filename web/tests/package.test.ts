// Installs the built package in a new project and uses it there, without a bundler and with Vite:
//   npm run build:package && node tests/package.test.ts SCENE_FOLDER
import { execSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer as createHttp } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { build, createServer, preview } from 'vite';

const web = dirname(dirname(fileURLToPath(import.meta.url))), scene = resolve(process.argv[2]);
const project = mkdtempSync(join(tmpdir(), 'instantgs-package-'));
let failures = 0;
const check = (what: string, ok: boolean, detail = '') => {
  if (!ok) ++failures;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'}  ${what}${detail && `  (${detail})`}`);
};
const npm = (command: string, cwd: string) => execSync(`npm ${command}`, { cwd, encoding: 'utf8', stdio: 'pipe' }).trim();

const tarball = npm(`pack --silent --pack-destination "${project}"`, join(web, 'dist-package'));
writeFileSync(join(project, 'package.json'), '{ "name": "user", "private": true, "type": "module" }');
npm(`install --no-audit --no-fund --offline "./${tarball}"`, project);
mkdirSync(join(project, 'src'));
writeFileSync(join(project, 'src/main.ts'), `
import { Trainer, missingFeature, pickedFiles, sceneFiles } from 'instantgs-web';
import type { Progress, TrainResult } from 'instantgs-web';
Object.assign(window, { lib: { Trainer, missingFeature, pickedFiles, sceneFiles } });
export async function typed(t: Trainer): Promise<number> {
  const r: TrainResult = await t.train({ photoSize: 2, quality: 'high' }, { onProgress: (p: Progress) => p.done });
  // @ts-expect-error: not a size
  void t.train({ photoSize: 3 });
  return r.gaussians;
}`);
const html = (script: string) => '<!doctype html><link rel="icon" href="data:,"><input type="file" id="folder" ' +
  'webkitdirectory><canvas id="view" style="width: 800px; height: 450px"></canvas>' + script;
writeFileSync(join(project, 'index.html'), html('<script type="module" src="./src/main.ts"></script>'));
writeFileSync(join(project, 'plain.html'), html(`<script type="importmap">
  { "imports": { "instantgs-web": "./node_modules/instantgs-web/index.js" } }</script>
  <script type="module">import * as lib from 'instantgs-web'; window.lib = lib;</script>`));
writeFileSync(join(project, 'tsconfig.json'), JSON.stringify({ compilerOptions: { target: 'es2022', module: 'esnext',
  moduleResolution: 'bundler', strict: true, noEmit: true, lib: ['es2022', 'dom', 'dom.iterable'], types: [] }, include: ['src'] }));
try {
  execSync(`node "${join(web, 'node_modules/typescript/bin/tsc')}" -p .`, { cwd: project, encoding: 'utf8', stdio: 'pipe' });
  check('the types work in a strict project', true);
} catch (e) { check('the types work in a strict project', false, (e as { stdout: string }).stdout.slice(0, 600)); }

const config = { root: project, configFile: false as const, logLevel: 'error' as const,
  optimizeDeps: { exclude: ['instantgs-web'] }, worker: { format: 'es' as const } };  // what the README says
const browser = await chromium.launch({ channel: 'chrome', headless: true });

/** Everything once if full, else one short training. */
async function use(name: string, url: string, full: boolean) {
  console.log(name);
  const page = await browser.newPage(), complaints: string[] = [];
  page.on('pageerror', e => complaints.push(e.message));
  page.on('console', m => { if (m.type() === 'error') complaints.push(m.text()); });
  try {
    await page.goto(url);
    await page.waitForFunction(() => 'lib' in window, null, { timeout: 20000 });
    await page.locator('#folder').setInputFiles(scene);
    const r = await page.evaluate(async everything => {
      const { Trainer, missingFeature, pickedFiles, sceneFiles } = (window as any).lib;
      const out: Record<string, any> = { missing: missingFeature() };
      const t = await Trainer.create({ canvas: document.querySelector('#view') });
      out.gpu = t.gpu;
      out.version = t.version;
      const { files } = sceneFiles(pickedFiles((document.querySelector('#folder') as HTMLInputElement).files)).scenes[0];
      const info = await t.load(files);
      out.photos = info.photos;
      out.memory = info.memory.length;
      const phases = new Set<string>();
      const first = t.train({ photoSize: 2, score: true }, { onProgress: (p: any) => phases.add(p.phase) });
      out.busy = await t.train().then(() => 'no error', (e: Error) => e.message);
      out.first = await first;
      out.phases = [...phases];
      const ply: Blob = await t.save();
      out.bytes = ply.size;
      out.head = await ply.slice(0, 60).text();
      if (everything) {
        const stop = new AbortController();
        out.stopped = await t.train({ photoSize: 4 }, { signal: stop.signal,
          onProgress: (p: any) => { if (p.phase === 'training' && p.done >= 100) stop.abort(); } });
        out.own = (await t.save('instantgs')).size;
        out.wrong = await t.train({ extra: ['--nonsense'] }).then(() => 'no error', (e: Error) => e.message);
        t.showCamera(5);
        const pending = t.train({ photoSize: 4 }).then(() => 'no error', (e: Error) => e.message);
        t.dispose();
        out.disposed = await pending;
        // Without a canvas, and from Blobs as fetch gives them.
        const quiet = await Trainer.create();
        await quiet.load(await Promise.all(files.map(async (f: any) => ({ path: f.path, file: new Blob([await f.file.arrayBuffer()]) }))));
        out.quiet = await quiet.train({ photoSize: 4 });
        quiet.dispose();
      }
      return out;
    }, full);
    check('starts', !r.missing && !!r.gpu && /^\d+\.\d+\.\d+/.test(r.version), `${r.gpu}, ${r.version}`);
    check('reads the scene', r.photos > 100 && r.memory === 4, `${r.photos} photos`);
    check('trains and scores', r.first.gaussians > 1e5 && r.first.scores?.psnr > 20 && r.phases.length === 3,
      `${r.first.seconds.toFixed(1)} s, ${r.first.gaussians} Gaussians, ${r.first.scores?.psnr.toFixed(2)} dB`);
    check('refuses a second call meanwhile', /still busy/.test(r.busy), r.busy);
    check('saves a PLY', r.bytes > 248 * r.first.gaussians && r.head.startsWith('ply'), `${Math.round(r.bytes / 1e6)} MB`);
    if (full) {
      check('stops on a signal and keeps the model', r.stopped.stopped && r.stopped.gaussians > 0 && r.own > 0);
      check('rejects a wrong option', /nonsense/.test(r.wrong), r.wrong);
      check('dispose ends a training', /disposed/.test(r.disposed), r.disposed);
      check('works without a canvas and with Blobs', r.quiet.gaussians > 1e5 && !r.quiet.stopped, `${r.quiet.seconds.toFixed(1)} s`);
    }
  } catch (e) { check('finishes', false, (e as Error).message.slice(0, 400)); }
  check('no errors on the console', !complaints.length, complaints.slice(0, 3).join('; '));
  await page.close();
}

const TYPES: Record<string, string> = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };
const plain = createHttp((q, r) => {
  try {
    const path = new URL(q.url!, 'http://x').pathname, body = readFileSync(join(project, path));
    r.setHeader('content-type', TYPES[extname(path)] ?? 'application/octet-stream').end(body);
  } catch { r.writeHead(404).end(); }
}).listen(0, '127.0.0.1');
await new Promise(done => plain.once('listening', done));
await use('Without a bundler', `http://127.0.0.1:${(plain.address() as { port: number }).port}/plain.html`, true);
plain.close();

const dev = await createServer({ ...config, server: { port: 0, host: '127.0.0.1' } });
await dev.listen();
await use('Vite development server', dev.resolvedUrls!.local[0], false);
await dev.close();

await build({ ...config, build: { target: 'es2024' } });
const built = await preview({ ...config, preview: { port: 0, host: '127.0.0.1' } });
await use('Vite build', built.resolvedUrls!.local[0], false);
await built.close();

await browser.close();
rmSync(project, { recursive: true, force: true });
process.exit(failures ? 1 : 0);
