// Uses the page in Chrome like a person:  node web/tests/app.test.ts SCENE_FOLDER [--shots DIR] [--url URL]
//     [--native PROGRAM]
// Trains with the page's defaults, changes nothing in the scene folder. --url tests a page that is already served.
// --native compares saved models and scores with that instantgs binary.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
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

// ---- loading: web/app/loading.ts, decode.ts ----

type Lens = number[] | null;
/** SHA-256 of the pixels that the decode workers make, in the page; a photo without `path` has the given bytes. */
const decodeInPage = (photos: { name: string; lens: Lens; bytes?: number[] }[], resolution: number) =>
  page.evaluate(async ({ photos, resolution }) => {
    const { PhotoPool } = await import(/* @vite-ignore */ '/app/decode.ts' as string);
    const chosen = [...(document.querySelector('#folder') as HTMLInputElement).files!];
    const pool = new PhotoPool(photos.map(({ name, lens, bytes }) => ({ name, lens, file: bytes
      ? new Blob([new Uint8Array(bytes)]) : chosen.find(f => f.webkitRelativePath.endsWith(`/${name}`)) })),
      resolution, 4);
    const out: string[] = [];
    for (const _ of photos) {
      const r = await pool.take();
      if (r.error) { out.push(r.error); continue; }
      const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', r.pixels));
      out.push(`${r.width}x${r.height} ${[...hash].map(b => b.toString(16).padStart(2, '0')).join('')}`);
    }
    pool.close();
    return out;
  }, { photos, resolution });

async function checkDecoding() {
  const native = ['test_data.exe', 'test_data'].map(f => join(web, '..', 'build', f)).find(existsSync);
  if (!native) return check('decodes like the native program', false, 'build the native tests: no build/test_data');
  const folder = join(scene, 'images'), names = readdirSync(folder).filter(f => /\.(jpe?g|png)$/i.test(f)).sort();
  const lens = [900, 880, 500, 260, -0.12, 0.03, 0.002, -0.001, 979, 546, 1.05];
  const photos = [0, 1, 2, 3].map(k =>
    ({ name: `images/${names[k * (names.length >> 2)]}`, lens: k % 2 ? lens : null }));
  const temporary = mkdtempSync(join(tmpdir(), 'igs-app-test-'));
  try {
    for (const resolution of [1, 4, -1]) {
      const want = photos.map((p, i) => {
        const raw = join(temporary, `${i}.raw`);
        const size = execFileSync(native, ['image', join(scene, p.name), String(resolution), raw,
          ...(p.lens ?? []).map(String)], { encoding: 'utf8' });
        return `${size.trim().replace(' ', 'x')} ${createHash('sha256').update(readFileSync(raw)).digest('hex')}`;
      });
      const got = await decodeInPage(photos, resolution);
      check(`decodes the same bytes as the native program, -r ${resolution}`, want.join() === got.join(),
        want.join() === got.join() ? `${want.length} photos` : `${want} but ${got}`);
    }
  } finally {
    rmSync(temporary, { recursive: true });
  }
  const cut = [...readFileSync(join(scene, photos[0].name)).subarray(0, 20000)];
  const broken = await decodeInPage([photos[0], { name: 'images/cut.jpg', lens: null, bytes: cut },
    { name: 'images/none.png', lens: null, bytes: [] }, photos[1]], 8);
  check('names a broken photo and goes on', !/images/.test(broken[0] + broken[3]) &&
    /^images\/cut\.jpg: cannot decode/.test(broken[1]) && /^images\/none\.png: cannot decode/.test(broken[2]),
    broken.slice(1, 3).join('; '));
}

/** A worker of its own gets the scene with one photo broken, then with one missing. */
async function checkBrokenScenes() {
  const [broken, missing] = await page.evaluate(async () => {
    const { pickedFiles, sceneFiles } = await import(/* @vite-ignore */ '/app/loading.ts' as string);
    const { files } = sceneFiles(pickedFiles((document.querySelector('#folder') as HTMLInputElement).files!)).scenes[0];
    const worker = new Worker('/app/worker.ts?worker_file&type=module', { type: 'module' });
    const answer = (last: string) => new Promise<string>(resolve => {
      worker.onmessage = ({ data }) => {
        if (data.type === 'error') resolve(data.message); else if (data.type === last) resolve(`only ${last}`);
      };
    });
    const canvas = new OffscreenCanvas(64, 64);
    worker.postMessage({ type: 'canvas', canvas }, [canvas]);
    const at = files.findIndex((f: any) => f.path.startsWith('images/')) + 40, victim = files[at];
    const cut = { path: victim.path, file: new File([victim.file.slice(0, 30000)], 'cut.jpg') };
    const out: string[] = [];
    let next = answer('trained');
    worker.postMessage({ type: 'scene', files: files.with(at, cut), options: [] });
    worker.postMessage({ type: 'train', options: ['-r', '8'] });
    out.push(`${victim.path}|${await next}`);
    next = answer('scene');
    worker.postMessage({ type: 'scene', files: files.toSpliced(at, 1), options: [] });
    out.push(`${victim.path}|${await next}`);
    worker.terminate();
    return out;
  });
  const names = (text: string) => text.split('|')[1].includes(text.split('|')[0]);
  check('names a broken photo when training', names(broken) && /cannot decode/.test(broken), broken.split('|')[1]);
  check('names a missing photo', names(missing) && /^\S+\|1 of the \d+ photos/.test(missing), missing.split('|')[1]);
}

async function checkSceneFinding() {
  const find = (paths: string[], images?: string) => page.evaluate(async ({ paths, images }) => {
    const { sceneFiles } = await import(/* @vite-ignore */ '/app/loading.ts' as string);
    const { scenes, problem } = sceneFiles(paths.map(path => ({ path, file: new File([], 'x') })), images);
    return { problem, scenes: scenes.map((s: any) => `${s.name}:${s.photos}:${s.files.map((f: any) => f.path)}`) };
  }, { paths, images });
  const sparse = (root: string) => ['cameras', 'images', 'points3D'].map(f => `${root}sparse/0/${f}.bin`);
  const truck = [...sparse('tandt/truck/'),
    ...['images/a/1.JPG', 'images/b/2.png', 'x.txt'].map(f => `tandt/truck/${f}`)];
  const one = await find(truck), two = await find([...truck, ...sparse('tandt/bike/'), 'tandt/bike/images/1.jpg']);
  const expected = `tandt/truck:2:${sparse('')},images/a/1.JPG,images/b/2.png`;
  check('finds a scene below the chosen folder', one.scenes.join() === expected, one.scenes[0]);
  check('offers several scenes', two.scenes.length === 2 && /^tandt\/bike:1:/.test(two.scenes[0]));
  const problems: [string[], RegExp][] = [
    [[], /empty/], [['a/images/1.jpg'], /no camera positions/],
    [sparse('a/'), /no JPEG or PNG photos in its folder "images"/],
    [[...sparse('a/'), 'a/images_4/1.jpg'], /photos in "images_4"/], [['sparse/0/images.bin'], /folder above/],
    [['0/images.bin'], /folder above/], [['a/sparse/0/images.txt'], /Convert/], [['a/b.txt'], /no scene/],
    [['a/sparse/0/images.bin', 'a/images/1.jpg'], /cameras\.bin and .*points3D\.bin/]];
  const wrong: string[] = [];
  for (const [paths, expected] of problems) {
    const r = await find(paths);
    if (r.scenes.length || !expected.test(r.problem)) wrong.push(`${paths}: ${r.problem}`);
  }
  check('explains what is missing', !wrong.length, wrong.join('; '));
  check('finds photos in another folder',
    (await find([...sparse('a/'), 'a/images_4/1.jpg'], 'images_4')).scenes.length === 1);

  // A real drop of the scene folder.
  await page.evaluate(async () => {
    const { droppedFiles, sceneFiles } = await import(/* @vite-ignore */ '/app/loading.ts' as string);
    document.ondragover = e => e.preventDefault();
    document.ondrop = async e => {
      e.preventDefault();
      (window as any).dropped = sceneFiles(await droppedFiles(e.dataTransfer!)).scenes.map((s: any) => s.photos);
    };
  });
  const devtools = await page.context().newCDPSession(page);
  const data = { items: [], files: [scene], dragOperationsMask: 1 };
  for (const type of ['dragEnter', 'dragOver', 'drop'] as const)
    await devtools.send('Input.dispatchDragEvent', { type, x: 5, y: 5, data });
  const dropped = await page.waitForFunction('window.dropped', undefined, { timeout: 10000 })
    .then(h => h.jsonValue(), String);
  await page.evaluate(() => { document.ondrop = document.ondragover = null; });
  const photos = readdirSync(join(scene, 'images')).length;
  check('takes a dropped folder', String(dropped) === String(photos), `${dropped} of ${photos} photos`);
}

/** What the worker told the page about loading and memory, after a whole training. */
async function checkEvents() {
  const events: any[] = await page.evaluate(() => (window as any).events);
  const sceneEvent = events.find(e => e.type === 'scene'), trained = events.findLast(e => e.type === 'trained');
  const last = events.findLastIndex(e => e.phase === 'photos' && !e.done);
  const photos = events.slice(last).filter(e => e.phase === 'photos');
  check('reports every photo', photos.length === photos[0].total + 1 && photos.every((e, i) => e.done === i),
    `${photos.at(-1).done} of ${photos[0].total}`);
  const { estimateBytes, estimates } = sceneEvent, MiB = (b: number) => Math.round(b / 2 ** 20);
  check('estimates the GPU memory', Math.abs(estimateBytes / trained.peakBytes - 1) < 0.15 &&
    estimates.map((e: any) => e.resolution).join() === '1,2,4,8' &&
    estimates.slice(1).every((e: any, i: number) => e.bytes < estimates[i].bytes && e.width < estimates[i].width),
    `${MiB(estimateBytes)} MiB, used ${MiB(trained.peakBytes)}; ${estimates.map((e: any) => MiB(e.bytes))}`);
}

try {
  await page.addInitScript(() => {  // keeps what the worker sends
    const events: object[] = (window as any).events = [], Original = Worker;
    window.Worker = class extends Original {
      constructor(url: string | URL, options?: WorkerOptions) {
        super(url, options);
        if (/worker/.test(String(url)) && !events.length)
          this.addEventListener('message', ({ data }) => {
            if (/scene|progress|trained/.test(data.type)) events.push(data);
          });
      }
    };
  });
  await page.goto(url ?? `${server!.resolvedUrls!.local[0]}`);
  await until(/version/, 20);
  await page.locator('#folder').setInputFiles(scene);
  check('reads the scene', /photos/.test(await until(/photos/, 20)), await status());
  if (!url) {  // these need the TypeScript files
    await checkDecoding();
    await checkBrokenScenes();
    await checkSceneFinding();
  }
  await page.locator('#train').click();
  await until(/photos [1-9]/, 20);
  await page.locator('#stop').click();
  const early = await until(/Trained|training/, 10);
  check('stops while loading photos', / 0 Gaussians, stopped/.test(early), early);
  await page.locator('#train').click();
  await until(/training [1-9]/, 60);
  const during = await picture('during');
  check('shows a picture while training', during.spread > 10, JSON.stringify(during));
  const text = await until(/Trained/, 90);
  await checkEvents();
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
