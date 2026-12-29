// Uses the page in Chrome like a person:  node web/tests/app.test.ts SCENE_FOLDER [--shots DIR] [--url URL]
//     [--native PROGRAM]
// Trains with the page's defaults, changes nothing in the scene folder. --url tests a page that is already served.
// --native compares saved models and scores with that instantgs binary.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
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
    if (new RegExp(pattern, 'i').test(text)) return text;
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
/** Mean difference of two screenshots of the view, 0 to 255. */
async function difference(a: Buffer, b: Buffer) {
  return page.evaluate(async pictures => {
    const [p, q] = await Promise.all(pictures.map(async data => {
      const image = await createImageBitmap(await (await fetch(`data:image/png;base64,${data}`)).blob());
      const c = new OffscreenCanvas(600, 400).getContext('2d')!;
      c.drawImage(image, 0, 0, 600, 400);
      return c.getImageData(0, 0, 600, 400).data;
    }));
    return p.reduce((sum, v, i) => sum + Math.abs(v - q[i]), 0) / p.length;
  }, [a.toString('base64'), b.toString('base64')]);
}
const view = () => page.locator('#view').screenshot();
/** Does something and tells how much the view differs once that is drawn. */
async function changedBy(action: () => Promise<unknown>) {
  const before = await view();
  await action();
  await page.waitForTimeout(400);
  return difference(before, await view());
}
async function drag(dx: number, dy: number) {
  const box = (await page.locator('#view').boundingBox())!, x = box.x + box.width / 2, y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + dx, y + dy, { steps: 6 });
  await page.mouse.up();
}

/** The controls of the view; needs a trained model. */
async function checkView() {
  const still = await changedBy(async () => {});
  check('the view stands still by itself', still < 0.01, still.toFixed(3));
  const start = await view(), moves: [string, () => Promise<unknown>][] = [
    ['dragging orbits', () => drag(150, 40)],
    ['the wheel zooms', async () => { await page.mouse.wheel(0, -300); }],
    ['a double click sets the centre and changes nothing else', () => page.mouse.dblclick(400, 420)],
    ['W flies', () => page.keyboard.press('w', { delay: 300 })],
    ['arrow keys orbit', () => page.locator('#view').press('ArrowLeft', { delay: 300 })],
    ['N shows the next photo\'s position', () => page.keyboard.press('n')],
  ];
  for (const [what, action] of moves) {
    const d = await changedBy(action), quiet = /changes nothing/.test(what);
    if (quiet) await page.waitForTimeout(1000);  // the mark fades
    check(what, quiet ? d < 2 : d > 3, d.toFixed(1));
  }
  await page.keyboard.press('p');
  await page.waitForTimeout(400);
  const back = await difference(start, await view());
  check('P leads back to the first position', back < 1, back.toFixed(2));
  const photo = await changedBy(() => page.locator('#compare').click());
  check('the photo lies exactly over the view', photo > 0.5 && photo < 25, photo.toFixed(1));
  await page.locator('#compare').click();

  await page.setViewportSize({ width: 1000, height: 700 });
  await page.waitForTimeout(500);
  const small = await view();
  await page.setViewportSize({ width: 600, height: 900 });
  await page.waitForTimeout(500);
  const wide = await page.evaluate(() => document.documentElement.scrollWidth);
  check('fits narrow windows', wide <= 600, `${wide} px`);
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.waitForTimeout(500);
  const same = await difference(start, await view()), other = await difference(start, small);
  check('follows the size of the window', same < 1 && other > 1, `${same.toFixed(2)}, ${other.toFixed(1)}`);
}

/** Every length that the page offers must fit the schedule: the scene is read again and the options are checked. */
async function checkSettings() {
  const reread = () => page.waitForTimeout(900), failed = () => page.locator('#error').isVisible();
  const lengths = [['standard', 1], ['standard', 730], ['high', 1], ['high', 99999], ['standard', 7000]];
  for (const [preset, steps] of lengths) {
    await page.locator('#preset').selectOption(String(preset));
    await page.locator('#iterations').fill(String(steps));
    await page.locator('#iterations').blur();
    await reread();
    check(`${preset} with ${await page.locator('#iterations').inputValue()} steps is valid`, !await failed(),
      await status());
  }
  await page.locator('#preset').selectOption('standard');
  await page.locator('#advanced summary').click();
  const usual = await page.locator('#options').inputValue();
  await page.locator('#options').fill('--no_such_option');
  await page.locator('#options').blur();
  await reread();
  const text = await page.locator('#error').innerText();
  check('explains a wrong option', /extra options is not valid/.test(text), text.replaceAll('\n', ' '));
  await page.locator('#options').fill(usual);
  await page.locator('#options').blur();
  await reread();
  check('the error goes away when it is corrected', !await failed());

  // With too little memory for full size, automatic takes less and full size gives a warning.
  const shownSize = () => page.locator('#size option:checked').innerText(), full = await shownSize();
  await page.locator('#budget option').first().evaluate(o => { (o as HTMLOptionElement).value = '1.5'; });
  await page.locator('#budget').selectOption('1.5');
  const less = await shownSize();
  check('automatic size fits the memory', less !== full && !await page.locator('#smaller').isVisible(), `${full}; ${less}`);
  await page.locator('#size').selectOption('1');
  const warning = await page.locator('#memory').innerText();
  await page.locator('#smaller').click();
  check('warns about too large photos and offers less', /may fail/.test(warning) && await shownSize() === less, warning);
  await page.locator('#budget').selectOption('4');
  await page.locator('#advanced summary').click();
}

/** Drops two scenes at once; of the second one most photos are missing. */
async function checkSeveralScenes() {
  const temporary = mkdtempSync(join(tmpdir(), 'igs-app-test-')), few = join(temporary, 'few');
  try {
    cpSync(join(scene, 'sparse'), join(few, 'sparse'), { recursive: true });
    cpSync(join(scene, 'images', readdirSync(join(scene, 'images'))[0]), join(few, 'images', 'one.jpg'));
    const devtools = await page.context().newCDPSession(page);
    const data = { items: [], files: [scene, few], dragOperationsMask: 1 };
    for (const type of ['dragEnter', 'dragOver', 'drop'] as const)
      await devtools.send('Input.dispatchDragEvent', { type, x: 300, y: 300, data });
    await until(/2 scenes/, 10);
    if (shots) await page.screenshot({ path: join(shots, 'several.png') });
    await page.locator('#scenes button', { hasText: 'few' }).click();
    await page.locator('#error').waitFor({ timeout: 10000 });
    const text = await page.locator('#error-text').innerText();
    if (shots) await page.screenshot({ path: join(shots, 'error.png') });
    check('explains missing photos', /missing/.test(text), text);
    await page.locator('#scenes button', { hasNotText: 'few' }).click();
    check('lets one choose between scenes', /photos/.test(await until(/ready/, 20)), await status());
  } finally {
    rmSync(temporary, { recursive: true });
  }
}

async function checkWithoutWebGpu(address: string) {
  const old = await browser.newPage();
  await old.addInitScript(() => Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined }));
  await old.goto(address);
  const text = await old.locator('#stage').innerText();
  check('says what is needed without WebGPU',
    /cannot use the graphics card/.test(text) && /Chrome or Edge/.test(text) &&
    await old.locator('#train').isDisabled());
  if (shots) await old.screenshot({ path: join(shots, 'without_webgpu.png') });
  await old.close();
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
  const address = url ?? server!.resolvedUrls!.local[0];
  await checkWithoutWebGpu(address);
  await page.goto(address);
  await until(/version/, 20);
  await page.locator('#folder').setInputFiles(scene);
  check('reads the scene', /photos/.test(await until(/photos/, 20)), await status());
  await checkSettings();
  await checkSeveralScenes();
  if (!url) {  // these need the TypeScript files
    await checkDecoding();
    await checkBrokenScenes();
    await checkSceneFinding();
  }
  await page.locator('#train').click();
  await until(/photos [1-9]/, 20);
  await page.locator('#stop').click();
  const early = await until(/Stopped|training/, 10);
  check('stops while loading photos', /Stopped while reading/.test(early) &&
    !await page.locator('#save').isVisible() && await page.locator('#train').isEnabled(), early);
  await page.locator('#train').click();
  await until(/training [1-9]/, 60);
  const during = await picture('during');
  check('shows a picture while training', during.spread > 10, JSON.stringify(during));
  await until(/training [3-9]\d\d/, 60);
  const orbit = await changedBy(() => drag(200, 0));
  check('can be orbited while training', orbit > 3, orbit.toFixed(1));
  await page.keyboard.press('r');
  const text = await until(/Trained/, 90);
  await checkEvents();
  check('trains', !/stopped/.test(text), text);
  await page.waitForTimeout(300);
  const after = await picture('after');
  check('shows the result', after.spread > 10, JSON.stringify(after));

  await checkView();

  const download = page.waitForEvent('download');
  await page.locator('#save').click();
  const file = await download, ply = readFileSync(await file.path());
  const head = ply.subarray(0, 2000).toString('latin1'), count = Number(/element vertex (\d+)/.exec(head)?.[1]);
  check('saves a complete PLY', ply.length === head.indexOf('end_header\n') + 11 + count * 248, `${count} Gaussians`);

  await page.locator('#train').click();
  await until(/training [1-9]\d/, 60);
  await page.locator('#stop').click();
  check('stops and trains a second time', /stopped/.test(await until(/Trained/, 20)), await status());

  await checkPicker(page, check, !url);
  await checkOutput(page, check, scene, native);
} catch (e) {
  check('finishes', false, (e as Error).message);
}
check('talks to no other server', hosts.size === 1, [...hosts].join(' '));
check('no errors on the console', !complaints.length, complaints.slice(0, 3).join('; '));
await browser.close();
await server?.close();
process.exit(failures ? 1 : 0);
