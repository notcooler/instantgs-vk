// The part of app.test.ts about saving and scoring. Speaks to the page's worker directly, whatever the page looks like.
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import type { Page } from 'playwright-core';

type Check = (what: string, ok: boolean, detail?: string) => void;
const OPTIONS = ['--compact_box_mult', '0.7', '--lambda_dssim', '1', '--eval', '-r', '4'];

/** Before the page loads: keeps its worker and what that says. Without the save dialog, which a test cannot use. */
export function watchWorker(page: Page) {
  return page.addInitScript(() => {
    const w = window as any;
    w.showSaveFilePicker = undefined;
    w.heard = [];
    w.Worker = class extends Worker {
      constructor(url: string | URL, options?: WorkerOptions) {
        super(url, options);
        this.addEventListener('message', ({ data }) => {
          if (data?.type === 'ready') w.trainer ??= this;  // the first; tests start others
          if (this === w.trainer) w.heard.push(data);
        });
      }
    };
  });
}

interface Ply { count: number; blocks: number; bytes: Buffer; at: number; offsets: Map<string, number>; stride: number }
function parse(bytes: Buffer): Ply {
  const at = bytes.indexOf('end_header\n') + 11, offsets = new Map<string, number>();
  let stride = 0, count = 0, blocks = 0;
  for (const line of bytes.subarray(0, at).toString('latin1').split('\n')) {
    const [kind, a, b] = line.split(' ');
    if (kind === 'element') { if (a === 'vertex') count = Number(b); else blocks = Number(b); }
    if (kind === 'property' && !blocks) { offsets.set(b, stride); stride += a === 'float' ? 4 : 1; }
  }
  return { count, blocks, bytes, at, offsets, stride };
}
/** Largest difference between the float columns of two files. */
function difference(a: Ply, b: Ply, names: string[]) {
  let worst = 0;
  for (const n of names) {
    const from = a.at + a.offsets.get(n)!, to = b.at + b.offsets.get(n)!;
    for (let i = 0; i < a.count; ++i)
      worst = Math.max(worst,
        Math.abs(a.bytes.readFloatLE(from + i * a.stride) - b.bytes.readFloatLE(to + i * b.stride)));
  }
  return worst;
}

/** Trains with --eval, waits for the scores, saves both layouts in both ways; with `native`, asks that program too. */
export async function checkOutput(page: Page, check: Check, scene: string, native?: string) {
  const until = (type: string, seconds: number) => page.evaluate(async job => {
    const w = window as any, end = Date.now() + job.seconds * 1000;
    for (;;) {
      const found = w.heard.find((m: any) => m.type === job.type);
      if (found) return found;
      const error = w.heard.find((m: any) => m.type === 'error');
      if (error || Date.now() > end) throw new Error(`waiting for "${job.type}": ${error?.message ?? 'too long'}`);
      await new Promise(r => setTimeout(r, 20));
    }
  }, { type, seconds });
  const send = (message: object) => page.evaluate(m => {
    const w = window as any;
    w.heard.length = 0;
    w.trainer.postMessage(m);
  }, message);

  await send({ type: 'train', options: OPTIONS });
  await page.evaluate(() => (window as any).trainer.postMessage({ type: 'stop' }));
  const { gaussians } = await until('trained', 10);
  await send({ type: 'save', format: 'standard' });
  const none = await until('error', 10).then(m => m.message, String);
  check('without a model there is nothing to save or score', gaussians === 0 && /no trained model/.test(none), none);

  await send({ type: 'train', options: OPTIONS });
  await until('trained', 60);
  const scores = await until('scores', 60);
  check('scores the held-out photos', scores.photos > 0 && scores.psnr > 15 && scores.ssim > 0.5 && scores.ssim < 1,
    `${scores.photos} photos, PSNR ${scores.psnr.toFixed(4)}, SSIM ${scores.ssim.toFixed(5)}`);

  const folder = mkdtempSync(join(tmpdir(), 'instantgs-output-'));
  try {
    const files: Record<string, Ply> = {};
    for (const format of ['standard', 'instantgs']) {
      await send({ type: 'save', format });
      await until('saved', 30);
      const download = page.waitForEvent('download');
      await page.evaluate(() => {
        const a = document.createElement('a'), saved = (window as any).heard.find((m: any) => m.type === 'saved');
        a.href = URL.createObjectURL(saved.data);
        a.download = saved.name;
        a.click();
      });
      const path = join(folder, `${format}.ply`);
      await (await download).saveAs(path);
      const ply = files[format] = parse(readFileSync(path));
      check(`saves a whole file: ${format}`, ply.count > 0 && ply.stride === (format === 'standard' ? 248 : 101) &&
        ply.blocks === (format === 'standard' ? 0 : Math.ceil(ply.count / 32)) &&
        ply.bytes.length === ply.at + ply.count * ply.stride + ply.blocks * 45, `${ply.count} Gaussians`);

      // A file of the browser's private storage stands in for one that the user picked.
      const same = await page.evaluate(async layout => {
        const w = window as any, blob: Blob = w.heard.find((m: any) => m.type === 'saved').data;
        const root = await navigator.storage.getDirectory(), file = await root.getFileHandle('t.ply', { create: true });
        w.heard.length = 0;
        w.trainer.postMessage({ type: 'save', format: layout, file });
        while (!w.heard.some((m: any) => m.type === 'written' || m.type === 'error'))
          await new Promise(r => setTimeout(r, 20));
        const hash = async (b: Blob) =>
          new Uint8Array(await crypto.subtle.digest('SHA-256', await b.arrayBuffer())).join();
        const written = await file.getFile(), equal = await hash(written) === await hash(blob);
        await root.removeEntry('t.ply');
        return equal && w.heard.some((m: any) => m.type === 'written' && m.bytes === blob.size);
      }, format);
      check(`writes the same bytes straight into a file: ${format}`, same);
    }
    const refusal = await page.evaluate(async () => {  // a file that is gone by the time it is written
      const w = window as any, root = await navigator.storage.getDirectory();
      const folder = await root.getDirectoryHandle('gone', { create: true });
      const file = await folder.getFileHandle('t.ply', { create: true });
      await root.removeEntry('gone', { recursive: true });
      w.heard.length = 0;
      w.trainer.postMessage({ type: 'save', format: 'standard', file });
      while (!w.heard.some((m: any) => m.type === 'written' || m.type === 'error'))
        await new Promise(r => setTimeout(r, 20));
      return w.heard.filter((m: any) => m.type === 'error').map((m: any) => m.message).join(' | ');
    });
    check('says why a file cannot be written', /^cannot save t.ply: [^|]+$/.test(refusal), refusal);

    const names = [...files.standard.offsets.keys()], own = names.filter(n => !/^(n.|f_rest_\d+|rot_.)$/.test(n));
    check('both layouts hold the same model', files.standard.count === files.instantgs.count &&
      difference(files.standard, files.instantgs, own) === 0);
    if (native) askNative(resolve(native), scene, folder, files, scores, names, check);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
}

function askNative(program: string, scene: string, folder: string, files: Record<string, Ply>,
                   scores: { psnr: number; ssim: number }, names: string[], check: Check) {
  const model = (name: string, ply: Ply) => {
    const path = join(folder, name), at = join(path, 'point_cloud', 'iteration_1000');
    mkdirSync(at, { recursive: true });
    writeFileSync(join(at, 'point_cloud.ply'), ply.bytes);
    writeFileSync(join(path, 'config.json'), JSON.stringify({ source_path: scene, model_path: path, eval: true,
      images: 'images', resolution: 4, compact_box_mult: 0.7 }));
    return path;
  };
  const run = (...args: string[]) => execFileSync(program, args, { encoding: 'utf8', timeout: 120_000 });

  const exported = join(folder, 'exported.ply');
  run('export', '-m', model('own', files.instantgs), '-o', exported);
  const ply = parse(readFileSync(exported)), rest = names.filter(n => n.startsWith('f_rest'));
  const others = names.filter(n => !n.startsWith('f_rest'));
  // The layout stores SH coefficients in 8 bits, with a common scale for 32 Gaussians.
  const sh = difference(files.standard, ply, rest), other = difference(files.standard, ply, others);
  check('the native program reads the InstantGS layout', ply.count === files.standard.count && other === 0 && sh < 0.05,
    `largest difference of SH coefficients ${sh.toFixed(4)}, of the rest ${other}`);

  const text = run('render', '-m', model('standard', files.standard));
  const value = (name: string) => Number(new RegExp(`${name} *: +([\\d.]+)`).exec(text)?.[1]);
  // The same file can differ by 0.03 dB in one photo between Chrome and Vulkan, whose compilers round differently.
  const psnr = value('PSNR') - scores.psnr, ssim = value('SSIM') - scores.ssim;
  check('the native program gives the same scores', Math.abs(psnr) < 0.002 && Math.abs(ssim) < 2e-5,
    `PSNR ${value('PSNR')}, ${psnr.toExponential(1)} apart; SSIM ${value('SSIM')}, ${ssim.toExponential(1)} apart`);
}

/** The page's side of saving, with a stand-in for the browser's dialog. module: the page serves its TypeScript files. */
export async function checkPicker(page: Page, check: Check, module: boolean) {
  await page.evaluate(() => {
    const w = window as any;
    w.heard.length = 0;
    w.showSaveFilePicker = async (o: any) =>
      (await navigator.storage.getDirectory()).getFileHandle(o.suggestedName, { create: true });
  });
  await page.locator('#save').click();
  const written = await page.waitForFunction("window.heard.find(m => m.type === 'written')", null, { timeout: 30_000 })
    .then(h => h.jsonValue() as Promise<{ name: string; bytes: number }>);
  const status = await page.locator('#status').innerText(), size = await page.evaluate(async () => {
    const root = await navigator.storage.getDirectory(), file = await (await root.getFileHandle('model.ply')).getFile();
    await root.removeEntry('model.ply');
    (window as any).showSaveFilePicker = undefined;
    return file.size;
  });
  check('the button saves into the chosen file', written.name === 'model.ply' && size === written.bytes && size > 1e6 &&
    /^Saved model\.ply, \d+ MB$/.test(status), status);
  if (!module) return;
  const result = await page.evaluate(async () => {
    const w = window as any, original = w.showSaveFilePicker, sent: any[] = [];
    const { save } = await import(/* @vite-ignore */ new URL('app/output.ts', location.href).href);
    const outcomes: unknown[] = [];
    for (const picker of [async (o: any) => ({ name: o.suggestedName }), undefined,
      async () => { throw new DOMException('closed', 'AbortError'); },
      async () => { throw new DOMException('not here', 'SecurityError'); }]) {
      w.showSaveFilePicker = picker;
      outcomes.push(await save('standard', (m: any) => sent.push(m.file?.name ?? 'download')));
    }
    w.showSaveFilePicker = original;
    return JSON.stringify([outcomes, sent]);
  });
  check('asks where to save, or downloads',
    result === '[[true,true,false,true],["model.ply","download","download"]]', result);
}
