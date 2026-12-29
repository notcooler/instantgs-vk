// Owns the GPU and the C++ module. C++ can pause for the GPU, but only one call may be under way: jobs run in order.
import factory from '../build/app.js';
import { Gpu } from '../src/gpu.ts';
import { Presenter } from '../src/present.ts';
import { PictureTimer } from './liveview.ts';
import { PhotoLoader } from './decode.ts';
import { Output } from './output.ts';
import type { FromWorker, ToWorker, View } from './protocol.ts';

const files = import.meta.glob('../shaders/**/*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const sources = new Map(Object.entries(files).map(([path, text]) => [path.replace('../shaders/', ''), text]));
const send = (message: FromWorker) => self.postMessage(message);
const log = (line: string) => send({ type: 'log', line });

const timer = new PictureTimer();
let module: any, presenter: Presenter | undefined, view: View | undefined, stopping = false, training = false;
let moved = false, jobs = Promise.resolve();
let output: Output | undefined;

const gpu = new Gpu(sources, () => module.HEAPU8);
const host = {
  event: (json: string) => send(JSON.parse(json)),
  stopping() { timer.step(); return stopping; },  // asked once after every training step
  photos: new PhotoLoader(() => module),
  view(at: number) {
    if (!view || !timer.due(moved, training)) return false;
    moved = false;
    timer.drew();
    const { buffer } = module.HEAPU8 as Uint8Array;
    new Float32Array(buffer, at >>> 0, 21).set([...view.view, ...view.centre, view.tanX, view.tanY]);
    new Int32Array(buffer, (at >>> 0) + 84, 2).set([view.width, view.height]);
    return true;
  },
  write: (at: number, bytes: number) => output!.write(module.HEAPU8.slice(at >>> 0, (at >>> 0) + (bytes >>> 0))),
  points(at: number, count: number, stride: number) {
    const all = new Float32Array((module.HEAPU8 as Uint8Array).buffer, at >>> 0, count * 3);
    const xyz = new Float32Array(Math.ceil(count / stride) * 3);
    for (let i = 0; i * stride < count; ++i) xyz.set(all.subarray(3 * i * stride, 3 * i * stride + 3), 3 * i);
    self.postMessage({ type: 'points', xyz } satisfies FromWorker, { transfer: [xyz.buffer] });
  },
  present: (color: number, width: number, height: number) => presenter?.present(color, width, height),
};

const call = (name: string, types: string[] = [], args: unknown[] = []): Promise<number> =>
  module.ccall(name, 'number', types, args, { async: true });

let canvas: OffscreenCanvas;
async function openGpu() {
  presenter = undefined;
  if (await call('appOpen') === 0) presenter = new Presenter(gpu, canvas);
}

function run(job: () => Promise<unknown>, name?: ToWorker['type'] & (FromWorker & { type: 'finished' })['job']) {
  // A driver reset takes the GPU away. The next thing that the page asks for starts with a new one.
  jobs = jobs.then(async () => { if (gpu.lost) await openGpu(); }).then(job).then(() => {}, e => send({ type: 'error', message: String((e as Error)?.message ?? e) }))
    .then(() => { if (name) send({ type: 'finished', job: name }); });
}

/** Draws the trained model when the camera moves; while training, C++ draws between steps. */
let rendering = false;
function renderSoon() {
  if (rendering || training) return;
  rendering = true;
  run(async () => {
    rendering = false;
    // 0: drawn, 3: the picture before is not finished. It is looked at once more then, in case it has to be repeated.
    if ([0, 3].includes(await call('appRender')) && !training) setTimeout(renderSoon, 4);
  });
}

function mount(scene: (ToWorker & { type: 'scene' })['files']) {
  const { FS, WORKERFS } = module;
  if (FS.analyzePath('/scene').exists) FS.unmount('/scene'); else FS.mkdir('/scene');
  FS.mount(WORKERFS, { blobs: scene.map(f => ({ name: f.path, data: f.file })) }, '/scene');
}

self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  switch (data.type) {
    case 'canvas':
      run(async () => {
        module = await factory({ gpu, app: host, print: log, printErr: log });
        canvas = data.canvas;
        await openGpu();
      }, 'canvas');
      break;
    case 'scene':
      run(async () => { mount(data.files); await call('appScene', ['string'], [data.options.join('\n')]); }, 'scene');
      break;
    case 'train':
      stopping = false;
      run(async () => {
        training = true;
        try { await call('appTrain', ['string'], [data.options.join('\n')]); } finally { training = false; }
        moved = true;
        renderSoon();
      }, 'train');
      break;
    case 'stop':
      stopping = true;
      host.photos.close();
      break;
    case 'view':
      view = data.view;
      moved = true;
      renderSoon();
      break;
    case 'save':
      run(async () => {
        output = new Output(data.format, data.file);
        const failed = await call('appSave', ['number'], [data.format === 'standard' ? 1 : 0]);
        const result = await output.close(!failed);
        if (result) send(result);
      }, 'save');
  }
};
