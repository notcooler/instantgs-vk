// Owns the GPU and the C++ module. C++ can pause for the GPU, but only one call may be under way: jobs run in order.
import factory from '../build/app.js';
import { Gpu } from '../src/gpu.ts';
import { Presenter } from '../src/present.ts';
import { PhotoLoader } from './decode.ts';
import { Output } from './output.ts';
import type { FromWorker, ToWorker, View } from './protocol.ts';

const files = import.meta.glob('../shaders/**/*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const sources = new Map(Object.entries(files).map(([path, text]) => [path.replace('../shaders/', ''), text]));
const send = (message: FromWorker) => self.postMessage(message);
const log = (line: string) => send({ type: 'log', line });

const MAX_AGE = 100;  // ms after which a picture is drawn again although the camera has not moved, while training
let module: any, presenter: Presenter | undefined, view: View | undefined, stopping = false, training = false;
let moved = false, drawn = 0, jobs = Promise.resolve();
let output: Output | undefined, scoring = 0;  // number of the run whose photos are being scored

const gpu = new Gpu(sources, () => module.HEAPU8);
const host = {
  event: (json: string) => send(JSON.parse(json)),
  stopping: () => stopping,
  photos: new PhotoLoader(() => module),
  view(at: number) {
    if (!view || !(moved || (training && performance.now() - drawn > MAX_AGE))) return false;
    moved = false;
    drawn = performance.now();
    const { buffer } = module.HEAPU8 as Uint8Array;
    new Float32Array(buffer, at >>> 0, 21).set([...view.view, ...view.centre, view.tanX, view.tanY]);
    new Int32Array(buffer, (at >>> 0) + 84, 2).set([view.width, view.height]);
    return true;
  },
  write: (at: number, bytes: number) => output!.write(module.HEAPU8.slice(at >>> 0, (at >>> 0) + (bytes >>> 0))),
  present: (color: number, width: number, height: number) => presenter?.present(color, width, height),
};

const call = (name: string, types: string[] = [], args: unknown[] = []): Promise<number> =>
  module.ccall(name, 'number', types, args, { async: true });

function run(job: () => Promise<unknown>) {
  jobs = jobs.then(job).then(() => {}, e => send({ type: 'error', message: String((e as Error)?.message ?? e) }));
}

/** Draws the trained model when the camera moves; while training, C++ draws between steps. */
let rendering = false;
function renderSoon() {
  if (rendering || training) return;
  rendering = true;
  run(async () => {
    rendering = false;
    if (await call('appRender') === 2 && moved && !training) setTimeout(renderSoon, 5);
  });
}

/** Scores the held-out photos after training, one per job, so that other jobs need not wait for all of them. */
function score(id: number, photo = 0) {
  run(async () => {
    if (id === scoring && !photo) stopping = false;  // it may have been set to end the training
    if (id === scoring && await call('appScore', ['number'], [photo]) === 0) score(id, photo + 1);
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
        if (await call('appOpen') === 0) presenter = new Presenter(gpu, data.canvas);
      });
      break;
    case 'scene':
      ++scoring;
      run(async () => { mount(data.files); await call('appScene', ['string'], [data.options.join('\n')]); });
      break;
    case 'train': {
      const id = ++scoring;
      stopping = false;
      run(async () => {
        training = true;
        const failed = await call('appTrain', ['string'], [data.options.join('\n')]);
        training = false;
        moved = true;
        renderSoon();
        if (!failed) score(id);
      });
      break;
    }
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
      });
  }
};
