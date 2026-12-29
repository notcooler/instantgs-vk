// The npm package: trains 3D Gaussian splats from a COLMAP scene on the visitor's own GPU. See README.md.
import { Controls } from '../app/controls.ts';
import { add, centreOf, depthAt, dot, poseOf, sub, unit, upOf } from '../app/geometry.ts';
import { pictureSize } from '../app/liveview.ts';
import { optionsOf, validSteps } from '../app/settings.ts';
import type { PresetName } from '../app/settings.ts';
import type { Format, FromWorker, MemoryEstimate, SceneCamera, SceneFile, ToWorker, View } from '../app/protocol.ts';

export { droppedFiles, pickedFiles, sceneFiles } from '../app/loading.ts';
export type { ChosenFile, Found, Scene } from '../app/loading.ts';
export type { Format, MemoryEstimate, SceneCamera, SceneFile, View };

export interface TrainerOptions {
  /** Shows the training live. The trainer takes the canvas over; its size on the page may change at any time. */
  canvas?: HTMLCanvasElement;
  /** Mouse, touch and keyboard move the camera of the canvas. Default true. */
  controls?: boolean;
  /** Lines that the C++ program prints. */
  onLog?: (line: string) => void;
}

export interface TrainOptions {
  /** Size of the photos: 'auto' is full size but at most 1600 pixels wide; 2, 4 and 8 divide it. Default 'auto'. */
  photoSize?: 'auto' | 1 | 2 | 4 | 8;
  /** 'high' takes about four times as long. Default 'standard'. */
  quality?: PresetName;
  /** 200 to 30000; the whole schedule is stretched to it. Default 1000, or 1600 for 'high'. */
  steps?: number;
  background?: 'black' | 'white';
  /** Holds back every 8th photo and scores the result with them. */
  score?: boolean;
  /** More options of `instantgs train`, one string per word. Default: --compact_box_mult 0.7 --lambda_dssim 1 */
  extra?: string[];
}

export interface SceneInfo {
  photos: number;
  points: number;
  /** Pixels of the first photo's camera. */
  width: number;
  height: number;
  cameras: SceneCamera[];
  /** GPU memory that training will need, by photo size. Browsers do not tell how much there is. */
  memory: MemoryEstimate[];
}

export interface Progress {
  phase: 'photos' | 'training' | 'scoring';
  done: number;
  total: number;
  gaussians: number;
}

export interface TrainResult {
  seconds: number;
  gaussians: number;
  peakBytes: number;
  /** Ended early by the signal. The model is what it was then; without Gaussians there is none. */
  stopped: boolean;
  scores?: { photos: number; psnr: number; ssim: number };
}

export interface TrainCall {
  onProgress?: (progress: Progress) => void;
  /** Ends the training early. The promise still resolves, with stopped: true. */
  signal?: AbortSignal;
}

/** What this browser lacks for training, or undefined if it should work. */
export function missingFeature(): string | undefined {
  if (!globalThis.isSecureContext) return 'a secure context (https or localhost)';
  if (!(navigator as { gpu?: unknown }).gpu) return 'WebGPU';
  if (!('Suspending' in WebAssembly)) return 'WebAssembly JavaScript Promise Integration';
  if (typeof OffscreenCanvas === 'undefined') return 'OffscreenCanvas';
}

type Job = (FromWorker & { type: 'finished' })['job'];

export class Trainer {
  /** Name of the graphics card, as far as the browser tells. */
  gpu = '';
  /** Version of InstantGS. */
  version = '';

  #worker: Worker;
  #options: TrainerOptions;
  #job?: { name: Job; listen: (message: FromWorker) => void; end: (error?: Error) => void };
  #disposed = false;
  #controls?: Controls;
  #observer?: ResizeObserver;
  #redraw = 0;
  #cameras: SceneCamera[] = [];
  #photoPixels = 0;
  #busy = false;

  /** Starts the worker and the GPU. Fails if the browser cannot do it. */
  static async create(options: TrainerOptions = {}): Promise<Trainer> {
    const missing = missingFeature();
    if (missing) throw new Error(`InstantGS cannot run here: this browser lacks ${missing}`);
    const trainer = new Trainer(options);
    try { await trainer.#open(); } catch (e) { trainer.dispose(); throw e; }
    return trainer;
  }

  private constructor(options: TrainerOptions) {
    this.#options = options;
    this.#worker = new Worker(new URL('../app/worker.ts', import.meta.url), { type: 'module' });
    this.#worker.onmessage = ({ data }: MessageEvent<FromWorker>) => this.#receive(data);
    this.#worker.onerror = e => {
      e.preventDefault();
      this.#job?.end(new Error(e.message || 'the InstantGS worker could not be loaded'));
    };
  }

  async #open() {
    const { canvas } = this.#options;
    const offscreen = canvas ? canvas.transferControlToOffscreen() : new OffscreenCanvas(16, 16);
    await this.#run('canvas', { type: 'canvas', canvas: offscreen }, message => {
      if (message.type === 'ready') { this.gpu = message.gpu; this.version = message.version; }
    }, [offscreen]);
    if (!canvas) return;
    if (this.#options.controls ?? true) {
      canvas.style.touchAction = 'none';
      if (canvas.tabIndex < 0) canvas.tabIndex = 0;  // arrow keys orbit when it has the focus
    }
    this.#controls = new Controls(canvas, () => this.#show(), () => {});
    this.#observer = new ResizeObserver(() => this.#show());
    this.#observer.observe(canvas);
  }

  #send(message: ToWorker, transfer: Transferable[] = []) { this.#worker.postMessage(message, transfer); }

  #receive(message: FromWorker) {
    if (message.type === 'log') return this.#options.onLog?.(message.line);
    this.#job?.listen(message);
    if (message.type === 'finished' && message.job === this.#job?.name) this.#job.end();
  }

  /** Sends a job and waits for its end; the first error is the result. */
  #run(name: Job, message: ToWorker, listen: (message: FromWorker) => void, transfer?: Transferable[]): Promise<void> {
    if (this.#disposed) return Promise.reject(new Error('this trainer was disposed'));
    if (this.#job) return Promise.reject(new Error(`the trainer is still busy (${this.#job.name})`));
    return new Promise((resolve, reject) => {
      let failure: Error | undefined;
      this.#job = {
        name,
        listen: m => {
          if (m.type === 'error') failure ??= new Error(m.message);
          else listen(m);
        },
        end: error => {
          this.#job = undefined;
          if (error ?? failure) reject(error ?? failure);
          else resolve();
        },
      };
      this.#send(message, transfer);
    });
  }

  /**
   * Reads a COLMAP scene: files with paths relative to its folder, such as sparse/0/images.bin and images/a.jpg. Get them
   * from pickedFiles or droppedFiles with sceneFiles, or make them from fetched Blobs.
   */
  async load(files: SceneFile[], options: TrainOptions = {}): Promise<SceneInfo> {
    let info: SceneInfo | undefined, radius = 1;
    let points: Float32Array = new Float32Array();
    await this.#run('scene', { type: 'scene', files, options: toOptions(options) }, m => {
      if (m.type === 'points') points = m.xyz;
      if (m.type !== 'scene') return;
      radius = m.radius;
      info = { photos: m.photos, points: m.points, width: m.width, height: m.height, cameras: m.cameras,
        memory: m.estimates ?? [] };
    });
    if (!info) throw new Error('the scene could not be read');
    this.#cameras = info.cameras;
    this.#photoPixels = info.width * info.height;
    if (this.#controls) {
      this.#controls.points = points;
      this.#controls.up = upOf(info.cameras);
      this.#controls.speed = radius * 0.4;
      this.#controls.enabled = this.#options.controls ?? true;
      this.showCamera(0);
    }
    return info;
  }

  /** Trains the loaded scene. Can be called again, with other options. */
  async train(options: TrainOptions = {}, { onProgress, signal }: TrainCall = {}): Promise<TrainResult> {
    let result: TrainResult | undefined, scores: TrainResult['scores'];
    const stop = () => this.#send({ type: 'stop' });
    const training = this.#run('train', { type: 'train', options: toOptions(options) }, m => {
      if (m.type === 'progress') onProgress?.({ phase: m.phase, done: m.done, total: m.total, gaussians: m.gaussians });
      if (m.type === 'trained')
        result = { seconds: m.seconds, gaussians: m.gaussians, peakBytes: m.peakBytes, stopped: m.stopped };
      if (m.type === 'scores') scores = { photos: m.photos, psnr: m.psnr, ssim: m.ssim };
    });
    if (signal?.aborted) stop();
    signal?.addEventListener('abort', stop, { once: true });
    this.#busy = true;
    this.#show();
    try { await training; } finally {
      signal?.removeEventListener('abort', stop);
      this.#busy = false;
    }
    this.#show();
    if (!result) throw new Error('the training ended without a result');
    return scores ? { ...result, scores } : result;
  }

  /** The trained model as a PLY: 'standard' for SuperSplat, PlayCanvas, Spark and others (default), or InstantGS's own. */
  async save(format: Format = 'standard'): Promise<Blob> {
    let data: Blob | undefined;
    await this.#run('save', { type: 'save', format }, m => { if (m.type === 'saved') data = m.data; });
    return data!;
  }

  /** Writes the PLY straight into a file, for example one from showSaveFilePicker. Returns its size in bytes. */
  async saveTo(file: FileSystemFileHandle, format: Format = 'standard'): Promise<number> {
    let bytes = 0;
    await this.#run('save', { type: 'save', format, file }, m => { if (m.type === 'written') bytes = m.bytes; });
    return bytes;
  }

  /** Moves the live view to a photo of the scene (index into SceneInfo.cameras). */
  showCamera(index: number) {
    const camera = this.#cameras[index], controls = this.#controls;
    if (!camera) throw new RangeError(`there is no camera ${index}`);
    if (!controls) return;
    const pose = controls.pose = poseOf(camera.view), centre = centreOf(this.#cameras);
    controls.tanY = camera.tanY;
    const seen = centre && dot(unit(sub(centre, pose.position)), pose.forward) > 0.5;
    const depth = depthAt(controls.points, pose, 0, 0, camera.tanY) ?? controls.speed * 2;
    controls.pivot = seen ? centre : add(pose.position, pose.forward, depth);
    this.#show();
  }

  /** Sets the camera of the live view yourself; use controls: false with it. */
  setView(view: View) { if (!this.#disposed) this.#send({ type: 'view', view }); }

  #show() {
    if (this.#redraw || !this.#cameras.length) return;
    this.#redraw = requestAnimationFrame(() => {
      this.#redraw = 0;
      const { canvas } = this.#options, controls = this.#controls;
      if (!canvas || !controls || this.#disposed || !canvas.clientWidth || !canvas.clientHeight) return;
      const size = pictureSize(canvas.clientWidth, canvas.clientHeight, devicePixelRatio, this.#busy, this.#photoPixels);
      const { tanY } = controls;
      this.setView({ view: controls.matrix(), centre: controls.pose.position, tanX: tanY * size.width / size.height, tanY,
        ...size });
    });
  }

  /** Ends the worker and frees the GPU. Calls under way fail. */
  dispose() {
    if (this.#disposed) return;
    this.#disposed = true;
    this.#worker.terminate();
    this.#observer?.disconnect();
    this.#controls?.dispose();
    cancelAnimationFrame(this.#redraw);
    this.#job?.end(new Error('this trainer was disposed'));
  }
}

const RECOMMENDED = ['--compact_box_mult', '0.7', '--lambda_dssim', '1'];
function toOptions(o: TrainOptions): string[] {
  const quality = o.quality ?? 'standard';
  return [...optionsOf({ resolution: String(o.photoSize === undefined || o.photoSize === 'auto' ? -1 : o.photoSize),
    preset: quality, steps: validSteps(quality, o.steps ?? NaN), white: o.background === 'white',
    holdBack: o.score ?? false, extra: '' }), ...(o.extra ?? RECOMMENDED)];
}
