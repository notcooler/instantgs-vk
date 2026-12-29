// Loads the photos of a training: a pool of workers decodes them a little ahead of the C++ program, which takes them
// one by one in order (web/src/app_load.cpp).

/** lens: null, or fx, fy, cx, cy, k1, k2, p1, p2, width, height, zoom of the C++ Lens. */
export interface Photo { name: string; file: Blob; lens: number[] | null }
export interface DecodeJob extends Photo { row: number; resolution: number }
/** Either pixels (RGB, 3 bytes each) or an error that names the photo. */
export interface DecodeResult {
  row: number; width?: number; height?: number; pixels?: Uint8Array<ArrayBuffer>; error?: string;
}

const MEMORY = 1 << 30;  // for all workers together; decoding takes about 12 bytes per pixel of the file

/** pixels: of the largest photo file. */
export function poolSize(pixels: number, cores = navigator.hardwareConcurrency || 4): number {
  return Math.max(1, Math.min(8, cores - 2, Math.floor(MEMORY / (12 * Math.max(1, pixels)))));
}

export class PhotoPool {
  #photos: Photo[];
  #resolution: number;
  #ahead: number;
  #workers: Worker[] = [];
  #idle: Worker[] = [];
  #results = new Map<number, DecodeResult>();
  #next = 0;                 // first photo that no worker has been given
  #taken = 0;                // photos asked for so far
  #failure?: string;         // of a worker itself
  #closed = false;
  #wake = () => {};

  constructor(photos: Photo[], resolution: number, workers: number) {
    this.#photos = photos;
    this.#resolution = resolution;
    this.#ahead = 2 * workers;
    for (let i = 0; i < Math.min(workers, photos.length); ++i) {
      const worker = new Worker(new URL('./decode-worker.ts', import.meta.url), { type: 'module' });
      worker.onmessage = ({ data }: MessageEvent<DecodeResult>) => {
        this.#results.set(data.row, data);
        this.#idle.push(worker);
        this.#feed();
        this.#wake();
      };
      worker.onerror = e => {
        e.preventDefault();
        this.#failure = `cannot start the photo decoder${e.message ? `: ${e.message}` : ''}`;
        this.#wake();
      };
      this.#workers.push(worker);
      this.#idle.push(worker);
    }
    this.#feed();
  }

  #feed() {
    const end = Math.min(this.#photos.length, this.#taken + this.#ahead);
    while (!this.#closed && this.#idle.length && this.#next < end) {
      const row = this.#next++;
      this.#idle.pop()!.postMessage({ ...this.#photos[row], row, resolution: this.#resolution } satisfies DecodeJob);
    }
  }

  /** The photos in order, one per call; one call at a time. Undefined after close(), also if that comes meanwhile. */
  async take(): Promise<DecodeResult | undefined> {
    const row = this.#taken++;
    this.#feed();
    while (!this.#closed && !this.#failure && !this.#results.has(row))
      await new Promise<void>(resolve => { this.#wake = resolve; });
    if (this.#closed) return undefined;
    const result = this.#results.get(row) ?? { row, error: this.#failure };
    this.#results.delete(row);
    return result;
  }

  close() {
    this.#closed = true;
    for (const w of this.#workers) w.terminate();
    this.#workers = this.#idle = [];
    this.#results.clear();
    this.#wake();
  }
}

/** What C++ calls as Module.app.photos. */
export class PhotoLoader {
  #module: () => any;
  #pool?: PhotoPool;
  #photo?: DecodeResult;

  constructor(module: () => any) { this.#module = module; }

  /** job: { resolution, pixels, photos: [{ path, lens }] }; the paths are files of the mounted scene. */
  start(job: string) {
    const { resolution, pixels, photos } = JSON.parse(job), { FS } = this.#module();
    this.#pool = new PhotoPool(photos.map((p: { path: string; lens: number[] | null }) => ({
      name: p.path.replace(/^\/scene\//, ''), file: FS.lookupPath(p.path).node.contents, lens: p.lens,
    })), resolution, poolSize(pixels));
  }

  /** 0: the next photo is there and its width and height are at `size`; 1: stopped; 2: failed, see error(). */
  async take(size: number): Promise<number> {
    this.#photo = await this.#pool?.take();
    if (!this.#photo) return 1;
    if (!this.#photo.pixels) return 2;
    const heap: Uint8Array = this.#module().HEAPU8;
    new Int32Array(heap.buffer, size >>> 0, 2).set([this.#photo.width!, this.#photo.height!]);
    return 0;
  }

  copy(to: number) {
    this.#module().HEAPU8.set(this.#photo!.pixels!, to >>> 0);
    this.#photo = undefined;
  }

  get error() { return this.#photo?.error ?? ''; }

  /** Ends the workers; a take() under way returns 1. */
  close() {
    this.#pool?.close();
    this.#pool = undefined;
  }
}
