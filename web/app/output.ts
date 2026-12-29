// Saving a model. The worker makes the file piece by piece, so it is never in memory as a whole: the pieces go straight
// to disk or into a Blob, which browsers keep on disk when it is large.
import type { Format, FromWorker, ToWorker } from './protocol.ts';

export const FILE_NAMES: Record<Format, string> = { standard: 'model.ply', instantgs: 'point_cloud.ply' };

/** In the worker: takes the pieces of one file. */
export class Output {
  #name: string;
  #file?: FileSystemFileHandle;
  #stream?: Promise<FileSystemWritableFileStream>;
  #pieces: Blob[] = [];
  #bytes = 0;
  #error?: Error;

  constructor(format: Format, file?: FileSystemFileHandle) {
    this.#name = file?.name ?? FILE_NAMES[format];
    this.#file = file;
  }

  /** False if it failed; close() then tells why. */
  async write(piece: Uint8Array<ArrayBuffer>): Promise<boolean> {
    try {
      this.#bytes += piece.length;
      if (this.#file) await (await (this.#stream ??= this.#file.createWritable())).write(piece);
      else this.#pieces.push(new Blob([piece]));
      return true;
    } catch (e) {
      this.#error = e as Error;
      return false;
    }
  }

  /** What to tell the page. A file that is not complete is dropped, and one that it would replace stays as it was. */
  async close(complete: boolean): Promise<FromWorker | undefined> {
    if (!complete) {
      await this.#stream?.then(s => s.abort()).catch(() => {});
      if (this.#error) throw new Error(`cannot save ${this.#name}: ${this.#error.message}`);
      return;  // C++ has reported it
    }
    if (!this.#file) return { type: 'saved', name: this.#name, data: new Blob(this.#pieces) };
    await (await this.#stream!).close();
    return { type: 'written', name: this.#name, bytes: this.#bytes };
  }
}

type Picker = (options: object) => Promise<FileSystemFileHandle>;

/**
 * In the page, from a click: asks where to save where browsers allow that, and has the worker write there. Otherwise the
 * worker answers with 'saved', to be passed to download(). False if the user closed the dialog.
 */
export async function save(format: Format, send: (message: ToWorker) => void): Promise<boolean> {
  const picker = (globalThis as { showSaveFilePicker?: Picker }).showSaveFilePicker;
  let file: FileSystemFileHandle | undefined;
  try {
    file = await picker?.({ suggestedName: FILE_NAMES[format],
      types: [{ description: 'Gaussian splats', accept: { 'application/octet-stream': ['.ply'] } }] });
  } catch (e) {
    if ((e as Error).name === 'AbortError') return false;  // else (not allowed here): download it
  }
  send({ type: 'save', format, file });
  return true;
}

export function download({ name, data }: { name: string; data: Blob }) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(data);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
}
