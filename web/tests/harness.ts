// Runs one C++ program compiled to WebAssembly, in Node or in a browser worker.
import { Gpu } from '../src/gpu.ts';

export interface Result { code: number; output: string; messages: string[]; seconds: number }

/** What appears as /scene: a folder's path in Node, its files (as an <input webkitdirectory> gives them) in browsers. */
export type Scene = string | File[] | undefined;

export async function runProgram(factory: (options: object) => Promise<any>, sources: Map<string, string>, args: string[],
                                 env: Record<string, string> = {}, scene?: Scene,
                                 echo?: (line: string) => void): Promise<Result> {
  let module: any, output = '';
  const gpu = new Gpu(sources, () => module.HEAPU8), print = (line: string) => { output += line + '\n'; echo?.(line); };
  if (env.INSTANTGS_STORAGE_BUFFERS) gpu.maxStorageBuffers = Number(env.INSTANTGS_STORAGE_BUFFERS);
  const start = performance.now();
  let code: number;
  try {
    module = await factory({ gpu, print, printErr: print, preRun: [(m: any) => Object.assign(m.ENV, env)] });
    if (scene) {
      module.FS.mkdir('/scene');
      if (typeof scene === 'string') module.FS.mount(module.NODEFS, { root: scene }, '/scene');
      else module.FS.mount(module.WORKERFS, { blobs: scene.map(f =>
        ({ name: f.webkitRelativePath.replace(/^[^/]*\//, ''), data: f })) }, '/scene');
    }
    code = await module.callMain(args);
  } catch (e) {  // C++ exceptions carry their message separately
    const error = e as any;
    output += `uncaught: ${error?.message || error}\n`;
    code = 1;
  }
  await new Promise(r => setTimeout(r, 20));  // late WebGPU errors
  return { code, output, messages: gpu.messages, seconds: (performance.now() - start) / 1000 };
}
