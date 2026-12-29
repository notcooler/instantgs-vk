// Decodes photos with the C++ code of the native program, see web/src/decode.cpp. One of several, see decode.ts.
import factory from '../build/decode.js';
import type { DecodeJob, DecodeResult } from './decode.ts';

const ready: Promise<any> = factory();
// The page gets every failure as a result, also that this module cannot start.
ready.catch(() => {});

async function decode({ row, name, file, resolution, lens }: DecodeJob): Promise<DecodeResult> {
  let at = 0, module: any;
  try {
    const bytes = new Uint8Array(await file.arrayBuffer().catch(e => {
      throw new Error(`${name}: cannot read this photo (${(e as Error).message})`);
    }));
    module = await ready;
    at = module._malloc(bytes.length || 1) >>> 0;
    if (!at) throw new Error(`${name}: not enough memory to decode this photo`);
    module.HEAPU8.set(bytes, at);
    const pixels = module.ccall('decodePhoto', 'number',
      ['number', 'number', 'string', 'number', lens ? 'array' : 'number'],
      [at, bytes.length, name, resolution, lens ? new Uint8Array(new Float64Array(lens).buffer) : 0]) >>> 0;
    if (!pixels) throw new Error(module.UTF8ToString(module._decodeError()));
    const width: number = module._decodedWidth(), height: number = module._decodedHeight();
    return { row, width, height, pixels: module.HEAPU8.slice(pixels, pixels + width * height * 3) };
  } catch (e) {
    const message = String((e as Error)?.message || e);
    return { row, error: message.startsWith(name) ? message : `${name}: ${message}` };
  } finally {
    if (at) module._free(at);
  }
}

self.onmessage = async ({ data }: MessageEvent<DecodeJob>) => {
  const result = await decode(data);
  self.postMessage(result, { transfer: result.pixels ? [result.pixels.buffer] : [] });
};
