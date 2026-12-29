// Tests of web/src/gpu.ts and shader.ts without C++:  node web/tests/gpu.test.ts
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { create, globals } from 'webgpu';
import { Gpu } from '../src/gpu.ts';
import { assemble, groupSlots, parse } from '../src/shader.ts';

Object.assign(globalThis, globals);
Object.defineProperty(navigator, 'gpu', { value: create([]) });
const root = join(dirname(fileURLToPath(import.meta.url)), '../shaders'), sources = new Map<string, string>();
for (const f of readdirSync(root, { recursive: true, encoding: 'utf8' }))
  if (f.endsWith('.wgsl')) sources.set(f.replaceAll('\\', '/'), readFileSync(join(root, f), 'utf8'));

let failures = 0, checks = 0;
function check(what: string, got: unknown, want: unknown) {
  ++checks;
  if (JSON.stringify(got) === JSON.stringify(want)) return;
  ++failures;
  console.log(`FAIL ${what}\n  got  ${JSON.stringify(got)}\n  want ${JSON.stringify(want)}`);
}
const failsWith = (what: string, text: string, work: () => unknown) => {
  let message = 'no error';
  try { work(); } catch (e) { message = (e as Error).message; }
  check(`${what} (${message})`, message.includes(text), true);
};

const heap = new Uint8Array(1 << 20), view = new DataView(heap.buffer);
const gpu = new Gpu(sources, () => heap), HIGH = 2 ** 32;
if (await gpu.open(false) < 0) throw new Error(gpu.error);
let top = 16, value = 0;
const alloc = (bytes: number) => { const at = top; top += Math.ceil(bytes / 16) * 16; return at; };
type Item = number | { f: number } | { buffer: number; offset?: number };
/** A C++ struct: numbers are u32, {f} floats, {buffer} addresses with 8-byte alignment. */
function struct(items: Item[]) {
  let bytes = 0;
  const at = alloc(items.length * 8 + 8);
  for (const i of items) {
    if (typeof i === 'number') { view.setUint32(at + bytes, i, true); bytes += 4; }
    else if ('f' in i) { view.setFloat32(at + bytes, i.f, true); bytes += 4; }
    else {
      bytes = Math.ceil(bytes / 8) * 8;
      view.setUint32(at + bytes, i.offset ?? 0, true);
      view.setUint32(at + bytes + 4, i.buffer, true);
      bytes += 8;
    }
  }
  return { at, bytes: Math.ceil(bytes / 8) * 8 };
}
async function device(data: Uint32Array | Float32Array) {
  const id = await gpu.create(data.byteLength, 0, 0), at = alloc(data.byteLength);
  heap.set(new Uint8Array(data.buffer), at);
  gpu.write(id, at, data.byteLength, 0);
  return id;
}
async function read(id: number, words: number, offset = 0) {
  const at = alloc(words * 4), host = await gpu.create(words * 4, 2, at);
  gpu.begin();
  if (gpu.copy(id, host, words * 4, offset, 0) < 0) throw new Error(gpu.error);
  gpu.submit(++value);
  if (await gpu.wait(value) < 0) throw new Error(gpu.error);
  gpu.destroy(host);
  return new DataView(heap.slice(at, at + words * 4).buffer);
}
const floats = (d: DataView) => Array.from({ length: d.byteLength / 4 }, (_, i) => d.getFloat32(4 * i, true));
const uints = (d: DataView) => Array.from({ length: d.byteLength / 4 }, (_, i) => d.getUint32(4 * i, true));
async function run(name: string, items: Item[], groups = 1, spec: number[] = []) {
  const s = struct(items), at = alloc(16);
  spec.forEach((v, i) => view.setUint32(at + 4 * i, v, true));
  gpu.begin();
  const result = gpu.dispatch(name, s.at, s.bytes, groups, 1, 1, at, spec.length), error = gpu.error;
  gpu.submit(++value);
  const waited = await gpu.wait(value);
  return result < 0 ? error : waited < 0 ? gpu.error : 'ok';
}

// Struct layout: pointers inside an array of structs, padding before them, arrays of scalars, tables of buffers.
sources.set('t/nested.wgsl', `
params {
  dst: [f32]  level: [f32] x 3  scale: f32
  view: View x 2 { a: f32  R: f32 x 3  map: [u32]  b: i32 }
  last: u32 x 2
}
@id(0) override K: u32 = 7u;
@compute @workgroup_size(1) fn main() {
  for (var v = 0u; v < 2u; v++) {
    dst[v * 5u] = p.view[v].a * p.scale;
    dst[v * 5u + 1u] = p.view[v].R[0] + p.view[v].R[2];
    dst[v * 5u + 2u] = f32(map[v][1]);
    dst[v * 5u + 3u] = f32(p.view[v].b);
    dst[v * 5u + 4u] = f32(p.last[v] + K);
  }
  for (var k = 0; k < 3; k++) { dst[10 + k] = level[k][k]; }
}`);
{
  const dst = await device(new Float32Array(16)), a = await device(new Float32Array([1, 2, 3, 4])),
    maps = await device(new Uint32Array([10, 11, 12, 13]));
  // The array of structs starts at a multiple of 8, like each address in it: hence the zeros.
  check('nested struct runs', await run('t/nested', [
    { buffer: dst }, { buffer: a }, { buffer: a }, { buffer: a, offset: 4 }, { f: 2 }, 0,
    { f: 1.5 }, { f: 1 }, { f: 2 }, { f: 3 }, { buffer: maps }, 0xfffffffe, 0,
    { f: 2.5 }, { f: 4 }, { f: 5 }, { f: 6 }, { buffer: maps, offset: 8 }, 5, 0, 20, 30], 1, [100]), 'ok');
  check('nested struct values', floats(await read(dst, 13)), [3, 4, 11, -2, 120, 5, 10, 13, 5, 130, 1, 2, 4]);
}

// 12-byte vectors, and one buffer behind several names, two of them written.
sources.set('t/vec3.wgsl', `
params { src: [vec3f]  dst: [vec3f]  n: u32 }
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  dst[i] = src[i].zyx * 2.0;
  dst[i] += vec3f(src[(i + 1u) - 1u].x, 0.0, f32(p.n));
}`);
{
  const src = await device(new Float32Array([0, 1, 2, 3, 4, 5, 6])), dst = await device(new Float32Array(8));
  check('vec3 runs', await run('t/vec3', [{ buffer: src, offset: 4 }, { buffer: dst }, 9], 2), 'ok');
  check('vec3 values', floats(await read(dst, 6)), [7, 4, 11, 16, 10, 17]);
  check('vec3 in place runs', await run('t/vec3', [{ buffer: dst }, { buffer: dst }, 0], 1), 'ok');
  check('vec3 in place', floats(await read(dst, 6)), [44, 8, 14, 16, 10, 17]);
}

// Indirect arguments in a buffer that the dispatch writes; reading it as plain uint while another name is atomic.
sources.set('t/indirect.wgsl', `
params { counter: [u32]  n: [u32] }
@compute @workgroup_size(1) fn main() { atomicAdd(&counter[0], n[0]); }`);
{
  const b = await device(new Uint32Array([5, 0, 3, 2, 1, 0])), s = struct([{ buffer: b, offset: 4 }, { buffer: b }]);
  gpu.begin();
  check('indirect records', gpu.dispatchIndirect('t/indirect', s.at, s.bytes, b, 8, 0, 0), 0);
  check('fill records', gpu.fill(b, 0xffffffff, 20, 4), 0);
  gpu.submit(++value);
  check('indirect finishes', await gpu.wait(value), 0);
  check('indirect values', uints(await read(b, 6)), [5, 30, 3, 2, 1, 0xffffffff]);
}

// GPU time per zone, which the training report uses.
{
  const timed = new Gpu(sources, () => heap);
  if (await timed.open(true) < 0) throw new Error(timed.error);
  const big = await timed.create(64 << 20, 0, 0);
  sources.set('t/slow.wgsl', `params { a: [u32] }
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3u) {
      for (var k = 0u; k < 200u; k++) { a[(i.x * 97u + k * 4099u) & 0xffffffu] += k; }
    }`);
  const s = struct([{ buffer: big }]);
  timed.begin();
  timed.zone('short');
  check('zone dispatch', timed.dispatch('t/slow', s.at, s.bytes, 100, 1, 1, 0, 0), 0);
  timed.zone('long');
  for (let i = 0; i < 4; ++i) timed.dispatch('t/slow', s.at, s.bytes, 8000, 1, 1, 0, 0);
  timed.submit(1);
  check('zone finishes', await timed.wait(1), 0);
  const [short, long] = ['short', 'long'].map(z => timed.zones.get(z) ?? 0);
  check(`zone times are plausible (${short}, ${long} ms)`, long > 0.2 && long < 1000 && short < long, true);
  check('no complaints while timing', timed.messages, []);
  timed.close();
}

// Mistakes are reported, with the shader's name.
const silent = console.error;
let known = 0;
console.error = () => {};
{
  const b = await device(new Uint32Array(4));
  check('wrong struct', (await run('t/vec3', [{ buffer: b }, 1])).includes('t/vec3: its params block has 24 bytes'), true);
  check('misaligned', (await run('t/vec3', [{ buffer: b, offset: 4 }, { buffer: b, offset: 2 }, 1])).includes('offset of dst'), true);
  sources.set('t/bad.wgsl', 'params { a: [u32] }\n@compute @workgroup_size(1) fn main() { a[0] = 1.5; }');
  check('compile error', /t\/bad/.test(await run('t/bad', [{ buffer: b }])), true);
  check('works again afterwards', await run('t/indirect', [{ buffer: b }, { buffer: b, offset: 4 }]), 'ok');
  known = gpu.messages.length;
}
console.error = silent;
{
  const text = '@id(1) override A: u32 = 0u;\nparams { x: [u32]\n#if A\n y: [u32]\n#endif\n}\nfn main() {\n#if !A\n x[0] = 1u;\n' +
    '#else\n y[0] = 1u;\n#endif\n}';
  const slots = (spec: number[]) => parse('t/x', new Map([['t/x.wgsl', text]]), spec).slots.map(s => s.name);
  check('#if', [slots([]), slots([5, 0]), slots([0, 1])], [['x'], ['x'], ['y']]);
  failsWith('#if on something else', 'needs a specialization constant', () =>
    parse('t/x', new Map([['t/x.wgsl', 'params { a: u32 }\n#if B\n#endif']])));
}
failsWith('unknown include', 'no shader file nope', () =>
  parse('t/x', new Map([['t/x.wgsl', '#include "nope"\nparams { a: u32 }']])));
failsWith('vec parameter', 'use f32, u32, i32', () => parse('t/x', new Map([['t/x.wgsl', 'params { a: vec2f }']])));
{
  const many = parse('t/x', new Map([['t/x.wgsl', `params { ${Array.from({ length: 5 }, (_, i) => `b${i}: [u32]`).join(' ')} }
    fn main() { b0[0] = b1[0] + b2[0] + b3[0] + b4[0]; }`]]));
  check('separate bindings', groupSlots(many, [1, 2, 2, 3, 0], 8), [0, 1, 2, 3, 4]);
  check('merged when there are too many', groupSlots(many, [1, 2, 2, 3, 0], 4), [0, 1, 1, 2, 3]);
  check('merged when written', groupSlots(many, [2, 2, 2, 3, 3], 8), [0, 0, 0, 1, 2]);
  failsWith('too many', 'needs 4 buffers, the GPU allows 3', () => groupSlots(many, [1, 2, 2, 3, 0], 3));
}

// Every shader file that is not yet used by a ported test must at least compile, with everything mentioned.
sources.set('t/common.wgsl', `
#include "common/sh_rest.wgsl"
#include "common/cameras.wgsl"
#include "common/atomic_float.wgsl"
params {
  cams: [vec4f]
#if PACKED
  sh_rest: [u32]
#else
  sh_rest: [f32]
#endif
  out: [u32]
}
@compute @workgroup_size(1) fn main() {
  let cam = camera(0u);
  let c = shColor(vec3f(1.0), 0u, 3, vec3f(1.0, 2.0, 3.0), cam.campos);
  let R = quatToRotation(activateRotation(vec4f(1.0, 0.5, 0.2, 0.1)));
  var grad = mat3x3f();
  let g = ProjGrad(vec2f(1.0), vec3f(1.0), maskClamped(c.rgb, c.clamp_bits), 1.0);
  let d = projectionBackward(g, vec3f(0.1, 0.2, 3.0), activateScale(vec3f(0.1)), R, cam, &grad);
  let s = scaleRotationGrad(vec3f(1.0), vec4f(1.0), R, grad);
  let v = d + s.log_scale + s.rotation.xyz + shPositionGrad(0u, 3, d, cam.campos, c.rgb);
  let e = f32(restExponent(1.0)) + sigmoid(logit(0.5)) + ndcMeanGrad(vec2f(1.0), cam).x;
  atomicAddF(&out[0], v.x + v.y + v.z + e + f32(packHalf(vec2f(1.0))) + f32(isInf(e)));
}`);
{
  const c = await device(new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0])),
    r = await device(new Uint32Array(12)), o = await device(new Uint32Array(4));
  for (const packed of [0, 1])
    check(`common files compile, packed ${packed}`,
      await run('t/common', [{ buffer: c }, { buffer: r }, { buffer: o }], 1, [0, 0, 0, 0, 0, 0, 0, packed]), 'ok');
}
for (const name of [...sources.keys()].filter(f => /^(?!common|t\/)/.test(f) && /@compute/.test(sources.get(f)!))) {
  const t = parse(name.replace('.wgsl', ''), sources);
  assemble(t, t.slots.map((_, i) => i), []);
}
check('no other complaints from WebGPU', gpu.messages.slice(known), []);
console.log(`gpu layer: ${failures ? 'FAIL' : 'ok'}, ${checks} checks`);
process.exit(failures ? 1 : 0);
