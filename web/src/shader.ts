// Turns a file of web/shaders into WGSL. The files are WGSL with five additions (see web/shaders/README.md):
//   params { src: [u32]  n: u32  w: f32 x 16 }   the C++ parameter struct, field by field
//   src[i]                                       element i of a buffer of that block, offset included
//   @id(0) override MODE: u32 = 0u;              specialization constant 0, replaced by a const
//   #if MODE / #if !MODE / #else / #endif        keeps lines by the value of such a constant, params included
//   #include "common/base.wgsl"                  once per shader
// Bindings are generated: only buffers that the shader mentions, writable only if it writes them, atomic only if it
// takes their address. Names that C++ points at the same GPU buffer share one binding where WebGPU demands it.

export interface Field {
  name: string;
  type: string;           // of the scalar, the buffer element or the nested struct
  count: number;          // array length, 0: not an array
  pointer: boolean;
  fields?: Field[];       // nested struct
}
interface Slot {          // one buffer address in the C++ struct
  name: string;           // as used in the shader; tables have several slots of one name
  type: string;
  from: number;           // byte offset of the address in the C++ struct
  at: string;             // expression of the element offset in the uniform block
  to: number;             // word of that offset
}
interface Move { from: number; to: number }  // 32-bit scalar: byte offset in C++, word in the uniform block

export interface Template {
  name: string;
  body: string;           // includes resolved, comments and params block removed
  fields: Field[];
  bytes: number;          // size of the C++ struct
  words: number;          // size of the uniform block
  slots: Slot[];          // of the buffers in use
  moves: Move[];
  written: Set<string>;
  atomic: Set<string>;
}

const UNIT: Record<string, number> = {
  f32: 4, u32: 4, i32: 4, vec2f: 8, vec2u: 8, vec2i: 8, vec3f: 4, vec4f: 16, vec4u: 16, vec4i: 16,
};
const elementType = (type: string) => type.split('/')[0];
/** Bytes per unit of an element offset: the element, but a float for vec3f. "Name/16" gives the stride of a struct. */
export function unit(type: string): number {
  const bytes = UNIT[type] ?? Number(type.split('/')[1]);
  if (!bytes) throw new Error(`element type ${type} needs a stride, as in [${type}/16]`);
  return bytes;
}

function include(name: string, sources: Map<string, string>, seen: Set<string>): string {
  if (seen.has(name)) return '';
  seen.add(name);
  const text = sources.get(name);
  if (text === undefined) throw new Error(`no shader file ${name}`);
  return text.replace(/\r/g, '').replace(/\/\/.*$/gm, '')
    .replace(/^[ \t]*#include "([^"]+)"[ \t]*$/gm, (_, file) => include(file, sources, seen));
}

const CONSTANT = /@id\((\d+)\)\s*override\s+(\w+)\s*:\s*(\w+)\s*=\s*([^;]+);/g;

/** Drops the lines that #if excludes. */
function select(text: string, spec: number[]): string {
  const values = new Map<string, number>(), open: { keep: boolean; outer: boolean }[] = [];
  for (const [, id, name, , value] of text.matchAll(CONSTANT)) values.set(name, spec[Number(id)] ?? parseFloat(value));
  let keep = true;
  const lines = text.split('\n').map(line => {
    const m = /^\s*#(if|else|endif)\b\s*(!?)\s*(\w*)/.exec(line);
    if (!m) return keep ? line : '';
    if (m[1] === 'if') {
      if (!values.has(m[3])) throw new Error(`#if needs a specialization constant, not ${m[3]}`);
      open.push({ keep: (values.get(m[3]) !== 0) !== (m[2] === '!'), outer: keep });
      keep &&= open.at(-1)!.keep;
      return '';
    }
    const top = open.at(-1);
    if (!top) throw new Error(`#${m[1]} without #if`);
    if (m[1] === 'else') keep = top.outer && !top.keep;
    else { keep = top.outer; open.pop(); }
    return '';
  });
  if (open.length) throw new Error('#if without #endif');
  return lines.join('\n');
}

/** Index of the bracket that closes the one at `open`. */
function closing(text: string, open: number): number {
  let depth = 0;
  for (let i = open; i < text.length; ++i) {
    if ('([{'.includes(text[i])) ++depth;
    else if (')]}'.includes(text[i]) && --depth === 0) return i;
  }
  throw new Error(`unbalanced ${text[open]} near "${text.slice(open, open + 40)}"`);
}

function parseFields(text: string): Field[] {
  const fields: Field[] = [];
  const field = /\s*([A-Za-z_]\w*)\s*:\s*(\[\s*[\w/]+\s*\]|\w+)(?:\s+x\s+(\d+))?\s*/y;
  while (text.slice(field.lastIndex).trim()) {
    const start = field.lastIndex, m = field.exec(text);
    if (!m) throw new Error(`bad params near "${text.slice(start, start + 40).trim()}"`);
    const pointer = m[2][0] === '[';
    const f: Field = { name: m[1], type: pointer ? m[2].slice(1, -1).trim() : m[2], count: Number(m[3] ?? 0), pointer };
    if (text[field.lastIndex] === '{') {
      const end = closing(text, field.lastIndex);
      f.fields = parseFields(text.slice(field.lastIndex + 1, end));
      field.lastIndex = end + 1;
    } else if (!pointer && !['f32', 'u32', 'i32'].includes(f.type)) {
      throw new Error(`parameter ${f.name}: use f32, u32, i32 or arrays of them, not ${f.type}`);
    }
    fields.push(f);
  }
  return fields;
}

const alignOf = (f: Field): number => f.pointer ? 8 : f.fields ? Math.max(...f.fields.map(alignOf)) : 4;

/** Follows the C++ struct layout and packs the uniform block without gaps. */
function layOut(fields: Field[], from: number, to: number, path: string, slots: Slot[], moves: Move[]) {
  const start = from;
  for (const f of fields) {
    const align = alignOf(f);
    from = Math.ceil(from / align) * align;
    for (let k = 0; k < Math.max(1, f.count); ++k) {
      const index = f.count ? `[${k}]` : '';
      if (f.fields) {
        const inner = layOut(f.fields, from, to, `${path}${f.name}${index}.`, slots, moves);
        from = inner.from; to = inner.to;
      } else if (f.pointer) {
        slots.push({ name: f.name, type: f.type, from, at: `${path}${f.name}_at${index}`, to });
        from += 8; ++to;
      } else {
        moves.push({ from, to });
        from += 4; ++to;
      }
    }
  }
  const align = Math.max(4, ...fields.map(alignOf));
  return { from: start + Math.ceil((from - start) / align) * align, to };
}

interface Access { indices: string[]; address: boolean; store?: { op: string; value: string } }

/** Calls `replace` for every use of a buffer, innermost first, and returns the changed text. */
function rewrite(text: string, depths: Map<string, number>, replace: (name: string, a: Access) => string): string {
  const word = /[A-Za-z_]\w*/g;
  let out = '', done = 0;
  for (let m; (m = word.exec(text));) {
    const depth = depths.get(m[0]);
    if (depth === undefined || /[.\w]/.test(text[m.index - 1] ?? '')) continue;
    const indices: string[] = [];
    let end = word.lastIndex;
    while (indices.length < depth && text[end] === '[') {
      const close = closing(text, end);
      indices.push(rewrite(text.slice(end + 1, close), depths, replace));
      end = close + 1;
    }
    if (!indices.length) continue;  // a parameter or variable that happens to have this name
    if (indices.length < depth) throw new Error(`${m[0]} needs ${depth} indices`);
    const access: Access = { indices, address: /(^|[^&])&\s*$/.test(text.slice(Math.max(0, m.index - 8), m.index)) };
    const store = /^((?:\.\w+|\[[^\]]*\])*)\s*(=(?!=)|\+\+|--|(?:[-+*/%|&^]|<<|>>)=)\s*/.exec(text.slice(end));
    if (store) {
      let stop = end + store[0].length, level = 0;
      for (; stop < text.length; ++stop) {
        if (text[stop] === ';' && level === 0) break;
        if ('([{'.includes(text[stop])) ++level;
        if (')]}'.includes(text[stop]) && --level < 0) break;
      }
      access.store = { op: store[1] + store[2], value: rewrite(text.slice(end + store[0].length, stop), depths, replace) };
      end = stop;
    }
    out += text.slice(done, m.index) + replace(m[0], access);
    done = word.lastIndex = end;
  }
  return out + text.slice(done);
}

export function parse(name: string, sources: Map<string, string>, spec: number[] = []): Template {
  try {
    let body = select(include(`${name}.wgsl`, sources, new Set()), spec);
    const at = /^\s*params\s*\{/m.exec(body);
    if (!at) throw new Error('no params block');
    const open = at.index + at[0].length - 1, end = closing(body, open);
    const fields = parseFields(body.slice(open + 1, end));
    body = body.slice(0, at.index) + body.slice(end + 1);

    const slots: Slot[] = [], moves: Move[] = [];
    const size = layOut(fields, 0, 0, 'p.', slots, moves);
    const written = new Set<string>(), atomic = new Set<string>(), used = new Set<string>();
    rewrite(body, tableDepths(slots), (buffer, a) => {
      used.add(buffer);
      if (a.address) atomic.add(buffer);
      if (a.address || a.store) written.add(buffer);
      return '';
    });
    return { name, body, fields, bytes: size.from, words: size.to, slots: slots.filter(s => used.has(s.name)), moves,
      written, atomic };
  } catch (e) {
    throw new Error(`shader ${name}: ${(e as Error).message}`);
  }
}

function tableDepths(slots: Slot[]): Map<string, number> {
  const depths = new Map<string, number>();
  for (const s of slots) depths.set(s.name, depths.has(s.name) ? 2 : 1);
  return depths;
}

/**
 * Which slots share a binding: groups[i] is the binding of slot i. A buffer bound twice must be one binding if either
 * use writes it. Null addresses that are only read share one; more are merged only if there are too many bindings.
 */
export function groupSlots(t: Template, buffers: number[], limit: number): number[] {
  const attempt = (all: boolean) => {
    const groups: number[] = [], first = new Map<string, number>();
    let next = 0;
    t.slots.forEach((s, i) => {
      const id = buffers[i], writes = t.written.has(s.name);
      const shared = id ? all || t.slots.some((o, k) => buffers[k] === id && t.written.has(o.name)) : !writes;
      const key = shared ? (id ? `${id}` : `null ${s.type}`) : `slot ${i}`;
      if (!first.has(key)) first.set(key, next++);
      groups.push(first.get(key)!);
    });
    return { groups, count: next };
  };
  const separate = attempt(false);
  const result = separate.count > limit ? attempt(true) : separate;
  if (result.count > limit) throw new Error(`shader ${t.name}: needs ${result.count} buffers, the GPU allows ${limit}`);
  return result.groups;
}

export interface Binding { type: string; write: boolean }
export function bindingsOf(t: Template, groups: number[]): Binding[] {
  const bindings: Binding[] = [];
  t.slots.forEach((s, i) => {
    const type = t.atomic.has(s.name) ? 'atomic<u32>' : s.type === 'vec3f' ? 'f32' : elementType(s.type);
    const b = (bindings[groups[i]] ??= { type, write: false });
    b.write ||= t.written.has(s.name);
    if (b.type === type) return;
    if (b.type === 'atomic<u32>' && type === 'u32') return;  // read through atomicLoad
    if (type === 'atomic<u32>' && b.type === 'u32') { b.type = type; return; }
    throw new Error(`shader ${t.name}: ${s.name} shares its GPU buffer with a parameter of another type (${b.type}, ${type})`);
  });
  return bindings;
}

const uniformFields = (fields: Field[], structs: string[]): string => fields.map(f => {
  if (f.fields) structs.push(`struct ${f.type} {\n${uniformFields(f.fields, structs)}\n}`);
  const type = f.pointer ? 'u32' : f.type;
  return `  ${f.name}${f.pointer ? '_at' : ''}: ${f.count ? `array<${type}, ${f.count}>` : type},`;
}).join('\n');

/** The final WGSL. Group 0 holds the uniform block, group 1 the buffers. */
export function assemble(t: Template, groups: number[], spec: number[]): string {
  const bindings = bindingsOf(t, groups), structs: string[] = [], helpers = new Map<string, string>();
  const element = (slot: number, index: string) => {
    const s = t.slots[slot], b = `buffer${groups[slot]}`;
    if (s.type === 'vec3f') return `vec3f(${[0, 1, 2].map(k => `${b}[${s.at} + u32(${index}) * 3u + ${k}u]`).join(', ')})`;
    const cell = `${b}[${s.at} + u32(${index})]`;
    return bindings[groups[slot]].type === 'atomic<u32>' && !t.atomic.has(s.name) ? `atomicLoad(&${cell})` : cell;
  };
  const slotsOf = (name: string) => t.slots.flatMap((s, i) => s.name === name ? [i] : []);

  const body = rewrite(t.body, tableDepths(t.slots), (name, a) => {
    const slots = slotsOf(name), s = t.slots[slots[0]], type = elementType(s.type);
    if (slots.length > 1) {
      if (a.store || a.address) throw new Error(`shader ${t.name}: ${name} is a table of buffers and can only be read`);
      helpers.set(name, `fn ${name}_get(k: u32, i: u32) -> ${type} {\n  switch k {\n` + slots.map((slot, k) =>
        `    ${k === slots.length - 1 ? 'default' : `case ${k}u`} { return ${element(slot, 'i')}; }\n`).join('') + '  }\n}');
      return `${name}_get(u32(${a.indices[0]}), u32(${a.indices[1]}))`;
    }
    const index = a.indices[0];
    if (s.type === 'vec3f') {
      if (a.address) throw new Error(`shader ${t.name}: cannot take the address of vec3f buffer ${name}`);
      helpers.set(name, `fn ${name}_load(i: u32) -> vec3f { return ${element(slots[0], 'i')}; }`);
      if (!a.store) return `${name}_load(u32(${index}))`;
      const b = `buffer${groups[slots[0]]}`;
      helpers.set(`${name} store`, `fn ${name}_store(i: u32, v: vec3f) {\n` + ['x', 'y', 'z'].map((c, k) =>
        `  ${b}[${s.at} + i * 3u + ${k}u] = v.${c};\n`).join('') + '}');
      const op = /^([-+*/]?)=$/.exec(a.store.op);
      if (!op) throw new Error(`shader ${t.name}: vec3f buffer ${name} can only be written whole`);
      const value = op[1] ? `${name}_load(u32(${index})) ${op[1]} (${a.store.value})` : a.store.value;
      return `${name}_store(u32(${index}), ${value})`;
    }
    return element(slots[0], index) + (a.store ? `${a.store.op} ${a.store.value}` : '');
  }).replace(CONSTANT, (_, id, constant, type, value) =>
    `const ${constant}: ${type} = ${id < spec.length ? `${type}(${spec[id]}u)` : value};`);

  const block = uniformFields(t.fields, structs);
  return ['requires uniform_buffer_standard_layout, unrestricted_pointer_parameters;', ...structs,
    `struct Params {\n${block}\n}`, '@group(0) @binding(0) var<uniform> p: Params;',
    ...bindings.map((b, k) =>
      `@group(1) @binding(${k}) var<storage, ${b.write ? 'read_write' : 'read'}> buffer${k}: array<${b.type}>;`),
    ...helpers.values(), body.trim(), ''].join('\n');
}
