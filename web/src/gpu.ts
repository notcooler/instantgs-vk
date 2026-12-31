// The WebGPU side of web/src/context.cpp. Runs in browsers and, for tests, in Node. C++ calls the methods with plain
// numbers; an address is buffer number * 2^32 + byte offset. Methods that can fail return -1 and leave the reason in
// `error`. Commands are recorded between begin() and submit(); wait() returns when a submission has finished and the
// data it copied to host buffers has arrived there.
import { assemble, bindingsOf, groupSlots, parse, unit } from './shader.ts';
import type { Template } from './shader.ts';

const HIGH = 2 ** 32, ARENA_BYTES = 1 << 20, UNIFORM_ALIGN = 256, MAX_PASSES = 512;
const DEVICE = 0, UPLOAD = 1, READBACK = 2;

interface Entry { kind: number; size: number; gpu?: GPUBuffer; at: number /* in the C++ heap, for host buffers */ }
interface Program { pipeline: GPUComputePipeline; layout: GPUBindGroupLayout; id: number }
interface Read { staging: GPUBuffer; bytes: number; to: number; offset: number }

export class Gpu {
  error = '';
  messages: string[] = [];           // everything WebGPU complained about
  zones = new Map<string, number>(); // milliseconds, if profiling
  profile = false;
  maxStorageBuffers = Infinity;      // per shader; for tests, to behave like a GPU that allows fewer
  description = '';

  #sources: Map<string, string>;
  #heap: () => Uint8Array;
  #device!: GPUDevice;
  #limit = 0;
  #profiling = false;
  #entries = new Map<number, Entry>();
  #next = 1;
  #templates = new Map<string, Template>();
  #programs = new Map<string, Program>();
  #groups = new Map<string, GPUBindGroup>();
  #uniformLayouts = new Map<number, GPUBindGroupLayout>();
  #nulls: GPUBuffer[] = [];
  #checks: Promise<void>[] = [];     // shader compilation reports not looked at yet
  #lost = '';
  #seen = 0;                         // messages that wait() has already returned

  #encoder?: GPUCommandEncoder;
  #pass?: GPUComputePassEncoder;
  #arenas: { id: number; data: Uint8Array; used: number }[] = [];
  #uploads: { staging: GPUBuffer; from: number; offset: number; bytes: number }[] = [];
  #reads: Read[] = [];
  #pool: GPUBuffer[] = [];
  #completed = 0;
  #running = new Map<number, Promise<void>>();
  #indirect?: GPUBuffer;
  #indirectUsed = 0;
  #queries?: GPUQuerySet;
  #zone = '';
  #timed: string[] = [];

  constructor(sources: Map<string, string>, heap: () => Uint8Array) {
    this.#sources = sources;
    this.#heap = heap;
  }

  #try<T>(work: () => T): T | -1 {
    try { return work(); } catch (e) { this.error = (e as Error).message; return -1; }
  }

  async open(profile: boolean): Promise<number> {
    try {
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) throw new Error('this browser offers no WebGPU device');
      for (const feature of ['uniform_buffer_standard_layout', 'unrestricted_pointer_parameters'])
        if (!navigator.gpu.wgslLanguageFeatures.has(feature)) throw new Error(`this browser is too old: no ${feature}`);
      const l = adapter.limits, wanted: GPUFeatureName[] = ['timestamp-query'];
      const features = wanted.filter(f => adapter.features.has(f));
      this.#limit = Math.min(l.maxStorageBuffersPerShaderStage, this.maxStorageBuffers);
      this.#device = await adapter.requestDevice({ requiredFeatures: features, requiredLimits: {
        maxBufferSize: l.maxBufferSize, maxStorageBufferBindingSize: l.maxStorageBufferBindingSize,
        maxStorageBuffersPerShaderStage: this.#limit,
        maxComputeWorkgroupStorageSize: l.maxComputeWorkgroupStorageSize,
        maxComputeInvocationsPerWorkgroup: l.maxComputeInvocationsPerWorkgroup,
        maxComputeWorkgroupSizeX: l.maxComputeWorkgroupSizeX, maxComputeWorkgroupSizeY: l.maxComputeWorkgroupSizeY,
      } });
      this.#profiling = features.length > 0;
      this.profile = profile;
      const i = adapter.info;
      this.description = i.device || [i.vendor, i.architecture].filter(Boolean).join(' ') || 'unknown GPU';
      this.#device.lost.then(info => {
        if (info.reason === 'destroyed') return;
        this.#lost = info.message || 'unknown reason';
        this.#report(`the GPU was lost: ${this.#lost}`);
      });
      this.#device.addEventListener('uncapturederror', e => {
        e.preventDefault();  // printed by #report
        const { message } = (e as GPUUncapturedErrorEvent).error;
        // A broken shader is reported by #build, and makes everything that uses it invalid as well.
        if (!/^Error while parsing WGSL|is invalid due to a previous error/.test(message)) this.#report(message);
      });
      return 0;
    } catch (e) {
      this.error = (e as Error).message;
      return -1;
    }
  }

  #report(message: string) {
    this.messages.push(message);
    console.error(`[webgpu] ${message}`);
  }

  /** Leaves nothing that belongs to the device, so that open() can start again. */
  close() {
    this.#device?.destroy();
    this.#pass = this.#encoder = this.#indirect = this.#queries = undefined;
    for (const cache of [this.#entries, this.#programs, this.#groups, this.#uniformLayouts, this.#running]) cache.clear();
    for (const list of [this.#nulls, this.#checks, this.#arenas, this.#uploads, this.#reads, this.#pool]) list.length = 0;
    this.#lost = '';
    this.#completed = 0;
  }

  /** For drawing results on a canvas, see present.ts. */
  get device() { return this.#device; }
  /** Why the device is gone, or ''. close() and open() start again; everything on the GPU is lost. */
  get lost() { return this.#lost; }
  buffer(id: number) { return this.#gpuBuffer(id); }

  // ---- buffers ----

  #usage() {
    const u = GPUBufferUsage;
    return u.STORAGE | u.COPY_SRC | u.COPY_DST | u.INDIRECT;
  }

  /** Returns the buffer's number. `at` is the C++ memory of a host buffer. */
  async create(size: number, kind: number, at: number): Promise<number> {
    try {
      const entry: Entry = { kind, size, at: at >>> 0 };
      if (kind === DEVICE) {
        if (this.#lost) throw new Error(`the GPU was lost: ${this.#lost}`);
        const { maxBufferSize, maxStorageBufferBindingSize } = this.#device.limits;
        if (size > Math.min(maxBufferSize, maxStorageBufferBindingSize))
          throw new Error(`a ${size >> 20} MiB buffer is larger than this GPU allows`);
        const large = size >= 16 << 20;  // only these are worth waiting for the answer
        if (large) this.#device.pushErrorScope('out-of-memory');
        entry.gpu = this.#device.createBuffer({ size, usage: this.#usage() });
        const failure = large && await this.#device.popErrorScope();
        if (failure) throw new Error(`cannot allocate ${Math.round(size / 2 ** 20)} MiB of GPU memory`);
      }
      this.#entries.set(this.#next, entry);
      return this.#next++;
    } catch (e) {
      this.error = (e as Error).message;
      return -1;
    }
  }

  /** C++ calls this only when no command being recorded uses the buffer. Submitted work still finishes. */
  destroy(id: number) {
    const entry = this.#entries.get(id);
    this.#entries.delete(id);
    if (!entry?.gpu) return;
    entry.gpu.destroy();
    this.#groups.clear();
  }

  #gpuBuffer(id: number): GPUBuffer {
    const entry = this.#entries.get(id);
    if (!entry?.gpu) throw new Error(entry ? 'a host buffer cannot be used on the GPU' : `buffer ${id} does not exist`);
    return entry.gpu;
  }

  // ---- recording ----

  begin() {
    this.#encoder = this.#device.createCommandEncoder();
    for (const a of this.#arenas) a.used = 0;
    this.#indirectUsed = 0;
    this.#timed = [];
    this.#zone = '';
  }

  #endPass() {
    this.#pass?.end();
    this.#pass = undefined;
  }

  #computePass(): GPUComputePassEncoder {
    if (this.#pass) return this.#pass;
    let timestampWrites: GPUComputePassTimestampWrites | undefined;
    if (this.#profiling && this.profile && this.#zone && this.#timed.length < MAX_PASSES) {
      this.#queries ??= this.#device.createQuerySet({ type: 'timestamp', count: 2 * MAX_PASSES });
      const at = 2 * this.#timed.length;
      this.#timed.push(this.#zone);
      timestampWrites = { querySet: this.#queries, beginningOfPassWriteIndex: at, endOfPassWriteIndex: at + 1 };
    }
    return this.#pass = this.#encoder!.beginComputePass({ timestampWrites });
  }

  zone(name: string) {
    if (!this.profile) return;
    this.#endPass();
    this.#zone = name;
  }

  /** Room for `bytes` in this submission's arena, which is uploaded by submit(). */
  #reserve(bytes: number, align: number) {
    for (const a of this.#arenas) {
      const at = Math.ceil(a.used / align) * align;
      if (at + bytes > a.data.length) continue;
      a.used = at + bytes;
      return { id: a.id, at, data: a.data };
    }
    const size = Math.max(ARENA_BYTES, Math.ceil(bytes / 256) * 256), usage = this.#usage() | GPUBufferUsage.UNIFORM;
    const id = this.#next++;
    this.#entries.set(id, { kind: DEVICE, size, at: 0, gpu: this.#device.createBuffer({ size, usage }) });
    this.#arenas.push({ id, data: new Uint8Array(size), used: bytes });
    return { id, at: 0, data: this.#arenas.at(-1)!.data };
  }

  push(from: number, bytes: number): number {
    const r = this.#reserve(bytes, 16);
    r.data.set(this.#heap().subarray(from >>> 0, (from >>> 0) + bytes), r.at);
    return r.id * HIGH + r.at;
  }

  dispatch(name: string, params: number, bytes: number, x: number, y: number, z: number, spec: number, specs: number) {
    return this.#try(() => {
      this.#prepare(name, params, bytes, spec, specs).dispatchWorkgroups(x, y, z);
      return 0;
    });
  }

  dispatchIndirect(name: string, params: number, bytes: number, args: number, offset: number, spec: number,
                   specs: number) {
    return this.#try(() => {
      const source = this.#gpuBuffer(args), written: number[] = [];
      const pass = this.#prepare(name, params, bytes, spec, specs, written, () => {
        // A dispatch may not write the buffer that holds its own arguments: read them from a copy.
        if (!written.includes(args)) return;
        this.#indirect ??= this.#device.createBuffer({ size: 65536,
          usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
        if (this.#indirectUsed + 16 > this.#indirect.size)
          throw new Error('too many indirect dispatches in one submission');
        this.#endPass();
        this.#encoder!.copyBufferToBuffer(source, offset, this.#indirect, this.#indirectUsed, 12);
      });
      if (written.includes(args)) {
        pass.dispatchWorkgroupsIndirect(this.#indirect!, this.#indirectUsed);
        this.#indirectUsed += 16;
      } else pass.dispatchWorkgroupsIndirect(source, offset);
      return 0;
    });
  }

  /** Binds everything. `before` runs once the written buffers are known and before the pass is needed. */
  #prepare(name: string, params: number, bytes: number, spec: number, specs: number, written: number[] = [],
           before = () => {}): GPUComputePassEncoder {
    const heap = this.#heap(), memory = new DataView(heap.buffer, heap.byteOffset);
    const constants = Array.from({ length: specs }, (_, i) => memory.getUint32((spec >>> 0) + 4 * i, true));
    const source = `${name}|${constants}`;
    let t = this.#templates.get(source);
    if (!t) this.#templates.set(source, t = parse(name, this.#sources, constants));
    if (t.bytes !== bytes)
      throw new Error(`shader ${name}: its params block has ${t.bytes} bytes, the C++ struct ${bytes}`);
    const view = new DataView(heap.buffer, heap.byteOffset + (params >>> 0), bytes);

    const size = Math.max(16, Math.ceil(t.words / 4) * 16), block = this.#reserve(size, UNIFORM_ALIGN);
    const words = new Uint32Array(block.data.buffer, block.at, size / 4), buffers: number[] = [];
    words.fill(0);
    for (const m of t.moves) words[m.to] = view.getUint32(m.from, true);
    for (const s of t.slots) {
      const offset = view.getUint32(s.from, true), id = view.getUint32(s.from + 4, true);
      if (offset % unit(s.type)) throw new Error(`shader ${name}: the offset of ${s.name} is not a whole element`);
      words[s.to] = offset / unit(s.type);
      buffers.push(id);
    }
    const groups = groupSlots(t, buffers, this.#limit);
    const key = `${source}|${groups}`;
    let program = this.#programs.get(key);
    if (!program) this.#programs.set(key, program = this.#build(t, groups, constants, size));

    const bound: number[] = [];
    t.slots.forEach((s, i) => {
      bound[groups[i]] = buffers[i];
      if (t.written.has(s.name)) written.push(buffers[i]);
    });
    const groupKey = `${program.id}:${bound}`;
    let group = this.#groups.get(groupKey);
    if (!group) {
      group = this.#device.createBindGroup({ layout: program.layout, entries: bound.map((id, binding) =>
        ({ binding, resource: { buffer: id ? this.#gpuBuffer(id) : this.#null(binding) } })) });
      this.#groups.set(groupKey, group);
    }
    const uniformKey = `uniform ${block.id} ${size}`;
    let uniform = this.#groups.get(uniformKey);
    if (!uniform) {
      uniform = this.#device.createBindGroup({ layout: this.#uniformLayout(size),
        entries: [{ binding: 0, resource: { buffer: this.#gpuBuffer(block.id), size } }] });
      this.#groups.set(uniformKey, uniform);
    }
    before();
    const pass = this.#computePass();
    pass.setPipeline(program.pipeline);
    pass.setBindGroup(0, uniform, [block.at]);
    pass.setBindGroup(1, group);
    return pass;
  }

  /** What a null address is bound to; one per binding, since two writable bindings may not overlap. */
  #null(binding: number) {
    return this.#nulls[binding] ??= this.#device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE });
  }

  #uniformLayout(size: number) {
    let layout = this.#uniformLayouts.get(size);
    if (!layout) {
      layout = this.#device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: size } }] });
      this.#uniformLayouts.set(size, layout);
    }
    return layout;
  }

  #build(t: Template, groups: number[], spec: number[], size: number): Program {
    const code = assemble(t, groups, spec), device = this.#device;
    const module = device.createShaderModule({ label: t.name, code });
    this.#checks.push(module.getCompilationInfo().then(info => {
      const lines = code.split('\n');
      for (const m of info.messages) if (m.type === 'error')
        this.#report(`shader ${t.name}: ${m.message.split('\n')[0]}\n    ${lines[m.lineNum - 1]?.trim() ?? ''}`);
    }));
    const layout = device.createBindGroupLayout({ entries: bindingsOf(t, groups).map((b, binding) => ({ binding,
      visibility: GPUShaderStage.COMPUTE, buffer: { type: b.write ? 'storage' : 'read-only-storage' } })) });
    const pipeline = device.createComputePipeline({ label: t.name, compute: { module },
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.#uniformLayout(size), layout] }) });
    return { pipeline, layout, id: this.#programs.size };
  }

  fill(id: number, value: number, offset: number, bytes: number) {
    return this.#try(() => {
      const buffer = this.#gpuBuffer(id);
      const length = Math.min(bytes, buffer.size - offset);
      if (length <= 0) return 0;
      if (value === 0) {
        this.#endPass();
        this.#encoder!.clearBuffer(buffer, offset, length);
        return 0;
      }
      if (length > ARENA_BYTES) throw new Error('large fills are only implemented for zero');
      const r = this.#reserve(length, 16);
      new Uint32Array(r.data.buffer, r.at, length / 4).fill(value);
      this.#endPass();
      this.#encoder!.copyBufferToBuffer(this.#gpuBuffer(r.id), r.at, buffer, offset, length);
      return 0;
    });
  }

  copy(source: number, target: number, bytes: number, from: number, to: number) {
    return this.#try(() => {
      const a = this.#entries.get(source), b = this.#entries.get(target), length = Math.ceil(bytes / 4) * 4;
      if (!a || !b) throw new Error('copy: a buffer does not exist');
      if (from + bytes > a.size || to + bytes > b.size) throw new Error('copy: out of range');
      this.#endPass();
      if (a.kind === UPLOAD && b.gpu) {  // read when submitted, as host memory would be
        const staging = this.#device.createBuffer({ size: length,
          usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        this.#uploads.push({ staging, from: source, offset: from, bytes: length });
        this.#encoder!.copyBufferToBuffer(staging, 0, b.gpu, to, length);
      } else if (a.gpu && b.kind === READBACK) {
        const staging = this.#staging(length);
        this.#reads.push({ staging, bytes, to: target, offset: to });
        this.#encoder!.copyBufferToBuffer(a.gpu, from, staging, 0, length);
      } else if (a.gpu && b.gpu) {
        this.#encoder!.copyBufferToBuffer(a.gpu, from, b.gpu, to, length);
      } else throw new Error('copy between host buffers');
      return 0;
    });
  }

  #staging(bytes: number): GPUBuffer {
    const i = this.#pool.findIndex(b => b.size >= bytes && b.size <= Math.max(256, 2 * bytes));
    if (i >= 0) return this.#pool.splice(i, 1)[0];
    return this.#device.createBuffer({ size: Math.max(256, bytes),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  /** Straight from C++ memory into a device buffer, before anything submitted later. */
  write(id: number, from: number, bytes: number, offset: number) {
    return this.#try(() => {
      const heap = this.#heap(), start = from >>> 0, whole = bytes - bytes % 4;
      const queue = this.#device.queue, b = this.#gpuBuffer(id);
      if (whole) queue.writeBuffer(b, offset, heap.buffer as ArrayBuffer, heap.byteOffset + start, whole);
      if (bytes > whole) {
        const last = new Uint8Array(4);
        last.set(heap.subarray(start + whole, start + bytes));
        queue.writeBuffer(b, offset + whole, last);
      }
      return 0;
    });
  }

  submit(value: number) {
    return this.#try(() => {
      const device = this.#device, encoder = this.#encoder!, heap = this.#heap();
      const reads = this.#reads, timed = this.#timed;
      this.#endPass();
      let times: GPUBuffer | undefined;
      if (timed.length) {
        const bytes = timed.length * 16, resolved = device.createBuffer({ size: bytes,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        times = this.#staging(bytes);
        encoder.resolveQuerySet(this.#queries!, 0, timed.length * 2, resolved, 0);
        encoder.copyBufferToBuffer(resolved, 0, times, 0, bytes);
      }
      const commands = encoder.finish();
      for (const a of this.#arenas)
        if (a.used) device.queue.writeBuffer(this.#gpuBuffer(a.id), 0, a.data.buffer as ArrayBuffer, 0,
          Math.ceil(a.used / 4) * 4);
      for (const u of this.#uploads) {
        const at = this.#entries.get(u.from)!.at + u.offset;
        device.queue.writeBuffer(u.staging, 0, heap.buffer as ArrayBuffer, heap.byteOffset + at, u.bytes);
      }
      device.queue.submit([commands]);
      for (const u of this.#uploads) u.staging.destroy();  // takes effect once the GPU is done
      this.#uploads = [];
      this.#reads = [];
      this.#timed = [];
      this.#encoder = undefined;
      const arrivals = reads.map(async r => {
        const mapped = Math.ceil(r.bytes / 4) * 4;
        await r.staging.mapAsync(GPUMapMode.READ, 0, mapped);
        const target = this.#entries.get(r.to);  // gone if C++ has dropped it
        const data = new Uint8Array(r.staging.getMappedRange(0, mapped), 0, r.bytes);
        if (target) this.#heap().set(data, target.at + r.offset);
        r.staging.unmap();
        this.#pool.push(r.staging);
      });
      if (times) arrivals.push(times.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigUint64Array(times.getMappedRange(0, timed.length * 16));
        timed.forEach((zone, i) =>
          this.zones.set(zone, (this.zones.get(zone) ?? 0) + Number(t[2 * i + 1] - t[2 * i]) * 1e-6));
        times.unmap();
        this.#pool.push(times);
      }));
      const finished = Promise.all([device.queue.onSubmittedWorkDone(), ...arrivals]).then(() => {}, e => {
        this.#report(`waiting for the GPU failed: ${(e as Error).message}`);
      }).then(() => {
        this.#completed = Math.max(this.#completed, value);
        this.#running.delete(value);
      });
      this.#running.set(value, finished);
      return 0;
    });
  }

  done(value: number): number { return this.#completed >= value ? 1 : 0; }

  /** Fails if WebGPU has complained since the last call: its errors arrive late, never from the call that caused them. */
  async wait(value: number): Promise<number> {
    if (this.#checks.length) await Promise.all(this.#checks.splice(0));
    await Promise.all([...this.#running].filter(([v]) => v <= value).map(([, finished]) => finished));
    if (this.messages.length === this.#seen && !this.#lost) return 0;
    // A lost GPU first shows as some other error, so give the real reason a moment to arrive.
    if (!this.#lost) await Promise.race([this.#device.lost, new Promise(r => setTimeout(r, 300))]);
    this.error = this.#lost ? `the GPU was lost: ${this.#lost}` : this.messages.at(-1)!;
    this.#seen = this.messages.length;
    return -1;
  }
}
