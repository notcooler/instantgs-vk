// Shows a colour buffer of the rasterizer (two words per pixel, halves r g b 0) on a canvas.
import type { Gpu } from './gpu.ts';

const SHADER = `
@group(0) @binding(0) var<storage, read> color: array<vec2u>;
@group(0) @binding(1) var<uniform> size: vec2u;
@vertex fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
@fragment fn pixel(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let q = min(vec2u(at.xy), size - 1u);
  let c = color[q.y * size.x + q.x];
  return vec4f(clamp(vec3f(unpack2x16float(c.x), unpack2x16float(c.y).x), vec3f(0.0), vec3f(1.0)), 1.0);
}`;

export class Presenter {
  #gpu: Gpu;
  #canvas: OffscreenCanvas;
  #context: GPUCanvasContext;
  #pipeline: GPURenderPipeline;
  #size: GPUBuffer;

  constructor(gpu: Gpu, canvas: OffscreenCanvas) {
    this.#gpu = gpu;
    this.#canvas = canvas;
    this.#context = canvas.getContext('webgpu') as GPUCanvasContext;
    const format = navigator.gpu.getPreferredCanvasFormat(), { device } = gpu;
    this.#context.configure({ device, format, alphaMode: 'opaque' });
    const module = device.createShaderModule({ code: SHADER });
    this.#pipeline = device.createRenderPipeline({ layout: 'auto', vertex: { module },
      fragment: { module, targets: [{ format }] } });
    this.#size = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  present(color: number, width: number, height: number) {
    const { device } = this.#gpu;
    if (this.#canvas.width !== width || this.#canvas.height !== height) {
      this.#canvas.width = width;
      this.#canvas.height = height;
    }
    device.queue.writeBuffer(this.#size, 0, new Uint32Array([width, height, 0, 0]));
    const group = device.createBindGroup({ layout: this.#pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.#gpu.buffer(color), size: width * height * 8 } },
      { binding: 1, resource: { buffer: this.#size } }] });
    const encoder = device.createCommandEncoder(), pass = encoder.beginRenderPass({ colorAttachments: [{
      view: this.#context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(this.#pipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }
}
