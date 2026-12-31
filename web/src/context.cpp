#include "core/gpu.h"
#include <emscripten.h>
#include <algorithm>
#include <cstdlib>

EM_JS_DEPS(igs_context, "$stringToUTF8,$UTF8ToString");
// Module.gpu is the Gpu object of web/src/gpu.ts. Functions that wait suspend the whole C++ program (JSPI).
EM_ASYNC_JS(int, gpuOpen, (int profile), { return await Module.gpu.open(!!profile); });
EM_ASYNC_JS(int, gpuCreate, (double size, int kind, void* at), { return await Module.gpu.create(size, kind, at); });
EM_ASYNC_JS(int, gpuWait, (double value), { return await Module.gpu.wait(value); });
EM_JS(void, gpuClose, (), { Module.gpu.close(); });
EM_JS(void, gpuText, (int error, char* to, int size), {
  stringToUTF8(error ? Module.gpu.error : Module.gpu.description, to, size);
});
EM_JS(void, gpuDestroy, (uint32_t id), { Module.gpu.destroy(id); });
EM_JS(void, gpuBegin, (int profile), {
  Module.gpu.profile = !!profile;
  Module.gpu.begin();
});
EM_JS(int, gpuSubmit, (double value), { return Module.gpu.submit(value); });
EM_JS(int, gpuDone, (double value), { return Module.gpu.done(value); });
EM_JS(double, gpuPush, (const void* data, size_t bytes), { return Module.gpu.push(data, bytes); });
EM_JS(int, gpuDispatch, (const char* name, const void* params, size_t bytes, uint32_t x, uint32_t y, uint32_t z,
                         const uint32_t* spec, size_t specs), {
  return Module.gpu.dispatch(UTF8ToString(name), params, bytes, x >>> 0, y >>> 0, z >>> 0, spec, specs);
});
EM_JS(int, gpuDispatchIndirect, (const char* name, const void* params, size_t bytes, uint32_t args, double offset,
                                 const uint32_t* spec, size_t specs), {
  return Module.gpu.dispatchIndirect(UTF8ToString(name), params, bytes, args, offset, spec, specs);
});
EM_JS(int, gpuFill, (uint32_t id, uint32_t value, double offset, double bytes), {
  return Module.gpu.fill(id, value >>> 0, offset, bytes);
});
EM_JS(int, gpuCopy, (uint32_t from, uint32_t to, double bytes, double from_offset, double to_offset), {
  return Module.gpu.copy(from, to, bytes, from_offset, to_offset);
});
EM_JS(int, gpuWrite, (uint32_t id, const void* data, size_t bytes, double offset), {
  return Module.gpu.write(id, data, bytes >>> 0, offset);
});
EM_JS(void, gpuZone, (const char* name), { Module.gpu.zone(UTF8ToString(name)); });
EM_JS(double, gpuZoneTime, (const char* name), {
  const zones = Module.gpu.zones, key = UTF8ToString(name), ms = zones.get(key) ?? 0;
  zones.delete(key);
  return ms;
});

namespace igs {

namespace {
int check(int result) {
  if (result >= 0) return result;
  char text[2048];
  gpuText(1, text, sizeof text);
  throw std::runtime_error(std::string("WebGPU: ") + text);
}
void release(Context& ctx, const NativeContext::Dead& d) {
  gpuDestroy(d.handle);
  free(d.mapped);
  ctx.allocated -= d.size;
}
}  // namespace

Buffer::~Buffer() {
  if (!handle || whole) return;  // the last slice releases the whole
  const NativeContext::Dead d{handle, mapped, size};
  if (ctx->recording) ctx->dead.push_back(d); else release(*ctx, d);
}

Context::Context(const ContextOptions&) {
  profile = getenv("INSTANTGS_PROFILE") != nullptr;
  check(gpuOpen(profile));
  char text[256];
  gpuText(0, text, sizeof text);
  device_name = text;
}

Context::~Context() {
  ring.clear();
  for (auto& d : dead) release(*this, d);
  gpuClose();
}

void Context::collect() {
  for (auto& d : dead) release(*this, d);
  dead.clear();
}

Buffer Context::buffer(DeviceSize bytes, Mem mem) {
  Buffer b;
  b.size = std::max<DeviceSize>(16, (bytes + 15) & ~DeviceSize(15));
  void* host = nullptr;
  if (mem != Mem::Device && !(host = malloc(b.size)))
    throw std::runtime_error("cannot allocate " + std::to_string(b.size >> 20) + " MiB of memory");
  const int id = gpuCreate(double(b.size), int(mem), host);
  if (id < 0) free(host);
  b.handle = uint32_t(check(id));
  b.ctx = this;
  b.mapped = host;
  if (!host) b.addr = Addr(b.handle) << 32;
  allocated += b.size;
  peak_allocated = std::max(peak_allocated, allocated);
  return b;
}

void Context::allocateTogether(const std::vector<Part>& parts) {
  const auto rounded = [](DeviceSize bytes) { return std::max<DeviceSize>(16, (bytes + 15) & ~DeviceSize(15)); };
  DeviceSize total = 0;
  for (auto& p : parts) { *p.buffer = Buffer{}; total += rounded(p.bytes); }
  const auto whole = std::make_shared<Buffer>(buffer(total));
  DeviceSize at = 0;
  for (auto& p : parts) {
    Buffer& b = *p.buffer;
    b.handle = whole->handle;
    b.offset = at;
    b.whole = whole;
    b.ctx = this;
    b.addr = whole->addr + at;
    b.size = rounded(p.bytes);
    at += b.size;
  }
}

Cmd& Context::begin() {
  if (recording) throw std::logic_error("Context::begin: a command buffer is already being recorded");
  while (ring.size() < size_t(kFramesInFlight)) {
    ring.push_back(std::make_unique<Cmd>());
    ring.back()->ctx = this;
  }
  Cmd& c = *ring[ring_next];
  ring_next = (ring_next + 1) % ring.size();
  wait(c.value);
  readZones(c);
  c.value = submitted + 1;
  gpuBegin(profile);
  recording = true;
  return c;
}

uint64_t Context::submit(Cmd& c) {
  recording = false;
  const int result = gpuSubmit(double(c.value));
  submitted = c.value;
  collect();
  check(result);
  return c.value;
}

bool Context::done(uint64_t value) { return gpuDone(double(value)); }
void Context::wait(uint64_t value) { check(gpuWait(double(value))); }
void Context::waitIdle() { wait(submitted); }

void Context::run(const std::function<void(Cmd&)>& record) {
  Cmd& c = begin();
  try { record(c); } catch (...) { submit(c); waitIdle(); throw; }
  wait(submit(c));
}

void Context::upload(const Buffer& dst, const void* data, size_t bytes, DeviceSize off) {
  if (recording) throw std::logic_error("Context::upload while recording");
  if (bytes) check(gpuWrite(dst.handle, data, bytes, double(dst.offset + off)));
}

void Context::download(const Buffer& src, void* data, size_t bytes, DeviceSize off) {
  if (!bytes) return;
  Buffer s = buffer(bytes, Mem::Readback);
  run([&](Cmd& c) { c.copy(src, s, bytes, off, 0); });
  memcpy(data, s.mapped, bytes);
}

Addr Cmd::push(const void* data, size_t bytes) { return Addr(gpuPush(data, bytes)); }

void Cmd::dispatchRaw(const std::string& name, const void* params, size_t bytes, uint32_t x, uint32_t y, uint32_t z,
                      const std::vector<uint32_t>& spec) {
  if (x && y && z) check(gpuDispatch(name.c_str(), params, bytes, x, y, z, spec.data(), spec.size()));
}

void Cmd::dispatchIndirectRaw(const std::string& name, const void* params, size_t bytes, const Buffer& args,
                              DeviceSize offset, const std::vector<uint32_t>& spec) {
  check(gpuDispatchIndirect(name.c_str(), params, bytes, args.handle, double(args.offset + offset), spec.data(),
                            spec.size()));
}

void Cmd::barrier() {}  // WebGPU orders dependent work itself

void Cmd::fill(const Buffer& b, uint32_t v, DeviceSize off, DeviceSize bytes) {
  check(gpuFill(b.handle, v, double(b.offset + off), double(std::min(bytes, b.size - std::min(off, b.size)))));
}

void Cmd::copy(const Buffer& s, const Buffer& d, DeviceSize bytes, DeviceSize so, DeviceSize to) {
  if (bytes) check(gpuCopy(s.handle, d.handle, double(bytes), double(s.offset + so), double(d.offset + to)));
}

void Cmd::zone(const char* name) {
  if (!ctx->profile) return;
  gpuZone(name);
  zones.push_back(name);
}

void Context::readZones(Cmd& c) {
  for (const char* z : c.zones) zone_ms[z] += gpuZoneTime(z);
  c.zones.clear();
}

}  // namespace igs
