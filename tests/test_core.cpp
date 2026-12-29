#include <cstdio>
#include "core/gpu.h"
using namespace igs;
int main() {
  Context c;
  struct P { Addr out; uint32_t n; float k; };
  Buffer b = c.buffer(400);
  c.run([&](Cmd& m) { m.fill(b, 0); m.barrier(); m.dispatch("core/selftest", P{b, 100, 2.5f}, 2); });
  auto v = c.read<float>(b, 100);
  bool ok = true;
  for (int i = 0; i < 100; ++i) ok &= v[i] == 2.5f * i;
  printf("core: %s (%s)\n", ok ? "ok" : "FAIL", c.device_name.c_str());
  return !ok;
}
