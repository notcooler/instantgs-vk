#include <algorithm>
#include <cstdio>
#include <random>
#include "core/primitives.h"
using namespace igs;
int fails = 0;
void check(bool ok, const char* what, uint32_t n, int mode) {
  if (!ok) { ++fails; printf("FAIL %s n=%u gpu_count=%d\n", what, n, mode); }
}
int main() {
  Context c;
  Primitives prim(c);
  std::mt19937 rng(1);
  for (uint32_t n : {0u, 1u, 255u, 1024u, 1025u, 4097u, 100003u, 1100000u})
    for (int mode = 0; mode < 2; ++mode) {
      const uint32_t cap = mode ? n + 5000 : n;
      std::vector<uint32_t> a(cap), flags(cap);
      for (auto& x : a) x = rng() % 7;
      for (auto& x : flags) x = rng() % 3 ? 0 : rng();
      Buffer A = c.bufferFrom(a), O = c.buffer(cap * 4), F = c.bufferFrom(flags), T = c.buffer(16);
      Buffer N = c.bufferFrom(std::vector<uint32_t>{n});
      const Count count{cap, mode ? N.addr : 0};
      c.run([&](Cmd& m) { prim.scan(m, A, O, count, T); });
      auto o = c.read<uint32_t>(O, n);
      uint32_t sum = 0;
      bool ok = true;
      for (uint32_t i = 0; i < n; ++i) { ok &= o[i] == sum; sum += a[i]; }
      check(ok, "scan", n, mode);
      check(c.read<uint32_t>(T, 1)[0] == sum, "scan total", n, mode);
      for (bool inv : {false, true}) {
        c.run([&](Cmd& m) { prim.compact(m, F, O, count, T, inv); });
        std::vector<uint32_t> want;
        for (uint32_t i = 0; i < n; ++i) if ((flags[i] != 0) != inv) want.push_back(i);
        const uint32_t got = c.read<uint32_t>(T, 1)[0];
        check(got == want.size() && c.read<uint32_t>(O, got) == want, "compact", n, mode);
      }
      for (uint32_t words : {1u, 2u}) {
        for (auto [b, e] : {std::pair{0u, 32u * words}, {3u, 20u}, {words == 2 ? 27u : 5u, words == 2 ? 45u : 6u}}) {
          std::vector<uint32_t> keys(cap * words), ids(cap);
          for (auto& x : keys) x = rng() & (rng() % 2 ? ~0u : 0xffff00ffu);
          for (uint32_t i = 0; i < cap; ++i) ids[i] = i;
          Buffer K = c.bufferFrom(keys), K2 = c.buffer(cap * 4 * words), V = c.bufferFrom(ids), V2 = c.buffer(cap * 4);
          bool alt = false;
          c.run([&](Cmd& m) { alt = prim.sort(m, K, K2, V, V2, count, b, e, words); });
          auto k = c.read<uint32_t>(alt ? K2 : K, n * words), v = c.read<uint32_t>(alt ? V2 : V, n);
          auto field = [&](const std::vector<uint32_t>& q, uint32_t i) {
            const uint64_t x = words == 2 ? uint64_t(q[2 * i + 1]) << 32 | q[2 * i] : q[i];
            return (x >> b) & (e - b == 64 ? ~0ull : (1ull << (e - b)) - 1);
          };
          std::vector<uint32_t> want(ids.begin(), ids.begin() + n);
          std::stable_sort(want.begin(), want.end(), [&](auto x, auto y) { return field(keys, x) < field(keys, y); });
          bool good = v == want;
          for (uint32_t i = 0; good && i < n * words; ++i) good = k[i] == keys[want[i / words] * words + i % words];
          check(good, words == 2 ? "sort64" : "sort32", n, mode);
        }
      }
    }
  printf("primitives: %s\n", fails ? "FAIL" : "ok");
  return fails != 0;
}
