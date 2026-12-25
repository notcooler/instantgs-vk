// Generic GPU building blocks. Every call starts and ends with a barrier, so calls can be chained and mixed with
// other dispatches freely. Scratch grows on demand and is owned by the Primitives object (one per module is fine).
#pragma once
#include "core/vk.h"

namespace igs {

// Number of items: known on the CPU (addr == 0, exactly `max`), or a uint at device address `addr` that is clamped to
// `max` on the GPU.
struct Count {
  uint32_t max = 0;
  Addr addr = 0;
};

class Primitives {
public:
  explicit Primitives(Context& ctx) : ctx(ctx) {}

  // out[i] = sum of in[0..i) for uints; in == out is allowed. total (optional): address of a uint receiving the sum
  // (written even when the count is 0).
  void scan(Cmd& cmd, Addr in, Addr out, Count n, Addr total = 0);

  // out[] = ascending indices i with flags[i] != 0 (uint per item; inverted: == 0); out_count (uint) = how many.
  // out needs room for every selected index. flags are not modified. out_count must not alias n.addr.
  void compact(Cmd& cmd, Addr flags, Addr out, Count n, Addr out_count, bool inverted = false);

  // Stable ascending LSD radix sort on key bits [begin_bit, end_bit). Keys are key_words (1 or 2) uints, low word
  // first. vals (one uint per item) is optional. The alt buffers are the same size as the originals.
  // Returns true if the result is in the alt buffers, false if in the originals; both are overwritten.
  bool sort(Cmd& cmd, Addr keys, Addr keys_alt, Addr vals, Addr vals_alt, Count n, uint32_t begin_bit, uint32_t end_bit,
            uint32_t key_words = 1);

  // Writes VkDispatchIndirectCommand {ceil(min(count, n.max) / items_per_group), 1, 1} at args. groups must stay
  // below 65536.
  void indirectArgs(Cmd& cmd, Count n, uint32_t items_per_group, Addr args);

private:
  Context& ctx;
  Buffer sums, args, hist, flag_index;
  void ensure(Buffer& b, VkDeviceSize bytes);
  void scanImpl(Cmd& cmd, Addr in, Addr out, Count n, Addr total, uint32_t pred);
  void argsImpl(Cmd& cmd, Count n, uint32_t div, uint32_t mul, Addr dst);
  template <class P> void perItems(Cmd& cmd, const char* shader, const P& p, Count n, uint32_t per_group, int slot);
};

}  // namespace igs
