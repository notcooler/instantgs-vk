#include "core/primitives.h"
#include <algorithm>

namespace igs {

namespace {
constexpr uint32_t kScanBlock = 1024, kRadixBlock = 4096;
constexpr VkDeviceSize kSlotBytes = 16;
enum Slot { kScan0, kScan1, kItems, kRadix, kSlots };
struct ScanParams {
  Addr src, dst, prefix, total, count;
  uint32_t max_count, level, pred, has_prefix, has_total;
};
struct ArgsParams { Addr count, dst; uint32_t max_count, div, mul; };
struct CompactParams { Addr flags, index, dst, count; uint32_t max_count, pred; };
struct RadixParams {
  Addr keys, vals, keys_out, vals_out, hist, count;
  uint32_t max_count, shift, mask, words, has_vals;
};
Addr countAddr(Cmd& cmd, Count n) { return n.addr ? n.addr : cmd.push(n.max); }
}

void Primitives::ensure(Buffer& b, VkDeviceSize bytes) {
  if (b.size < bytes) b = ctx.buffer(std::max(bytes, b.size + b.size / 2));
}

void Primitives::argsImpl(Cmd& cmd, Count n, uint32_t div, uint32_t mul, Addr dst) {
  cmd.dispatch("core/args", ArgsParams{countAddr(cmd, n), dst, n.max, div, mul}, 1);
}

void Primitives::indirectArgs(Cmd& cmd, Count n, uint32_t items_per_group, Addr dst) {
  cmd.barrier();
  argsImpl(cmd, n, items_per_group, 0, dst);
  cmd.barrier();
}

// One workgroup per per_group items: directly for CPU counts, through args slot `slot` (already written) otherwise.
template <class P>
void Primitives::perItems(Cmd& cmd, const char* shader, const P& p, Count n, uint32_t per_group, int slot) {
  if (n.addr) cmd.dispatchIndirect(shader, p, args, slot * kSlotBytes);
  else cmd.dispatch(shader, p, groups(n.max, per_group));
}

void Primitives::scanImpl(Cmd& cmd, Addr in, Addr out, Count n, Addr total, uint32_t pred) {
  const uint32_t n1 = groups(n.max, kScanBlock), n2 = groups(n1, kScanBlock);
  const Addr count = countAddr(cmd, n);
  ensure(args, kSlots * kSlotBytes);
  ensure(sums, VkDeviceSize(n1 + n2 + 1) * 4);
  const Addr s1 = sums.addr, s2 = sums.addr + VkDeviceSize(n1) * 4;
  const uint32_t has_total = total != 0;
  cmd.barrier();
  if (n.addr && n1 > 1) {
    argsImpl(cmd, n, kScanBlock, 0, args.addr + kScan0 * kSlotBytes);
    if (n2 > 1) argsImpl(cmd, n, kScanBlock * kScanBlock, 0, args.addr + kScan1 * kSlotBytes);
    cmd.barrier();
  }
  if (n1 <= 1) {
    cmd.dispatch("core/scan_down", ScanParams{in, out, 0, total, count, n.max, 0, pred, 0, has_total}, 1);
  } else {
    perItems(cmd, "core/scan_reduce", ScanParams{in, s1, 0, 0, count, n.max, 0, pred, 0, 0}, n, kScanBlock, kScan0);
    cmd.barrier();
    if (n2 <= 1) {
      cmd.dispatch("core/scan_down", ScanParams{s1, s1, 0, total, count, n.max, 1, 0, 0, has_total}, 1);
    } else {
      constexpr uint32_t kBlock2 = kScanBlock * kScanBlock;
      perItems(cmd, "core/scan_reduce", ScanParams{s1, s2, 0, 0, count, n.max, 1, 0, 0, 0}, n, kBlock2, kScan1);
      cmd.barrier();
      cmd.dispatch("core/scan_down", ScanParams{s2, s2, 0, total, count, n.max, 2, 0, 0, has_total}, 1);
      cmd.barrier();
      perItems(cmd, "core/scan_down", ScanParams{s1, s1, s2, 0, count, n.max, 1, 0, 1, 0}, n, kBlock2, kScan1);
    }
    cmd.barrier();
    perItems(cmd, "core/scan_down", ScanParams{in, out, s1, 0, count, n.max, 0, pred, 1, 0}, n, kScanBlock, kScan0);
  }
  cmd.barrier();
}

void Primitives::scan(Cmd& cmd, Addr in, Addr out, Count n, Addr total) { scanImpl(cmd, in, out, n, total, 0); }

void Primitives::compact(Cmd& cmd, Addr flags, Addr out, Count n, Addr out_count, bool inverted) {
  const uint32_t pred = inverted ? 2 : 1;
  ensure(flag_index, VkDeviceSize(n.max) * 4);
  ensure(args, kSlots * kSlotBytes);
  if (n.addr) {
    cmd.barrier();
    argsImpl(cmd, n, kScanBlock, 0, args.addr + kItems * kSlotBytes);
  }
  scanImpl(cmd, flags, flag_index, n, out_count, pred);
  perItems(cmd, "core/compact", CompactParams{flags, flag_index, out, countAddr(cmd, n), n.max, pred}, n, kScanBlock,
           kItems);
  cmd.barrier();
}

bool Primitives::sort(Cmd& cmd, Addr keys, Addr keys_alt, Addr vals, Addr vals_alt, Count n, uint32_t begin_bit,
                      uint32_t end_bit, uint32_t key_words) {
  const uint32_t blocks = groups(n.max, kRadixBlock);
  if (!blocks) return false;
  ensure(hist, VkDeviceSize(blocks) * 256 * 4);
  ensure(args, kSlots * kSlotBytes);
  const Addr count = countAddr(cmd, n);
  Count hist_count{blocks * 256};
  cmd.barrier();
  if (n.addr) {
    argsImpl(cmd, n, kRadixBlock, 256, args.addr + kRadix * kSlotBytes);
    hist_count.addr = args.addr + kRadix * kSlotBytes + 12;
    cmd.barrier();
  }
  bool alt = false;
  for (uint32_t bit = begin_bit; bit < end_bit; bit += 8, alt = !alt) {
    const uint32_t mask = (1u << std::min(8u, end_bit - bit)) - 1;
    const RadixParams p{alt ? keys_alt : keys, alt ? vals_alt : vals, alt ? keys : keys_alt, alt ? vals : vals_alt,
                        hist, count, n.max, bit, mask, key_words, vals != 0};
    perItems(cmd, "core/radix_histogram", p, n, kRadixBlock, kRadix);
    scan(cmd, hist, hist, hist_count);
    perItems(cmd, "core/radix_scatter", p, n, kRadixBlock, kRadix);
    cmd.barrier();
  }
  return alt;
}

}  // namespace igs
