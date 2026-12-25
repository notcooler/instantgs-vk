// Frequency statistics and probe records, upstream training/densification/statistics_kernels.h. Include after
// base.glsl. Allocation: freq = 12 bytes per Gaussian; probe_count = 27 * 4 bytes and probe_lossgrad = 27 * 4 bytes
// per probe slot. All start as zeros; split_k is a running maximum.
struct FreqStats {              // 12 bytes
  uint16_t accum_view_count, eta_high_count, eta_low_count, split_k[3];
};
struct ProbeCount { uint16_t seen, high; };  // 4 bytes
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer FreqStatsRef { FreqStats v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer ProbeCountRef { ProbeCount v[]; };

const int SPLIT_K_MAX = 0xffff;
const int PROBE_AXIS_CELLS = 3;
const int PROBE_CELLS = 27;     // probe_count[slot * PROBE_CELLS + cell], probe_lossgrad likewise (float)
int probeCellX(int i) { return i / 9; }
int probeCellY(int i) { return (i / 3) % 3; }
int probeCellZ(int i) { return i % 3; }
