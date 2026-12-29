// Frequency statistics and probe records, as packed words (shaders/stats/freq_types.glsl has the 16-bit fields).
// freq_stats, 3 words per Gaussian: accum_view_count | eta_high_count << 16, eta_low_count | split_k[0] << 16,
// split_k[1] | split_k[2] << 16. probe_count, 1 word per cell: seen | high << 16. All start as zeros.
const FREQ_WORDS = 3u;
const SPLIT_K_MAX = 0xffff;
const PROBE_CELLS = 27u;  // probe_count[slot * PROBE_CELLS + cell], probe_lossgrad likewise (float)
fn pack16(low: u32, high: u32) -> u32 { return (low & 0xffffu) | (high << 16u); }
fn unpack16(word: u32) -> vec2u { return vec2u(word & 0xffffu, word >> 16u); }
fn probeCellX(i: i32) -> i32 { return i / 9; }
fn probeCellY(i: i32) -> i32 { return (i / 3) % 3; }
fn probeCellZ(i: i32) -> i32 { return i % 3; }
