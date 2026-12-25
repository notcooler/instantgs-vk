#pragma once
#include <chrono>
#include <cstdio>
#include <string>
namespace igs {
// tqdm-like line on stderr, as upstream utils/general_utils.py.
class ProgressBar {
public:
  ProgressBar(int total, std::string desc, bool quiet) : total(total), desc(std::move(desc)), quiet(quiet) { write(""); }
  void set(int value) { n = value; write(""); }
  void close() { n = total; write("\n"); }
private:
  void write(const char* end) const {
    if (quiet) return;
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double rate = t > 0 ? n / t : 0, left = rate > 0 ? (total - n) / rate : 0;
    const int filled = total ? 40 * n / total : 40;
    std::string bar;
    for (int i = 0; i < 40; ++i) bar += i < filled ? "\u2588" : " ";
    fprintf(stderr, "\r%s: %3d%%|%s| %d/%d [%02d:%02d<%02d:%02d, %.2fit/s]%s", desc.c_str(), total ? 100 * n / total : 100,
            bar.c_str(), n, total, int(t) / 60, int(t) % 60, int(left) / 60, int(left) % 60, rate, end);
    fflush(stderr);
  }
  int total, n = 0;
  std::string desc;
  bool quiet;
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};
}
