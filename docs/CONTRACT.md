# instantgs-vk: rules for module authors

Goal: InstantGS (https://github.com/jonggul2/InstantGS, checked out at /home/user/ref/InstantGS) as one self-contained
Vulkan 1.3 binary. The reference defines WHAT is computed: port formulas, constants, thresholds, epsilons and ordering
exactly. HOW is free: CUDA machinery (launch graphs, occupancy routes, tile splitting, fp8/int8 packed storage, kernel
prewarming, lookback reuse) is not ported unless it changes results.

* C++20, namespace igs, 2-space indent, lines <= 120, comments only for non-obvious facts. No new dependencies.
* Shaders: `shaders/<module>/<name>.comp`, `#version 460`, include "common/base.glsl" (read it) and
  "common/scene.glsl". No descriptors: one push constant = address of the parameter block. Struct layouts are scalar.
  Put shared helpers in `shaders/<module>/*.glsl` (not compiled on their own).
* Never assume a subgroup size or full subgroups (NVIDIA 32, AMD 32/64, Intel 8-32, llvmpipe 8). Do not use int64,
  float16 arithmetic or subgroup ops without a reason; required features are those checked in src/core/vk.cpp.
  Limits to respect: 32 KB shared memory, 1024 invocations per workgroup, 65535 workgroups per dimension (use 2D
  dispatches or larger local sizes for millions of elements).
* Dispatches need explicit `cmd.barrier()` between dependent ones. Avoid spinning (no forward-progress guarantee): use
  reduce-then-scan, not lookback.
* Buffers may be destroyed freely (deferred). Allocation inside recording is allowed but slow.
* Persistent state is mutated only when `gate.overflow == 0` (types.h).
* The GPU here is llvmpipe (4 CPU cores shared by several people): keep tests small and build in your own directory:
  `cmake -B build-<you> -G Ninja -DINSTANTGS_TESTS=ON && ninja -C build-<you> -j2 test_<yours>`.
  Run tests with INSTANTGS_VALIDATION=1 at least once.
* Only edit files you own. If a shared header must change, make the smallest compatible change and say so in your report.
* Do not commit; the integrator does.
