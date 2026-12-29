# instantgs-vk: rules for modules

Goal: InstantGS (https://github.com/jonggul2/InstantGS) as one self-contained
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
* Keep tests small enough for llvmpipe and run them with INSTANTGS_VALIDATION=1.
* Never pass a null address that a shader may read, even in a branch that is not taken.
* The same holds for indices: `cond ? a : v[i - 1]` may load `v[~0u]` when cond is uniform (this lost the device on AMD).
* Use `packHalf`, not `packHalf2x16`, where a bias matters: AMD truncates.
* Shaders named `*_subgroup` need `Context::subgroup_clusters` and always have a portable twin.
* Shared memory limits how many workgroups run at once; keep it small in shaders with many barriers.
