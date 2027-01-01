# Web version: plan

Status: phases 0 to 4 are done; the release (phase 5) is next. Written 2026-12-29 against v0.1.1.

## Goal

Open a page, pick a COLMAP folder, watch it train on your own GPU, download the PLY. Photos never leave the computer.
Same algorithm and defaults as the native port, in this repository under `web/`.

**Done means**, on the RX 6600 in Chrome:

1. truck trains at full size with the README options (`--compact_box_mult 0.7 --lambda_dssim 1`), within 0.1 dB PSNR
   and 2% Gaussian count of the native result.
2. It takes at most twice the native time (12.7 s, so 25 s). This is a target, not a prediction.
3. The scene is visible and can be orbited while it trains.
4. The downloaded PLY renders the same in the native viewer and opens in PlayCanvas.
5. The school dataset (1,534 photos in folders, OPENCV lens) trains at `-r 8`; `-r 4` is a stretch goal.

**Not in the first version:** LPIPS, `--precision full`, Firefox and Safari, phones, fisheye cameras, running COLMAP
itself. Other browser trainers exist (Brush, Frankensplat, splat.js); what this one adds is InstantGS's short schedule.

## What was measured first

On this PC, in the desktop app's browser (Chromium 156), except the last row, which is the native binary. The limits
were confirmed in regular Chrome 159.

| Question | Result | Consequence |
|---|---|---|
| GPU memory a tab can use | 6 GiB allocated and written, where the test stopped | Truck (2.4 GiB) fits. Memory is not the obstacle |
| Largest buffer binding | 2 GiB | No buffer has to be split |
| Storage buffers per shader | 16 (the guaranteed minimum is 8) | Of all shaders only the optimizer (21) exceeds it |
| Waiting for a GPU result | 3.3 ms | Fine: training waits only at density events |
| Dependent dispatch | 1.9 µs | Hundreds per step are fine |
| Upload to the GPU | 0.7 GB/s | School at `-r 4` needs several seconds of upload |
| WebAssembly can pause for the GPU (JSPI) | yes | The C++ training loop can stay synchronous |
| Shared memory between threads | not without special server headers | Do not depend on it |
| Native truck with only WebGPU's features (no subgroups, no float atomics) | 12.8 s, 25.40 dB (one run) | The portable shaders cost almost nothing; any slowdown comes from the browser layer |

Not known yet, and the reason for the gate after phase 2: how much the browser's bounds checks, its clearing of
workgroup memory and its Direct3D 12 path slow the heavy shaders. The first sign is good: sorting 8 million pairs takes
34.2 ms in Chrome and 32.3 ms natively (phase 0).

## Design

**Reuse the C++, rewrite only the shaders and the GPU layer.** The C++ is compiled to WebAssembly.

| Part | Lines | Web version |
|---|---|---|
| Loading, schedule, camera sampling, PLY, training loop, density events, metrics | 4,400 C++ | same files, compiled to WebAssembly |
| `src/core/vk.*` | 600 C++ | second implementation on WebGPU |
| Compute shaders without the viewer and LPIPS | 2,600 GLSL | rewritten by hand in WGSL |
| Viewer window (GLFW, ImGui) | 2,550 C++ | not used; small TypeScript page |

An earlier idea was plain TypeScript. That suits a viewer, but a trainer would need a second copy of 4,400 lines of
delicate numerical code, kept in step forever. With WebAssembly the existing GPU tests also check the new shaders.

GLSL is not converted automatically: every shader uses raw GPU pointers, 12-byte vectors and barriers that WGSL
rejects.

```
web/
  PLAN.md
  src/        WebGPU Context: gpu.ts, shader.ts and a thin context.cpp
  shaders/    WGSL, same names as shaders/
  app/        TypeScript page and workers
  tests/      runs the C++ tests in Node and in Chrome
```

One worker owns the WebAssembly module and the GPU, so the page stays responsive. A pool of decode workers each holds a
small module with `src/data/image.cpp`, so photos are decoded, undistorted and resized exactly as natively.

### The WebGPU Context

`src/core/gpu.h` is the interface (`Buffer`, `Cmd`, `Context`, `Addr`) without Vulkan types; `src/core/vk.*` and
`web/src/context.*` implement it. Code in `train/`, `raster/` and `data/` does not change for this. On the web the work
is done by `gpu.ts`, which Node and browsers run as it is; `shader.ts` assembles the WGSL.

* **Pointers.** `Addr` holds a buffer number and a byte offset. Parameter structs already put all addresses first, so
  `dispatch` turns those into bindings and the rest into a uniform block.
* **Parameter block.** Each WGSL file repeats the C++ struct (format: `web/shaders/README.md`). Bindings are generated
  for the buffers that the shader mentions, and the size is checked against the C++ struct, so a mismatch is an error
  with a name instead of garbage.
* **Offsets.** WebGPU bindings start at multiples of 256 bytes, but the C++ passes addresses such as `counters + 4`.
  Whole buffers are bound, and the offset goes into the uniform block.
* **Same buffer twice.** WebGPU refuses a buffer that is bound for reading and for writing in one dispatch, even at
  different offsets (tested). The in-place scans and the counter buffers do this. The Context detects it and compiles a
  variant in which both names share one writable binding.
* **Indirect arguments.** They may not be in a buffer that the dispatch writes (tested): copy them out first.
* **Specialization constants** become constants in the generated source.
* **Barriers** between dispatches are automatic. **Fills** with values other than 0 need a small shader.
* `wait` pauses the WebAssembly through JSPI.

### Rules for WGSL shaders

* A `workgroupBarrier` may not depend on a value from a writable buffer or shared memory (compile error, tested). Use
  read-only bindings, or `workgroupUniformLoad`. Affects blend, backward, expand_large and any early exit.
* `array<vec3f>` has a stride of 16 bytes. Buffers with 12-byte vectors are `array<f32>` with load and store helpers.
* No 8-bit storage: `clamped` becomes atomic operations on words.
* Float adds use the compare-and-swap loop of `common/atomic_float.glsl`.
* `pack2x16float` may round either way: port `packHalf`.
* There is no `isinf`, and compilers may assume that infinities do not occur: test the bits.
* The optimizer needed 21 buffers. The four geometry moments now share a buffer, so do the two EMA residuals, and the
  cameras are in the parameter block, in both versions. That left 16 with statistics, entropy and EMA all on.
* **At most 10 storage buffers per shader**, which is all that Chrome allows on Macs. `Context::allocateTogether` makes
  buffers of one element type slices of one GPU buffer: positions, scales, colours and opacities (with the densifier's
  spares), `visible` and `clamped`, `tile_count` and `depth_key`. The optimizer (with entropy) and `freq_update` read a
  copy of the gate from a buffer that they bind anyway. The optimizer has no room for statistics and EMA in one step;
  no schedule needs that. `INSTANTGS_STORAGE_BUFFERS=10` makes the tests run with this limit, as CI does.
* Otherwise `docs/CONTRACT.md` applies: port formulas, constants and order exactly.

### Memory

Photos are the large part, not the Gaussians: school at `-r 4` peaked at 5.1 GiB natively. Two changes:

* The trainer takes photos one at a time through a callback instead of a finished list, so they go to the GPU and leave
  WebAssembly's 4 GB heap. This also lowers the native version's RAM use.
* Before training the page estimates the memory and proposes a smaller resolution if it does not fit. Running out of
  memory or losing the GPU must give a clear message.

## Phases

### 0. Tools and foundation: done

* Emscripten 7.0.5 and the npm development packages (`webgpu` for Node, TypeScript, Vite, `playwright-core`). Nothing is
  shipped to users from them.
* Split `vk.h`; native build and all 11 test suites still pass.
* WebAssembly build, WebGPU Context, the shader assembler, `common/` and `core/` shaders (530 lines).
* A test runner: the C++ tests as WebAssembly in Node, and the same files in Chrome.

**Result:** `test_core`, `test_primitives`, `test_packed` and `test_data` pass in Node and in Chrome 159; all test
programs already compile. `web/tests/gpu.test.ts` tests the layer itself. Pausing works through callbacks, destructors
and exceptions. The native suites and truck are unchanged.

```bash
emcmake cmake -S web -B web/build -G Ninja && ninja -C web/build
```

```bash
cd web && npm ci --ignore-scripts && npm run check && npm test && npm run test:chrome
```

### 1. Shaders (four agents in parallel): done

All 11 test programs pass in Node and Chrome.

Each owns its shader folders and nothing else. Changes to `common/` or the Context go through the lead. Read
`web/shaders/README.md` first; `web/shaders/core` shows the style. Add finished tests to `READY` in `web/tests/run.ts`.

| Agent | Folders | Size | Done when these pass |
|---|---|---|---|
| A | `raster` | 670 lines | `test_raster` |
| B | `optim`, `loss` | 380 lines | `test_optimizer` (packed cases), `test_loss` |
| C | `densify`, `init` | 550 lines | `test_densify`, `test_init` |
| D | `stats`, `eval/ssim` | 500 lines | `test_stats`, `test_metrics` without LPIPS |

Known in advance: B's `optim/step` fits only if `#if` leaves out the buffers a variant does not use. D's `freq_update` uses 11 buffers and one map per view, so it fits for up to 5 views (the default schedule draws 4).

A is the hardest and decides the speed, so it starts with forward, then backward.

### 2. Full training, then the speed gate: passed

Truck in Chrome 159 (`bench`, packed, one run): **15.4 s**, 25.40 dB, 942,486 Gaussians, 2.4 GiB. Native the same day:
12.6 s. GPU time by stage in seconds, Chrome / native: backward 7.3 / 5.1, tile sort 1.8 / 1.7, blend 1.7 / 1.5, Adam
1.3 / 1.4. Backward is the first place to look for more speed.

* `bench --check_only` and the built-in scene run in Chrome.
* Truck runs from a folder, with time per stage next to the native numbers.

**Gate.** Quality must match (goal 1). For truck time:

* up to 25 s: go on;
* 25 to 50 s: tune the slowest stages first (native: backward 42%, tile sort 14%, blend 13%, Adam 12%);
* over 50 s: stop and decide with the user whether a slower trainer or only a viewer is worth finishing.

### 3. The app (three agents in parallel): done

The lead first fixes the messages between page and worker in `web/app/protocol.ts`.

| Agent | Work | Done when |
|---|---|---|
| E, loading | Folder picker and drag and drop; COLMAP files read through a virtual file system; decode workers; photo callback; memory estimate | Decoded truck photos equal the native ones byte for byte; school at `-r 8` loads |
| F, page | Options, progress, live view with orbit controls, errors | Orbiting during training works and costs under 10% training time |
| G, output | PLY download (standard and InstantGS layout), version number, `web` build in CI, zip in releases | The PLY opens in the native viewer and PlayCanvas |

The live view uses the trainer's own rasterizer, so what is shown is exactly what is trained.

### 4. Real scenes and hardening (one agent): done

* Results are in `docs/benchmark.md`. The live view costs under 1% when still and 5% when moved all the time.
* `web/tests/failures.ts`: a crashed GPU process, a request for too much memory and a background tab are handled.
* `web/tests/soak.ts`: 38 trainings without a crash or growing memory, 12 of them with two browsers at once. One crash
  of the page ("Page crashed") was seen during development, while other work was running, and never again; the cause is
  unknown.
* Open: a card that really runs full (only a request that is too large was tried), other GPUs, and the CI job for the
  web version, which has not run yet. Start it by hand before the first release.

* All five goals checked and written into the README with real numbers, slower or not.
* truck, train, drjohnson, playroom; then school at `-r 8` and `-r 4`.
* Lost GPU, out of memory, background tab, cancel, second run without a reload.

### 5. Release

Tag `v0.2.0`. CI builds the web zip together with the binaries, only for tags as now. The page cannot be opened as a
file; it needs any static web server. **Where to host it is the user's decision** and nothing is published before that.

### Later

Firefox and Safari (they may offer fewer storage buffers and no JSPI: check first), LPIPS, `--precision full`.

## Working with parallel agents on this PC

* Every agent works in its own git worktree with its own build folder; the lead merges to main in order and runs the
  whole test set after each merge.
* There is one GPU. Correctness tests may overlap; **time measurements run alone**, started only by the lead.
* 16 GB of RAM: at most four agents, each building with `-j3`. Only one large scene is loaded at a time.
* A failing check is fixed, never loosened. A tolerance changes only with a written reason.
* A native change must keep the native tests, and truck's time and quality, as they are.

## Risks

| Risk | Seen when | Answer |
|---|---|---|
| Browser overhead makes backward or sorting much slower | Gate after phase 2 | Compare with the checks switched off by a developer flag to find the cause; smaller shared memory; subgroups |
| Slow shader compilation on the first visit | Phase 2 | Compile in parallel while photos load |
| Other GPUs expose fewer than 16 storage buffers | Seen on Macs (10) | Done down to 10, see the rules for shaders; fewer needs more merging |
| Shader drift between GLSL and WGSL | Always | Same tests for both; a CI check that every GLSL file has a WGSL twin or is on the exception list |

## Decision for the user

Hosting. Needed only in phase 5.
