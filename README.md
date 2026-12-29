# instantgs-vk

[InstantGS](https://github.com/jonggul2/InstantGS) ("Redesigning 3D Gaussian Splatting for Subsecond Training",
Kim and Won, 2026) recreated as **one self-contained Vulkan binary**: training, rendering, evaluation and the
interactive viewer, with no CUDA, PyTorch or Python. It runs on any Vulkan 1.3 driver. Shaders, fonts and GLFW are
inside the executable; the only things it needs at run time are libc and a Vulkan driver.

## Build

### Linux

Requires CMake 3.21, a C++20 compiler and `glslc`; the viewer also needs the X11 development headers.

```bash
sudo apt install cmake ninja-build g++ glslc libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libxext-dev
```

```bash
cmake -B build -G Ninja && ninja -C build instantgs
```

The result is `build/instantgs`.

### Windows

Install [CMake](https://cmake.org/download/), Visual Studio 2022 with "Desktop development with C++", and the
[Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows), then open a new terminal in this folder:

```bat
cmake -B build
```

```bat
cmake --build build --config Release --parallel
```

The result is `build\Release\instantgs.exe`, one file that needs only a GPU driver with Vulkan 1.3. MinGW-w64 (POSIX
threads) works too, with `-G Ninja`. LPIPS weights are looked up beside the executable and in
`%USERPROFILE%\.cache\instantgs`.

### Options

`-DINSTANTGS_VIEWER=OFF` builds it without the viewer and X11;
`-DINSTANTGS_TESTS=ON` adds the `test_*` programs.

## Use

The options, defaults and output folders are those of the original scripts.

| Original | Here |
|---|---|
| `python train.py ...` | `instantgs train ...` |
| `python render.py ...` | `instantgs render ...` |
| `python full_eval.py ...` | `instantgs eval ...` (plus `--scenes NAME...`) |
| `instantgs-viewer ...` | `instantgs view ...` |

```bash
instantgs train -s data/tandt/truck -m output/truck --eval --compact_box_mult 0.7 --lambda_dssim 1
```

```bash
instantgs render -m output/truck
```

```bash
instantgs view -m output/truck
```

LPIPS needs the VGG16 weights, which are not bundled. Convert them once; without them LPIPS is skipped.

```bash
wget https://download.pytorch.org/models/vgg16-397923af.pth https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth
```

```bash
mkdir -p ~/.cache/instantgs && instantgs lpips --vgg vgg16-397923af.pth --lin vgg.pth -o ~/.cache/instantgs/lpips_vgg.igs
```

Environment: `INSTANTGS_DEVICE=<index>` (see `instantgs devices`), `INSTANTGS_PROFILE=1` prints GPU time per stage,
`INSTANTGS_VALIDATION=1` enables the validation layer, `INSTANTGS_LPIPS=<file>` names the weights.

## What is the same and what is not

The algorithm is ported formula by formula: schedule, camera sampling, tile binning, blending and its gradients, loss,
sparse Adam with shared appearance moments, EMA tail, frequency statistics, probes, structure and long-axis
densification, optimizer pruning, and the metrics. PLY files, `config.json`, `cameras.json` and `results.json` are
compatible in both directions.

The CUDA execution machinery is replaced:

* The training state is packed per Gaussian: `--precision packed` (default) stores SH values as int8 and Adam state in
  16 to 32 bits per element, about 210 bytes per Gaussian; `--precision full` uses float32, about 580. The original's
  packing shares exponents among 32 Gaussians, which needs a fixed subgroup size; this one stores first moments
  relative to the root of the second moment, which bounds them (`shaders/common/packed.glsl`).
* Kernels become compute shaders that get their buffers by device address. Launch graphs, tile splitting, cost-ordered
  tiles and backward buckets are not ported.
* Splats are sorted by depth, then their tile pairs stably by tile; the resulting order is the original one.
* When a step needs more tile pairs than allocated, a GPU latch stops all later updates and training replays from
  that step.

## Test on your GPU

One command checks that the GPU computes correct results and measures training speed. It needs no data:

```bash
instantgs bench
```

It compares renders with a CPU renderer, trains a small scene, then trains a built-in 980x546 scene in both
precisions: a warm-up run that compiles the shaders, three timed runs and one profiled run. To measure a real scene:

```bash
instantgs bench -s data/tandt/truck --compact_box_mult 0.7 --lambda_dssim 1
```

Results also go to `bench_report.json`, which is updated after every run and names the GPU, driver and scene folder
but no user or full path. `--check_only` stops after the checks; `instantgs bench --help` lists the rest.

## Results

Tanks&Temples at full size with the default preset, scored on the held-out views:

| | PSNR | SSIM | LPIPS | Gaussians |
|---|---|---|---|---|
| truck | 25.39 | 0.889 | 0.141 | 0.94M |
| train | 21.80 | 0.825 | 0.207 | 0.69M |
| **Average, this port** | **23.59** | **0.857** | **0.174** | **0.81M** |
| Average, original (its README) | 23.58 | 0.857 | 0.172 | 0.8M |

These runs used llvmpipe, Mesa's CPU implementation of Vulkan, on 4 cores, where training took about 30 minutes per
scene. **Speed on a real GPU has not been measured**, so the original's subsecond training time is not claimed here.
The other 11 benchmark scenes have not been run, and the quality preset only on truck at 1/8 size. Peak device memory was 4.7 GB.

## Tests

```bash
cmake -B build -G Ninja -DINSTANTGS_TESTS=ON && ninja -C build && ctest --test-dir build --output-on-failure
```

Each GPU module is checked against an independent CPU implementation or finite differences.
`tests/data_vs_reference.py` compares loading, schedule and PLY code with a checkout of the original.

## License

Apache-2.0, as the original. Third-party code in `third_party/` keeps its own licenses.
