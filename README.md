# instantgs-vk

**A Vulkan port of [InstantGS](https://github.com/jonggul2/InstantGS), written by Claude (Anthropic's AI) and supervised
by [notcooler](https://github.com/notcooler).**

> **The original work is InstantGS** by Kim and Won: "Redesigning 3D Gaussian Splatting for Subsecond Training" (2026),
> <https://github.com/jonggul2/InstantGS>. The method, its algorithms and its default settings are theirs. If you use
> this in research, cite their paper. This is an independent port, not an official release.

The original runs on CUDA. This port is **one self-contained Vulkan binary**: training, rendering, evaluation and the
interactive viewer, with no CUDA, PyTorch or Python. It runs on any Vulkan 1.3 driver. Shaders, fonts and GLFW are inside
the executable; the only things it needs at run time are libc and a Vulkan driver.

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

Scenes are COLMAP folders (`images/`, `sparse/0/*.bin`). Beyond the original, image names may contain folders, and
`SIMPLE_RADIAL`, `RADIAL` and `OPENCV` cameras are undistorted while loading; fisheye images must be undistorted first.
Large sets need `-r 4` or so to fit in GPU memory, and more `--iterations` than the default, which suits a few hundred
images.

To use a model in SuperSplat, PlayCanvas, Spark or other 3DGS tools, export it. The saved `point_cloud.ply` has 8-bit SH
coefficients in InstantGS's own layout, which other tools misread, some without an error.

```bash
instantgs export -m output/truck -o truck.ply
```

InstantGS trains with a screen-space filter and opacity compensation, so turn antialiasing on in the other renderer (in
PlayCanvas `app.scene.gsplat.antiAlias = true`). Checked with the PlayCanvas engine 2.25.0 on eight held-out truck views:
25.4 dB PSNR with it, 24.2 dB without, 25.9 dB in this renderer.

LPIPS needs the VGG16 weights, which are not bundled. Convert them once; without them LPIPS is skipped.

```bash
wget https://download.pytorch.org/models/vgg16-397923af.pth https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth
```

```bash
mkdir -p ~/.cache/instantgs && instantgs lpips --vgg vgg16-397923af.pth --lin vgg.pth -o ~/.cache/instantgs/lpips_vgg.igs
```

Environment: `INSTANTGS_DEVICE=<index>` (see `instantgs devices`), `INSTANTGS_PROFILE=1` prints GPU time per stage,
`INSTANTGS_VALIDATION=1` enables the validation layer, `INSTANTGS_LPIPS=<file>` names the weights,
`INSTANTGS_NO_SUBGROUPS=1` and `INSTANTGS_NO_FLOAT_ATOMICS=1` force the portable shaders.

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

Measured on an AMD Radeon RX 6600 (8 GB, Windows 11, driver 26.12.1) with the packed state, full-size images, scored on
the held-out views with `instantgs eval`:

| Default preset | Training | PSNR | SSIM | LPIPS | Gaussians |
|---|---|---|---|---|---|
| truck | 12.6 s | 25.42 | 0.889 | 0.141 | 0.94M |
| train | 12.5 s | 21.78 | 0.825 | 0.207 | 0.68M |
| **Tanks&Temples average, this port** | **12.5 s** | **23.60** | **0.857** | **0.174** | **0.81M** |
| Tanks&Temples average, original (its README) | | 23.58 | 0.857 | 0.172 | 0.8M |
| drjohnson | 7.4 s | 29.56 | 0.906 | 0.258 | 0.93M |
| playroom | 5.6 s | 30.82 | 0.913 | 0.252 | 0.59M |

| Quality preset | Training | PSNR | SSIM | LPIPS | Gaussians |
|---|---|---|---|---|---|
| truck | 49.7 s | 26.21 | 0.900 | 0.117 | 1.99M |
| train | 43.2 s | 22.90 | 0.848 | 0.177 | 1.39M |
| drjohnson | 28.3 s | 29.95 | 0.913 | 0.234 | 1.85M |
| playroom | 21.6 s | 30.93 | 0.916 | 0.234 | 1.28M |

`instantgs bench` on the same card, median of three runs:

| | packed | full |
|---|---|---|
| truck, training | 12.69 s | 15.68 s |
| truck, peak memory | 2.4 GiB | 3.8 GiB |
| built-in scene, training | 3.53 s | 3.92 s |

On truck the backward pass takes 42% of the GPU time, the tile sort 14%, blending 13% and Adam 12%. This card has no
atomic float addition in buffers, so it runs the compare-and-swap shaders. The original's subsecond training time was
measured on other hardware and is not claimed here. The nine Mip-NeRF 360 scenes have not been run.

## In the browser

`web/` holds a version for Chrome and Edge: open a COLMAP folder, watch it train on your own GPU, download the PLY. The
photos stay on the computer. It is the same C++ as WebAssembly with the shaders rewritten for WebGPU. How to build and
host it: [web/README.md](web/README.md). To use it in a page of your own there is an npm package,
[instantgs-web](web/package/README.md); it is not on the npm registry yet, but `npm run build:package` makes it.

Measured on the same RX 6600 with Chrome 159 and a still live view, against this program with the same options
(`--compact_box_mult 0.7 --lambda_dssim 1`, full size, so Deep Blending differs from the table above):

| | Browser | Native | PSNR, browser / native |
|---|---|---|---|
| truck | 15.1 s | 12.5 s | 25.42 / 25.42 |
| train | 14.5 s | 12.4 s | 21.83 / 21.79 |
| drjohnson | 16.2 s | 13.0 s | 29.52 / 29.50 |
| playroom | 12.6 s | 10.0 s | 30.87 / 30.86 |
| 1,534 drone photos with lens distortion, 960x540 | 21.9 s | 17.5 s | 19.89 / 19.86 |

These are training times. The first training after opening the page takes about 3 s longer, because it compiles the
shaders (included in the last row), and reading the photos comes on top: 2 to 5 s for the first four, 89 s for the 1,534
photos in 4K. Moving the camera all the time while training costs about 5%.

LPIPS, `--precision full` and fisheye cameras are not available there. Firefox, Safari and other GPUs have not been tried.

## Releases

`instantgs --version` prints the version, which each build takes from the git tag. To publish one, tag a commit of main;
CI builds and tests it, then creates the GitHub release with the Linux and Windows binaries and the web version.
Ordinary pushes do not run CI; start it by hand with `gh workflow run build`:

```bash
git tag v0.1.0 && git push origin v0.1.0
```

A tag such as `v0.2.0-rc1` becomes a pre-release.

## Tests

```bash
cmake -B build -G Ninja -DINSTANTGS_TESTS=ON && ninja -C build && ctest --test-dir build --output-on-failure
```

Each GPU module is checked against an independent CPU implementation or finite differences.
`tests/data_vs_reference.py` compares loading, schedule and PLY code with a checkout of the original.

## License

Apache-2.0, as [the original InstantGS](https://github.com/jonggul2/InstantGS), from which this is derived.
Third-party code in `third_party/` keeps its own licenses.
