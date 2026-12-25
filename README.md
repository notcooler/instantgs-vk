# instantgs-vk

[InstantGS](https://github.com/jonggul2/InstantGS) ("Redesigning 3D Gaussian Splatting for Subsecond Training",
Kim and Won, 2026) recreated as **one self-contained Vulkan binary**: training, rendering, evaluation and the
interactive viewer, with no CUDA, PyTorch or Python. It runs on any Vulkan 1.3 driver. Shaders, fonts and GLFW are
inside the executable; the only things it needs at run time are libc and a Vulkan driver.

## Build

Requires CMake 3.20, a C++20 compiler and `glslc`; the viewer also needs the X11 development headers.

```bash
sudo apt install cmake ninja-build g++ glslc libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libxext-dev
```

```bash
cmake -B build -G Ninja && ninja -C build instantgs
```

The result is `build/instantgs`. `-DINSTANTGS_VIEWER=OFF` builds it without the viewer and X11;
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

* Gaussians and Adam state are float32. The original packs them into int8 and fp8 with stochastic rounding, so this
  port uses more memory per Gaussian (about 580 bytes with state).
* Kernels become compute shaders that get their buffers by device address. Launch graphs, tile splitting, cost-ordered
  tiles and backward buckets are not ported.
* Splats are sorted by depth, then their tile pairs stably by tile; the resulting order is the original one.
* When a step needs more tile pairs than allocated, a GPU latch stops all later updates and training replays from
  that step.

## License

Apache-2.0, as the original. Third-party code in `third_party/` keeps its own licenses.
