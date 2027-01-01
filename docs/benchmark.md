# Benchmarks

Training times, quality and memory of this port. To measure your own GPU, see
[Test on your GPU](../README.md#test-on-your-gpu).

## Native, AMD Radeon RX 6600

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

## Browser, AMD Radeon RX 6600

Measured on the same RX 6600 with Chrome 159 and a still live view, against the native program with the same options
(`--compact_box_mult 0.7 --lambda_dssim 1`, full size, so Deep Blending differs from the tables above):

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

## Browser, Apple M1

The M1 cannot be compared with the RX 6600 here: the scenes, photo sizes and machines all differ.

Measured on 2027-01-01 on an Apple M1 (8 GB, macOS 15.6.1) with headless Chrome 159 and the web build of
[pull request 2](https://github.com/rivula/instantgs-vk/pull/2) (commit `a8df0e4`). Training on Macs needs that change:
Chrome allows 10 storage buffers per shader there, and versions up to 0.2.1 need more. Settings of the page: Standard,
1,000 steps, `--compact_box_mult 0.7 --lambda_dssim 1`, every 8th photo held back for the scores.

| | Photo size | Training | PSNR | SSIM | Gaussians | Peak GPU memory |
|---|---|---|---|---|---|---|
| 50 drone photos | 1024x768 (quarter) | 42.9 s | 33.79 | 0.953 | 0.30M | 1.9 GB |
| 214 indoor photos | 720x960 (half) | 23.9 s | 23.21 | 0.893 | 0.11M | 2.2 GB |

This is one run per scene, on a machine that was swapping, so the times may be slower than usual. Both scenes are
private. Full-size photos, the High preset and other Macs have not been measured.
