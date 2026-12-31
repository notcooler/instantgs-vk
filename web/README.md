# InstantGS in the browser

Choose a COLMAP folder, watch it train on your own GPU, save the result as a PLY file. Photos and models never leave
your computer: the page loads its own files and nothing else.

It is the C++ of this repository compiled to WebAssembly, with its shaders rewritten for WebGPU.
[PLAN.md](https://github.com/rivula/instantgs-vk/blob/main/web/PLAN.md) explains the design.

## Requirements

* A current desktop version of Chrome or Edge. The page needs WebGPU and WebAssembly that can wait for the GPU (JSPI).
  Tested in Chrome 159 on Windows. Firefox, Safari and phones have not been tested.
* A graphics card with enough memory. The truck scene (251 photos, about 940,000 Gaussians) takes 2.4 GB.
* The page must come from a web server, over `https://` or from `localhost`. Opening `index.html` as a file does not
  work.

## Limits

* No LPIPS scores and no `--precision full`.
* The same input as the native version: a folder with `sparse/0` and the photos. COLMAP itself does not run here.
* WebAssembly can use at most 4 GB of ordinary memory.

## Saving

| Layout | Bytes per Gaussian | For |
|---|---|---|
| Standard | 248 | SuperSplat, PlayCanvas and most other tools |
| InstantGS | 102 | the native `instantgs` viewer, `render` and `export` |

Chrome and Edge ask where to save and write straight to that file. Elsewhere the model becomes a normal download. Either
way it is made in pieces, so large models need little extra memory.

With "Hold back every 8th photo for scoring" the page shows PSNR and SSIM on those photos after training, as
`instantgs train --eval --metrics_only --skip_lpips` does.

## Host it

Put the files of `instantgs-<version>-web.zip` (or `dist/`) on any static web server, in any folder. No special headers
are needed. To try it on your own computer, run this in that folder and open http://localhost:8000:

```bash
python -m http.server 8000 --bind 127.0.0.1
```

## Build

Needs [Emscripten](https://emscripten.org/docs/getting_started/downloads.html) 7.0.5, CMake, Ninja and Node 24. Run in
the root of the repository:

```bash
emcmake cmake -S web -B web/build -G Ninja && ninja -C web/build
cd web
npm ci --ignore-scripts
npm run build
```

The page is then in `web/dist`. While working on it, `npx vite` serves the sources; run `ninja` again after changes to
the C++. The version comes from the git tag, as in the native program.

## npm package

`npm run build:package` makes `dist-package/`, the package `instantgs-web`: the same trainer with a small typed API for
other sites ([its README](package/README.md)). To try a build before it is released, pack it and install the file:

```bash
npm pack ./dist-package
npm install ./instantgs-web-<version>.tgz
```

Release tags publish it to npm from `ci.yml`, after the GitHub release and without a stored token; a tag like
`v1.2.3-beta.1` goes to the npm tag `next`. For this an owner of the package has to add a trusted publisher once, on
npmjs.com in the package's settings: GitHub Actions with organization `rivula`, repository `instantgs-vk`, workflow
`ci.yml`, no environment, and `npm publish` allowed. Do this just before a release: npm drops the setting if nothing is
published with it within 2 days. If the repository moves, add a new one and change `repository` in
`vite.package.config.ts` too, because npm compares that with the repository that publishes.

## Test

In `web`, after the build:

| Command | What it does |
|---|---|
| `npm run check` | types, and that every compute shader has a WebGPU version or a listed reason |
| `npm test` | the WebGPU layer and the C++ tests, in Node |
| `INSTANTGS_STORAGE_BUFFERS=10 npm test` | the C++ tests as on a GPU that allows only 10 storage buffers per shader, as Chrome does on Macs |
| `npm run test:chrome` | the C++ tests in the installed Chrome |
| `node tests/package.test.ts SCENE` | installs the built package in a new project and trains with it |
| `node tests/app.test.ts SCENE` | uses the page like a person, with a COLMAP folder |

`app.test.ts` also takes `--url URL` for a page that is already served, and `--native PROGRAM` to compare saved models
and scores with an `instantgs` binary.
