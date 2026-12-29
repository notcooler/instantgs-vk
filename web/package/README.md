# instantgs-web

Trains 3D Gaussian splats from photos **in the browser**, on the visitor's own GPU. Nothing is uploaded.

```bash
npm install instantgs-web
```

```html
<input type="file" id="folder" webkitdirectory>
<canvas id="view" style="width: 100%; height: 70vh"></canvas>
```

```js
import { Trainer, pickedFiles, sceneFiles } from 'instantgs-web';

const trainer = await Trainer.create({ canvas: document.querySelector('#view') });

document.querySelector('#folder').onchange = async e => {
  const { scenes, problem } = sceneFiles(pickedFiles(e.target.files));
  if (!scenes.length) return alert(problem);

  await trainer.load(scenes[0].files);
  const result = await trainer.train({ score: true }, {
    onProgress: p => console.log(p.phase, p.done, p.total),
  });
  console.log(`${result.gaussians} Gaussians in ${result.seconds.toFixed(1)} s, ${result.scores?.psnr.toFixed(2)} dB`);

  const ply = await trainer.save();  // a Blob: a PLY for SuperSplat, PlayCanvas, Spark, ...
};
```

The input is a folder that [COLMAP](https://colmap.github.io/) has processed: `images/` with the photos and `sparse/0/`
with its `.bin` files. COLMAP itself does not run in the browser.

## API

| | |
|---|---|
| `missingFeature()` | what this browser lacks, or `undefined`. Check it before showing a training button |
| `Trainer.create({ canvas?, controls?, onLog? })` | starts the worker and the GPU. Without a canvas nothing is drawn |
| `load(files, options?)` | reads a scene; tells photos, points, cameras and the GPU memory needed by photo size |
| `train(options?, { onProgress?, signal? })` | trains. An `AbortSignal` ends it early and keeps the model so far |
| `save(format?)` | the model as a `Blob`: `'standard'` or `'instantgs'` |
| `saveTo(fileHandle, format?)` | writes it straight to a file from `showSaveFilePicker` |
| `showCamera(index)`, `setView(view)` | move the live view |
| `dispose()` | ends the worker and frees the GPU |

Options of `train`: `photoSize` (`'auto'`, 1, 2, 4, 8), `quality` (`'standard'`, `'high'`), `steps`, `background`, `score`,
and `extra`, more options of the `instantgs train` command. Everything is typed.

One call at a time: a second `train` while one runs is rejected. `files` can also be made from fetched Blobs:
`{ path: 'images/a.jpg', file: blob }`.

On the canvas, drag to orbit, use the wheel to zoom, W A S D to fly and double click to choose the centre. Give the canvas
a size with CSS, and use a new canvas for a new trainer.

## Requirements

* A current desktop Chrome or Edge (WebGPU and WebAssembly JSPI), and a page on https or localhost. Tested with Chrome
  159 on Windows with one AMD card; other GPUs, Firefox and Safari have not been tested.
* A bundler that understands `new Worker(new URL(...))`, or no bundler: the package is plain ES modules that can be
  served as they are. The files must come from your own site, because browsers do not start workers from another one.
* **Vite** needs one line for its development server:

```js
export default { optimizeDeps: { exclude: ['instantgs-web'] }, worker: { format: 'es' } };
```

## Credits

The method is [InstantGS](https://github.com/jonggul2/InstantGS) by Kim and Won. This is part of
[instantgs-vk](https://github.com/notcooler/instantgs-vk), an independent port written by Claude and supervised by
notcooler. Apache-2.0; notices for included software are in `THIRD_PARTY_NOTICES.txt`.
