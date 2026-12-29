// Messages between the page (main.ts) and the training worker (worker.ts). Events from C++ (web/src/app.cpp) are passed
// on as they are.

/** A file of the chosen folder. path is relative to the scene root: "sparse/0/images.bin", "images/a/b.jpg". */
export interface SceneFile { path: string; file: File }

/** A camera of the page: view is column-major world to camera with +z forward and y down (COLMAP). */
export interface View {
  view: number[];              // 16
  centre: [number, number, number];
  tanX: number; tanY: number;  // of half the field of view
  width: number; height: number;
}

/** Of a saved model: the layout that other tools read, or InstantGS's own, which is a third as large. */
export type Format = 'standard' | 'instantgs';

export type ToWorker =
  | { type: 'canvas'; canvas: OffscreenCanvas }                // once, first
  | { type: 'scene'; files: SceneFile[]; options: string[] }   // options as for `instantgs train`: ['--eval', '-r', '4']
  | { type: 'train'; options: string[] }
  | { type: 'stop' }                                           // keeps the model as it is then
  | { type: 'view'; view: View }                               // whenever the camera or the canvas size changes
  | { type: 'save'; format: Format; file?: FileSystemFileHandle };  // file: write there, not into a Blob

export interface SceneCamera { name: string; view: number[]; tanX: number; tanY: number }

export type FromWorker =
  | { type: 'ready'; gpu: string; version: string }
  | { type: 'scene'; photos: number; points: number; width: number; height: number; radius: number;
      cameras: SceneCamera[] }
  | { type: 'progress'; phase: 'photos' | 'training'; done: number; total: number; gaussians: number }
  | { type: 'trained'; seconds: number; gaussians: number; peakBytes: number; stopped: boolean }
  | { type: 'saved'; name: string; data: Blob }
  | { type: 'written'; name: string; bytes: number }           // saved into the file that the page passed
  | { type: 'scores'; done: number; total: number; psnr: number; ssim: number }  // with --eval; means so far
  | { type: 'error'; message: string }
  | { type: 'log'; line: string };
