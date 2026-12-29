// How often and how large the live view is drawn: the one place that decides what it may cost.
//
// The view shares the GPU with the training. A picture only needs the forward pass of one camera, while a step does
// forward and backward for up to eight, so with at most as many pixels as a training photo one picture costs a fraction
// of a step. Counting steps instead of time therefore keeps the share of the view about the same on every GPU and
// scene; the shortest times only matter while the steps are very quick.
const TRAINING = {
  still: { steps: 15, ms: 250 },   // nobody moves the camera: at most one picture in 15 steps and 250 ms
  moving: { steps: 3, ms: 33 },    // someone does
  pixels: 960 * 540,
};
const AFTER_TRAINING_PIXELS = 1920 * 1080;

/** Size of the picture for an element of width x height CSS pixels. */
export function pictureSize(width: number, height: number, density: number, training: boolean, photoPixels: number) {
  const most = training ? Math.min(TRAINING.pixels, photoPixels || Infinity) : AFTER_TRAINING_PIXELS;
  const scale = Math.min(density, Math.sqrt(most / (width * height)));
  return { width: Math.max(16, Math.round(width * scale)), height: Math.max(16, Math.round(height * scale)) };
}

/** Decides in the worker, after every training step, whether to draw. */
export class PictureTimer {
  #steps = Infinity;
  #drawn = -Infinity;

  step() { ++this.#steps; }
  due(moved: boolean, training: boolean) {
    if (!training) return moved;
    const { steps, ms } = moved ? TRAINING.moving : TRAINING.still;
    return this.#steps >= steps && performance.now() - this.#drawn >= ms;
  }
  drew() {
    this.#steps = 0;
    this.#drawn = performance.now();
  }
}
