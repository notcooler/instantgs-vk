// The camera of the live view, moved with mouse, touch and keyboard.
import { add, depthAt, dot, matrixOf, sub, turn } from './geometry.ts';
import type { Pose, V3 } from './geometry.ts';

const STEEPEST = 85 * Math.PI / 180;  // orbiting stops short of looking straight up or down
const FLY: Record<string, V3> = {     // right, up, forward
  KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyA: [-1, 0, 0], KeyD: [1, 0, 0], KeyE: [0, 1, 0], KeyQ: [0, -1, 0],
};
const ORBIT: Record<string, [number, number]> = {
  ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1],
};

export class Controls {
  enabled = false;
  pose: Pose = { position: [0, 0, 0], right: [1, 0, 0], down: [0, 1, 0], forward: [0, 0, 1] };
  pivot: V3 = [0, 0, 1];             // the point to orbit around
  up: V3 = [0, -1, 0];
  tanY = 0.5;                        // of half the vertical field of view
  speed = 1;                         // world units per second when flying
  points: Float32Array = new Float32Array();

  #element: HTMLElement;
  #moved: () => void;
  #picked: () => void;
  #pointers = new Map<number, { x: number; y: number }>();
  #keys = new Set<string>();
  #fast = false;                     // shift is down
  #last = 0;

  #listening = new AbortController();

  /** Stops listening. */
  dispose() { this.#listening.abort(); this.#keys.clear(); }

  /** moved: the user changed the camera. picked: they chose a new pivot. */
  constructor(element: HTMLElement, moved: () => void, picked: () => void) {
    this.#element = element;
    this.#moved = moved;
    this.#picked = picked;
    const { signal } = this.#listening;
    element.addEventListener('pointerdown', e => {
      if (!this.enabled) return;
      element.setPointerCapture(e.pointerId);
      this.#pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      element.classList.add('dragging');
    }, { signal });
    element.addEventListener('pointermove', e => this.#drag(e), { signal });
    for (const end of ['pointerup', 'pointercancel', 'lostpointercapture'] as const)
      element.addEventListener(end, e => {
        this.#pointers.delete(e.pointerId);
        if (!this.#pointers.size) element.classList.remove('dragging');
      }, { signal });
    element.addEventListener('contextmenu', e => { if (this.enabled) e.preventDefault(); }, { signal });
    element.addEventListener('wheel', e => {
      if (!this.enabled) return;
      e.preventDefault();
      const pixels = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 800 : 1);
      this.#zoom(Math.exp(Math.max(-300, Math.min(300, pixels)) * (e.ctrlKey ? 0.01 : 0.0015)), e.clientX, e.clientY);
      moved();
    }, { passive: false, signal });
    element.addEventListener('dblclick', e => { if (this.enabled) this.#pick(e.clientX, e.clientY); }, { signal });
    addEventListener('keydown', e => {
      this.#fast = e.shiftKey;
      if (!this.enabled || e.ctrlKey || e.metaKey || e.altKey) return;
      const typing = (e.target as Element).matches?.('input:not([type=checkbox]), select, textarea');
      if (!(e.code in FLY && !typing) && !(e.code in ORBIT && e.target === element)) return;
      e.preventDefault();
      if (!this.#keys.size) {
        this.#last = performance.now();
        requestAnimationFrame(now => this.#fly(now));
      }
      this.#keys.add(e.code);
    }, { signal });
    addEventListener('keyup', e => { this.#fast = e.shiftKey; this.#keys.delete(e.code); }, { signal });
    addEventListener('blur', () => this.#keys.clear(), { signal });
  }

  matrix() { return matrixOf(this.pose); }

  /** Where the pivot is on the element, in CSS pixels. */
  pivotOnScreen() {
    const q = sub(this.pivot, this.pose.position), z = dot(q, this.pose.forward);
    const scale = this.#size() / (z * this.tanY);
    return { x: this.#element.clientWidth / 2 + dot(q, this.pose.right) * scale,
      y: this.#element.clientHeight / 2 + dot(q, this.pose.down) * scale };
  }

  #size() { return this.#element.clientHeight / 2; }
  #shift(by: V3, withPivot: boolean) {
    this.pose = { ...this.pose, position: add(this.pose.position, by) };
    if (withPivot) this.pivot = add(this.pivot, by);
  }
  /** Distance to the plane of the pivot; never 0, so that one can always move on. */
  #depth() { return Math.max(dot(sub(this.pivot, this.pose.position), this.pose.forward), this.speed * 0.05); }

  /** Tangents of the direction at a point of the window. */
  #direction(x: number, y: number) {
    const box = this.#element.getBoundingClientRect(), scale = this.tanY / this.#size();
    return { x: (x - box.x - box.width / 2) * scale, y: (y - box.y - box.height / 2) * scale };
  }

  #orbit(dx: number, dy: number) {
    const { position, right, down, forward } = this.pose;
    const elevation = Math.asin(Math.max(-1, Math.min(1, dot(forward, this.up))));
    let tilt = -dy;
    tilt = tilt > 0 ? Math.min(tilt, Math.max(0, STEEPEST - elevation))
      : Math.max(tilt, Math.min(0, -STEEPEST - elevation));
    const both = (v: V3) => turn(turn(v, right, tilt), this.up, -dx);
    this.pose = { position: add(this.pivot, both(sub(position, this.pivot))), right: both(right), down: both(down),
      forward: both(forward) };
  }

  #pan(dx: number, dy: number) {
    const scale = this.tanY * this.#depth() / this.#size();
    this.#shift(add(add([0, 0, 0], this.pose.right, -dx * scale), this.pose.down, -dy * scale), true);
  }

  /** Multiplies the distance to the pivot's plane; what is under the point stays there. */
  #zoom(factor: number, x: number, y: number) {
    const at = this.#direction(x, y), step = this.#depth() * (1 - factor), { right, down, forward } = this.pose;
    this.#shift(add(add(add([0, 0, 0], forward, step), right, at.x * step), down, at.y * step), false);
  }

  #drag(e: PointerEvent) {
    const old = this.#pointers.get(e.pointerId);
    if (!old || !this.enabled) return;
    const dx = e.clientX - old.x, dy = e.clientY - old.y;
    if (!dx && !dy) return;
    if (this.#pointers.size === 1) {
      if (e.shiftKey || e.buttons & 6) this.#pan(dx, dy);
      else this.#orbit(dx * Math.PI / this.#size() / 2, dy * Math.PI / this.#size() / 2);
    } else {  // two fingers: each does half of the pan
      const [, other] = [...this.#pointers].find(([id]) => id !== e.pointerId)!;
      const before = Math.hypot(old.x - other.x, old.y - other.y);
      const after = Math.hypot(e.clientX - other.x, e.clientY - other.y);
      this.#pan(dx / 2, dy / 2);
      if (before > 0 && after > 0) this.#zoom(before / after, (e.clientX + other.x) / 2, (e.clientY + other.y) / 2);
    }
    this.#pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.#moved();
  }

  #pick(x: number, y: number) {
    const at = this.#direction(x, y), depth = depthAt(this.points, this.pose, at.x, at.y, this.tanY);
    if (!depth) return;
    const { position, right, down, forward } = this.pose;
    this.pivot = add(add(add(position, forward, depth), right, at.x * depth), down, at.y * depth);
    this.#picked();
  }

  #fly(now: number) {
    if (!this.#keys.size || !this.enabled) { this.#keys.clear(); return; }
    const seconds = Math.min(0.1, Math.max(0, now - this.#last) / 1000), { right, forward } = this.pose;
    this.#last = now;
    const step = seconds * this.speed * (this.#fast ? 4 : 1);
    for (const key of this.#keys) {
      const move = FLY[key], orbit = ORBIT[key];
      if (move) {
        const aside = add(add([0, 0, 0], right, move[0] * step), this.up, move[1] * step);
        this.#shift(add(aside, forward, move[2] * step), true);
      } else if (orbit) this.#orbit(orbit[0] * seconds, orbit[1] * seconds);
    }
    this.#moved();
    requestAnimationFrame(next => this.#fly(next));
  }
}
