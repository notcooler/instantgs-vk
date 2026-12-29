// Camera poses and the few vector functions they need. World and camera are COLMAP's: x right, y down, z forward.
import type { SceneCamera } from './protocol.ts';

export type V3 = [number, number, number];
export const add = (a: V3, b: V3, s = 1): V3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
export const sub = (a: V3, b: V3) => add(a, b, -1);
export const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const unit = (a: V3): V3 => { const n = Math.hypot(...a) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
/** v turned around a unit axis. */
export function turn(v: V3, axis: V3, angle: number): V3 {
  const c = Math.cos(angle), s = Math.sin(angle);
  return add(add([v[0] * c, v[1] * c, v[2] * c], cross(axis, v), s), axis, dot(axis, v) * (1 - c));
}

export interface Pose { position: V3; right: V3; down: V3; forward: V3 }

/** From a column-major world to camera matrix. */
export function poseOf(v: number[]): Pose {
  const row = (k: number): V3 => [v[k], v[4 + k], v[8 + k]];
  const right = row(0), down = row(1), forward = row(2);
  const position = add(add(add([0, 0, 0], right, -v[12]), down, -v[13]), forward, -v[14]);
  return { position, right, down, forward };
}

export function matrixOf({ position: p, right: r, down: d, forward: f }: Pose): number[] {
  return [r[0], d[0], f[0], 0, r[1], d[1], f[1], 0, r[2], d[2], f[2], 0, -dot(r, p), -dot(d, p), -dot(f, p), 1];
}

/** World up: roughly the mean of the cameras' up vectors. */
export function upOf(cameras: SceneCamera[]): V3 {
  const sum = cameras.reduce<V3>((s, c) => sub(s, poseOf(c.view).down), [0, 0, 0]);
  return Math.hypot(...sum) > 1e-3 * cameras.length ? unit(sum) : unit(sub([0, 0, 0], poseOf(cameras[0].view).down));
}

/** The point that the cameras look at: nearest to all their axes. Undefined if they do not share one. */
export function centreOf(cameras: SceneCamera[]): V3 | undefined {
  const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b: V3 = [0, 0, 0], poses = cameras.map(c => poseOf(c.view));
  for (const { position: p, forward: f } of poses)
    for (let i = 0; i < 3; ++i)
      for (let j = 0; j < 3; ++j) {
        const a = ((i === j ? 1 : 0) - f[i] * f[j]) / poses.length;
        m[i][j] += a;
        b[i] += a * p[j];
      }
  const [x, y, z] = m as V3[], det = dot(x, cross(y, z));
  if (det < 0.01) return;  // nearly parallel axes
  const inverse = [cross(y, z), cross(z, x), cross(x, y)];  // columns times det, and m is symmetric
  const centre = [0, 1, 2].map(k => dot(inverse[k], b) / det) as V3;
  const inFront = poses.filter(p => dot(unit(sub(centre, p.position)), p.forward) > 0.5).length;
  return inFront > 0.7 * poses.length ? centre : undefined;
}

/**
 * Distance along the pose's axis to what is seen in direction (x, y), where x and y are tangents: from COLMAP's points
 * in a cone that widens until it holds a few.
 */
export function depthAt(points: Float32Array, pose: Pose, x: number, y: number, tanY: number): number | undefined {
  const { position: p, right: r, down: d, forward: f } = pose;
  for (const size of [0.02, 0.05, 0.12, 0.3, 1]) {
    const reach = (size * tanY) ** 2, depths: number[] = [];
    for (let i = 0; i + 2 < points.length; i += 3) {
      const q0 = points[i] - p[0], q1 = points[i + 1] - p[1], q2 = points[i + 2] - p[2];
      const z = q0 * f[0] + q1 * f[1] + q2 * f[2];
      if (z <= 0.01) continue;
      const u = (q0 * r[0] + q1 * r[1] + q2 * r[2]) / z - x, v = (q0 * d[0] + q1 * d[1] + q2 * d[2]) / z - y;
      if (u * u + v * v < reach) depths.push(z);
    }
    // What is in front hides the rest, but the very nearest points may be stray.
    if (depths.length >= 5) return depths.sort((a, b) => a - b)[Math.floor(depths.length * 0.25)];
  }
}
