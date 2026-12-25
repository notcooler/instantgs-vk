#!/usr/bin/env python3
"""Writes a small synthetic model folder (ground disc and three coloured spheres, a ring of cameras) for viewer checks:
viewer_model.py OUT, then instantgs view -m OUT --screenshot shot.png [--mode points|ellipsoids] [--cameras]."""
import json
import os
import sys
import numpy as np

out = sys.argv[1]
os.makedirs(f"{out}/point_cloud/iteration_1000", exist_ok=True)
rng = np.random.default_rng(1)


def frame(normal):  # w, x, y, z quaternion turning +z to normal
    q = np.stack([1 + normal[:, 2], -normal[:, 1], normal[:, 0], 0 * normal[:, 0]], 1)
    q[normal[:, 2] < -0.9999] = [0, 1, 0, 0]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# COLMAP axes: y points down, so the ground is at y = 1 and the spheres rest on it.
r, a = 3 * np.sqrt(rng.random(6000)), rng.random(6000) * 2 * np.pi
xyz = [np.stack([r * np.cos(a), np.full_like(r, 1.0), r * np.sin(a)], 1)]
check = ((np.floor(xyz[0][:, 0]) + np.floor(xyz[0][:, 2])) % 2)[:, None]
rgb, normal = [0.3 + 0.5 * check * np.ones(3)], [np.tile([0.0, -1, 0], (6000, 1))]
for centre, radius, color in (((-1.2, 0.4, 0), 0.6, (0.9, 0.2, 0.15)), ((0.3, 0.2, 0.6), 0.8, (0.2, 0.7, 0.3)),
                              ((1.3, 0.5, -0.8), 0.5, (0.2, 0.35, 0.9))):
    n = rng.normal(size=(3000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    xyz.append(np.array(centre) + radius * n)
    rgb.append(np.array(color) * (0.65 - 0.35 * n[:, 1:2]))
    normal.append(n)
xyz, rgb, normal = map(np.concatenate, (xyz, rgb, normal))
columns = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}
columns |= {f"f_dc_{i}": (rgb[:, i] - 0.5) / 0.28209479177387814 for i in range(3)}
columns |= {f"f_rest_{i}": np.zeros(len(xyz)) for i in range(45)}
columns |= {"opacity": np.full(len(xyz), 3.0)}
columns |= {f"scale_{i}": np.full(len(xyz), np.log(0.004 if i == 2 else 0.035)) for i in range(3)}
columns |= {f"rot_{i}": frame(normal)[:, i] for i in range(4)}


def write_ply(path, data):
    names = {"<f4": "float", "|u1": "uchar"}
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(data)}"]
    header += [f"property {names[data.dtype[n].str]} {n}" for n in data.dtype.names] + ["end_header\n"]
    with open(path, "wb") as f:
        f.write("\n".join(header).encode() + data.tobytes())


model = np.zeros(len(xyz), [(n, "<f4") for n in columns])
for name, values in columns.items():
    model[name] = values
write_ply(f"{out}/point_cloud/iteration_1000/point_cloud.ply", model)
cloud = np.zeros(len(xyz), [(n, "<f4") for n in ("x", "y", "z", "nx", "ny", "nz")]
                 + [(n, "u1") for n in ("red", "green", "blue")])
for i in range(3):
    cloud["xyz"[i]] = xyz[:, i]
    cloud[("red", "green", "blue")[i]] = np.clip(rgb[:, i] * 255, 0, 255)
write_ply(f"{out}/input.ply", cloud)
cameras = []
for i in range(12):
    t = 2 * np.pi * i / 12
    position = np.array([4 * np.cos(t), -1.5, 4 * np.sin(t)])
    forward = np.array([0, 0.4, 0]) - position
    forward /= np.linalg.norm(forward)
    right = np.cross([0, 1, 0], forward)
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward], 1)
    cameras.append({"id": i, "img_name": f"view_{i:02}", "width": 640, "height": 400, "position": position.tolist(),
                    "rotation": rotation.tolist(), "fx": 520.0, "fy": 520.0})
json.dump(cameras, open(f"{out}/cameras.json", "w"))
json.dump({"compact_box_mult": 1.0, "eval": False, "white_background": False}, open(f"{out}/config.json", "w"))
