"""Compares src/data with the reference Python code. Needs numpy and Pillow.
python3 tests/data_vs_reference.py <test_data binary> <InstantGS checkout> <COLMAP scene> [images...]"""
import ast
import json
import random
import subprocess
import sys
import tempfile
import types
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

binary, reference, scene, *pictures = sys.argv[1:]
sys.path.insert(0, reference)
from arguments import add_scene_arguments, add_training_arguments, check_arguments
from arguments.schedule import training_schedule
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary, sparse_directory
from utils.graphics_utils import camera_to_world, focal2fov, fov2focal, world_to_camera
from utils.ply_utils import read_ply


def run(*args):
    return subprocess.run([binary, *map(str, args)], check=True, capture_output=True, text=True).stdout.splitlines()


def options(args):
    parser = ArgumentParser(allow_abbrev=False)
    add_scene_arguments(parser, training=True)
    add_training_arguments(parser)
    opt = parser.parse_args(args)
    check_arguments([opt])
    return opt


def quality():
    tree = ast.parse(Path(reference, "full_eval.py").read_text())
    return next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and n.targets[0].id == "quality_args")


base = ["-s", "x"]
option_sets = [[], ["--iterations", "1600", *quality()], ["--iterations", "300", "--prune_iterations", "120", "200",
    "--res_downscale_until_iter", "50", "100", "--batch_size_until_iter", "80", "--freq_stats_interval", "7"],
    ["--optimizer_prune_fraction", "0", "--opacity_reset_after_structure_densify", "40", "--ema_decay", "0"],
    ["--iterations", "1", "--prune_iterations", "--res_downscales", "--res_downscale_until_iter"],
    ["--opacity_reset_after_structure_densify", "200", "--densify_until_iter", "990", "--prune_iterations", "440",
     "999", "--res_downscales", "3", "--res_downscale_until_iter", "77", "--sparse_adam_from_iter", "30"]]
for args in option_sets:
    opt = options(base + args)
    plan = training_schedule(opt)
    compiled = plan.compile(opt, 3.5)
    p, d = compiled.density_plan, compiled.density
    want = [f"{p.last_optimizer_prune} {p.downscaled_release_iteration} {p.window_steps} "
            f"{d.structure_stats_until_iter} {d.densification_stats_until_iter}"]
    want += [f"r {scale} {end}" for scale, end in plan.resolution_schedule]
    for i, (step, s) in enumerate(zip(p.steps, compiled.settings)):
        fields = [*map(int, step[:9]), float(step[9]), s.batch_size, plan.iteration_plan[i][1],
                  int(s.collect_frequency_stats), int(s.collect_densification_stats), float(s.entropy_weight),
                  int(s.use_sparse_adam), s.sh_degree, "%.9g" % np.float32(s.scale_reg)]
        want.append(" ".join(map(str, fields)))
    got = run("schedule", 3.5, *base, *args)
    assert got == want, next((a, b) for a, b in zip(got, want) if a != b)
print(f"schedule: {len(option_sets)} option sets equal")

source = Path(reference, "scene/cameras.py").read_text()
tree = ast.parse(source)
functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
             and n.name in ("shuffled_stack", "sample_camera_batches")]
module = {"random": random, "Counter": Counter}
exec(compile(ast.Module(functions, []), "cameras.py", "exec"), module)
for args, n_train, n_test, period, seed in ((option_sets[0], 219, 32, 10**9, 0), (option_sets[1], 57, 9, 3, 0),
                                            (option_sets[0], 5, 1, 2, 12345678901)):
    opt = options(base + args)
    random.seed(seed)
    train, test = list(range(n_train)), list(range(n_test))
    random.shuffle(train)
    random.shuffle(test)
    cameras = [types.SimpleNamespace(row=row, resolution_key=row % period == 0) for row in train]
    fake = types.SimpleNamespace(cameras=cameras, resolution_cameras=[cameras] * 4, stacked_transforms=None)
    batches, selected, _ = module["sample_camera_batches"](fake, training_schedule(opt), opt.iterations)
    got = [list(map(int, line.split())) for line in run("sample", n_train, n_test, period, seed, *base, *args)]
    position = {row: i for i, row in enumerate(train)}
    assert got[0] == train and got[1] == []
    assert got[2:] == [[position[selected[i].row] for i in batch] for _, batch in batches]
print("camera sampling: equal")

with tempfile.TemporaryDirectory() as folder:
    sparse = sparse_directory(scene)
    extr, intr = read_extrinsics_binary(f"{sparse}/images.bin"), read_intrinsics_binary(f"{sparse}/cameras.bin")
    R = np.array([qvec2rotmat(np.asarray(e.qvec)).T for e in extr.values()])
    T = np.array([e.tvec for e in extr.values()])
    names = [Path(e.name).stem for e in extr.values()]
    rows = sorted(range(len(names)), key=names.__getitem__)
    train, test = [r for i, r in enumerate(rows) if i % 8], rows[::8]
    centers = np.linalg.inv(world_to_camera(R[train], T[train], dtype=np.float32))[:, :3, 3].T
    radius = np.linalg.norm(centers - centers.mean(axis=1, keepdims=True), axis=0).max() * 1.1
    lines = [line for line in run("scene", scene, "images", 1, folder) if not line.startswith("Converting")]
    got_radius, got_points = lines[0].split()
    worst = 0
    assert [line.split()[0] for line in lines[1:]] == [names[i] for i in train]
    for i, line in zip(train, lines[1:]):
        values = np.array(line.split()[1:], np.float32)
        view = np.linalg.inv(np.linalg.inv(world_to_camera(R[i], T[i]))).T.astype(np.float32).ravel()
        c = intr[list(extr.values())[i].camera_id]
        fx, fy = c.params[0], c.params[1 if c.model == "PINHOLE" else 0]
        tan = np.tan(np.array([focal2fov(fx, c.width), focal2fov(fy, c.height)]) / 2)
        want = np.concatenate([view, -(R[i] @ T[i]), tan]).astype(np.float32)
        worst = max(worst, np.abs(values - want).max())
    points = read_ply(f"{sparse}/points3D.ply")["vertex"]
    assert int(got_points) == len(points)
    assert Path(folder, "input.ply").read_bytes() == Path(sparse, "points3D.ply").read_bytes()
    cameras = json.loads(Path(folder, "cameras.json").read_text())
    gap = 0
    for item, i in zip(cameras, test + train, strict=True):
        pose = camera_to_world(R[i], T[i])
        assert item["img_name"] == names[i]
        gap = max(gap, np.abs(pose[:3, 3] - item["position"]).max(), np.abs(pose[:3, :3] - item["rotation"]).max())
    print(f"scene: {len(train)}+{len(test)} views, {got_points} points, radius {got_radius} vs {radius}, "
          f"largest camera difference {worst}, cameras.json {gap:.2e}")

    rng = np.random.default_rng(0)
    values = rng.normal(size=(1003, 59)).astype(np.float32) * np.exp(rng.uniform(-12, 3, (1003, 1))).astype(np.float32)
    values[64:96, 6:51] = 0
    values.tofile(f"{folder}/raw")
    run("ply", f"{folder}/raw", f"{folder}/m.ply")
    ply = read_ply(f"{folder}/m.ply")
    vertex, exponent = ply["vertex"], ply["f_rest_exponent"]
    assert vertex.dtype.names[:7] == ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "f_rest_0")
    assert vertex.dtype.names[51:] == ("opacity", *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4)))
    rest = values[:, 6:51].reshape(-1, 15, 3).transpose(0, 2, 1).reshape(-1, 45)
    padded = np.pad(rest, ((0, 1024 - 1003), (0, 0))).reshape(32, 32, 45)
    bits = np.abs(padded).max(axis=1).view(np.int32)
    want = np.maximum((bits >> 23) - np.where(bits & 0x7fffff <= 0x7e0000, 133, 132), -126)
    codes = np.round(np.ldexp(padded, -want[:, None])).reshape(-1, 45)[:1003]
    for i in range(45):
        assert (exponent[f"f_rest_{i}"] == want[:, i]).all() and (vertex[f"f_rest_{i}"] == codes[:, i]).all()
    others = [n for n in vertex.dtype.names if not n.startswith("f_rest")]
    assert (np.stack([vertex[n] for n in others], 1) == values[:, [*range(6), *range(51, 59)]]).all()
    print("model PLY: equal")

    for path in pictures:
        for resolution in (1, 2, 4, 8, -1, 777, 100):
            with Image.open(path) as image:
                w, h = image.size
                if resolution in (1, 2, 4, 8):
                    size = max(1, round(w / resolution)), max(1, round(h / resolution))
                else:
                    scale = w / resolution if resolution != -1 else max(1, w / 1600)
                    size = int(w / scale), max(1, int(h / scale))
                want = np.asarray(image.convert("RGB").resize(size))
            assert run("image", path, resolution, f"{folder}/img") == [f"{size[0]} {size[1]}"]
            got = np.fromfile(f"{folder}/img", np.uint8).reshape(want.shape)
            if (got != want).any():
                diff = np.abs(got.astype(int) - want)
                print(f"image {path} -r {resolution}: {(diff > 0).mean():.2%} differ, largest {diff.max()}")
                break
        else:
            print(f"image {path}: equal at 7 resolutions")
