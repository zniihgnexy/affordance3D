"""Generate the two-visit pairs: one fresh process per pair, any number of workers, the same files for the same seed.

Per pair (attempt k uses the random stream [seed, pair, k]; a new attempt builds a new kitchen):
  1. kitchen: layout, style and object slots drawn from the stream; RoboCasa builds it and places the objects;
  2. plan: the pair's planned categories get targets and joint values (`plan.draw_pair`); rigid moves get a new
     place from RoboCasa's sampler; absent objects are parked out of sight;
  3. walk: free floor space (fixtures as in either visit) and viewpoints (`tour.plan_walk`); the second visit adds a
     small smooth offset;
  4. render each visit: RGB, depth, instance ids, poses; truth of every part and object;
  5. accept only if every change is seen (config `visibility`), then move the folder into place atomically.
Runs under the RoboCasa Python (see scripts/remote/run_robocasa_revisits.sh).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from affordance3d.revisits import manifest as M
from affordance3d.revisits import plan as P
from affordance3d.revisits import tour as T

SCRATCH = "tmp/robocasa_scratch"  # under the NAS folder; RoboCasa's temporary object XML goes here


def _round(values, digits: int = 6) -> list:
    return np.round(np.asarray(values, dtype=float), digits).tolist()


def _draw_scene(rng: np.random.Generator, cfg: dict) -> dict:
    scenes = cfg["scenes"]
    layouts = scenes["layouts"] if scenes["layouts"] != "all" else list(range(1, 61))
    styles = scenes["styles"] if scenes["styles"] != "all" else list(range(1, 61))
    n_objects = int(rng.integers(scenes["objects_per_scene"][0], scenes["objects_per_scene"][1] + 1))
    return {"layout": int(rng.choice(layouts)), "style": int(rng.choice(styles)),
            "env_seed": int(rng.integers(2**31 - 1)),
            "slots": [(int(rng.integers(1000)), float(rng.uniform(-1, 1))) for _ in range(n_objects)]}


def _truth(scene, env, inv, visit_poses: dict) -> dict:
    """Every part's theta, axis, pivot, body pose and box, and every object's pose and box, in the current state."""
    d = env.sim.data._data
    parts = []
    for p in inv.parts:
        theta = float(d.qpos[p["qpos"]])
        parts.append({"theta": round(theta, 6), "open_fraction": round(P.open_fraction(theta, *p["range"]), 6),
                      "axis_world": _round(d.xaxis[p["joint"]]), "pivot_world": _round(d.xanchor[p["joint"]]),
                      "body_pos": _round(d.xpos[p["body"]]), "body_quat_wxyz": _round(d.xquat[p["body"]]),
                      "aabb_world": scene.union_box(scene.geom_boxes(env, p["geoms"]))})
    objects = []
    for o in inv.objects:
        pose = visit_poses[o["name"]]
        objects.append({"present": pose is not None,
                        "pos": None if pose is None else _round(pose[0]),
                        "quat_wxyz": None if pose is None else _round(pose[1]),
                        "aabb_world": None if pose is None else scene.union_box(scene.geom_boxes(env, o["geoms"]))})
    return {"parts": parts, "objects": objects}


def _pose_check(camera, depth: np.ndarray, pose: np.ndarray, K: np.ndarray, grid: int, max_depth: float) -> float:
    """Largest gap (m) between rendered depth and a ray cast along the same pixel, over a grid of pixels."""
    h, w = depth.shape
    worst = 0.0
    for v in np.linspace(h * 0.1, h * 0.9, grid).astype(int):
        for u in np.linspace(w * 0.1, w * 0.9, grid).astype(int):
            if not 0 < depth[v, u] < max_depth:
                continue
            ray = np.linalg.inv(K) @ np.array([u, v, 1.0])
            hit = camera.ray_depth(pose[:3, 3].copy(), pose[:3, :3] @ ray / np.linalg.norm(ray))
            if hit > 0:
                worst = max(worst, abs(hit / np.linalg.norm(ray) - depth[v, u]))
    return worst


def _render_visit(camera, eyes: np.ndarray, targets: np.ndarray, out: Path, cfg: dict, n_instances: int) -> dict:
    cam = cfg["camera"]
    for sub in ("rgb", "depth", "mask"):
        (out / sub).mkdir(parents=True)
    K = T.intrinsics(cam["width"], cam["height"], cam["fovy_deg"])
    poses, pixels, pose_gap, plan_gap = [], [], 0.0, 0.0
    for i, (eye, target) in enumerate(zip(eyes, targets)):
        rgb, depth, ids, pose = camera.render(eye, target)
        name = f"{i:06d}.png"
        Image.fromarray(rgb).save(out / "rgb" / name)
        depth_mm = np.where(depth < cam["max_depth_m"], np.round(depth * 1000.0), 0).astype(np.uint16)
        Image.fromarray(depth_mm).save(out / "depth" / name)
        Image.fromarray(ids).save(out / "mask" / name)
        poses.append(pose)
        pixels.append(np.bincount(ids.ravel(), minlength=n_instances + 1))
        plan_gap = max(plan_gap, float(np.abs(pose - T.camera_poses(eye[None], target[None])[0]).max()))
        if i in (0, len(eyes) // 2):
            pose_gap = max(pose_gap, _pose_check(camera, depth, pose, K, cam["pose_check_grid"], cam["max_depth_m"]))
    np.save(out / "instance_pixels.npy", np.array(pixels, dtype=np.int32))
    (out / "cameras.json").write_text(json.dumps({
        "width": cam["width"], "height": cam["height"], "K": _round(K), "depth_unit": "mm",
        "max_depth_m": cam["max_depth_m"], "cam_to_world": [_round(p) for p in poses]}))
    return {"frames": len(eyes), "pose_check_max_m": round(pose_gap, 6), "pose_vs_plan_max": round(plan_gap, 6),
            "pixels": np.array(pixels)}


def _above(parts: list[dict], part: dict, name: str) -> bool:
    """True when part `name` is an ancestor of `part`."""
    parent = {p["name"]: p["parent"] for p in parts}
    above = part["parent"]
    while above is not None:
        if above == name:
            return True
        above = parent.get(above)
    return False


def _changes_record(draw: P.PairDraw, inv, poses: list[dict]) -> list[dict]:
    index = {p["name"]: k + 1 for k, p in enumerate(inv.parts)}
    index.update({o["name"]: len(inv.parts) + 1 + k for k, o in enumerate(inv.objects)})
    units = {p["name"]: P.UNITS[p["joint_type"]] for p in inv.parts}
    records = []
    for change in draw.changes:
        record = {"category": change.category, "target": change.target, "instance": index[change.target]}
        if change.category == "articulation":  # nested parts that move with the target
            record["carries"] = [p["name"] for p in inv.parts if _above(inv.parts, p, change.target)]
        if change.category == "articulation":
            record.update(before={"theta": round(change.before, 6)}, after={"theta": round(change.after, 6)},
                          delta=round(change.after - change.before, 6), unit=units[change.target])
        else:
            pose0, pose1 = poses[0][change.target], poses[1][change.target]
            record.update(before=None if pose0 is None else {"pos": _round(pose0[0]), "quat_wxyz": _round(pose0[1])},
                          after=None if pose1 is None else {"pos": _round(pose1[0]), "quat_wxyz": _round(pose1[1])})
            if pose0 is not None and pose1 is not None:
                record["distance_m"] = round(float(np.linalg.norm(pose1[0] - pose0[0])), 6)
        records.append(record)
    return records


def _seen(records: list[dict], pixels: list[np.ndarray], cfg: dict) -> bool:
    """Record per change the frames that see it in each visit; True when every change is seen where it exists."""
    ok = True
    for record in records:
        frames = [int((p[:, record["instance"]] >= cfg["min_pixels"]).sum()) for p in pixels]
        record["seen_frames"] = frames
        exists = [record["before"] is not None, record["after"] is not None]
        ok &= all(f >= cfg["min_frames"] for f, e in zip(frames, exists) if e)
    return ok


def _attempt(scene, index: int, attempt: int, categories: tuple[str, ...], cfg: dict, tmp: Path) -> dict:
    rng = P.pair_rng(cfg["seed"], index, attempt)
    np.random.seed(int(rng.integers(2**31 - 1)))  # in case RoboCasa reaches for the global streams
    random.seed(int(rng.integers(2**31 - 1)))
    drawn = _draw_scene(rng, cfg)
    started = time.time()
    env = scene.build(drawn["layout"], drawn["style"], drawn["env_seed"], drawn["slots"], cfg["scenes"])
    camera = None
    try:
        built = time.time()
        inv = scene.inventory(env, cfg)
        draw = P.draw_pair(rng, categories, inv.plan_parts(), [o["name"] for o in inv.objects], cfg["changes"])
        base = scene.object_poses(env, inv)
        poses = [dict(base), dict(base)]
        for v in (0, 1):
            poses[v].update({name: None for name in draw.absent[v]})
        for change in draw.changes:
            if change.category == "rigid_move":
                poses[1][change.target] = scene.sample_move(env, inv, change.target, draw.thetas[1], poses[1], rng,
                                                            cfg["scenes"])
        floor, obstacles, points = scene.walk_geometry(env, inv, cfg, draw.thetas)
        camera = scene.Camera(env, inv, cfg["camera"])
        tolerance = cfg["camera"]["los_tolerance_m"]
        walk = T.plan_walk(floor, obstacles, points, cfg["camera"], lambda e, t: camera.visible(e, t, tolerance))
        offsets = T.smooth_offsets(rng, len(walk["eyes"]), cfg["camera"]["revisit_offset_m"])
        routes = [(walk["eyes"], walk["targets"]), (walk["eyes"] + offsets, walk["targets"] + offsets)]
        visits, truth, pixels = [], [], []
        n_instances = len(inv.parts) + len(inv.objects)
        for v in (0, 1):
            scene.apply_state(env, inv, draw.thetas[v], poses[v])
            truth.append(_truth(scene, env, inv, poses[v]))
            rendered = _render_visit(camera, *routes[v], tmp / f"visit_{v}", cfg, n_instances)
            pixels.append(rendered.pop("pixels"))
            visits.append({"dir": f"visit_{v}", **rendered})
        records = _changes_record(draw, inv, poses)
        if not _seen(records, pixels, cfg["visibility"]):
            raise P.Infeasible("a change is not seen in the walk: " +
                               json.dumps([(r["target"], r["seen_frames"]) for r in records]))
        meta = M.pair_meta(index, attempt, drawn, categories, inv, truth, records, visits, draw.static_open, walk)
        (tmp / "timing.json").write_text(json.dumps({"build_s": round(built - started, 1),
                                                     "total_s": round(time.time() - started, 1)}))
        return meta
    finally:
        if camera is not None:
            camera.close()
        env.close()


def generate_pair(task: tuple) -> dict:
    """One pair, in a fresh process: try scenes until one carries the plan and shows every change."""
    index, categories, cfg, pairs_dir = task
    out = Path(pairs_dir) / f"pair_{index:04d}"
    if (out / "meta.json").exists():
        return M.manifest_entry(json.loads((out / "meta.json").read_text()))
    from affordance3d.revisits import robocasa_scene as scene

    failures = []
    for attempt in range(cfg["max_attempts"]):
        tmp = Path(pairs_dir) / f".tmp_pair_{index:04d}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            meta = _attempt(scene, index, attempt, tuple(categories), cfg, tmp)
        except (P.Infeasible, T.TourError, scene.SceneError) as error:
            failures.append(f"attempt {attempt}: {type(error).__name__}: {error}")
            print(f"pair {index}: {failures[-1]}", flush=True)
            continue
        meta["failed_attempts"] = failures
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
        tmp.rename(out)
        return M.manifest_entry(meta)
    shutil.rmtree(Path(pairs_dir) / f".tmp_pair_{index:04d}", ignore_errors=True)
    raise RuntimeError(f"pair {index}: no scene worked in {cfg['max_attempts']} attempts: {failures}")


def _init_worker(scratch: str) -> None:
    from affordance3d.revisits import robocasa_scene as scene

    scene.prepare_runtime(Path(scratch) / f"w{os.getpid()}")


def run(cfg: dict, folder: Path, pairs_dir: Path, indices: list[int] | None, workers: int) -> list[dict]:
    """Generate the pairs (all, or `indices`) with `workers` processes; one fresh process per pair."""
    plans = P.allocate_pairs(cfg["pairs"], cfg["changes"]["p_unchanged_pair"], tuple(cfg["changes"]["per_pair"]),
                             cfg["changes"]["category_weights"], cfg["seed"])
    (folder / "plan.json").write_text(json.dumps([{"index": p.index, "categories": p.categories} for p in plans]))
    chosen = [p for p in plans if indices is None or p.index in indices]
    pairs_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ["AFFORDANCE3D_NAS"]) / SCRATCH
    tasks = [(p.index, p.categories, cfg, str(pairs_dir)) for p in chosen]
    entries, started = [], time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(str(scratch),),
                                      maxtasksperchild=1) as pool:
        for entry in pool.imap_unordered(generate_pair, tasks):
            entries.append(entry)
            print(f"{len(entries)}/{len(tasks)} pairs, {time.time() - started:.0f} s: {entry['pair']} "
                  f"{entry['categories'] or 'unchanged'}", flush=True)
    return sorted(entries, key=lambda e: e["index"])
