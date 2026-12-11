"""One stage-1a pair as the explanation ladder sees it (ground-truth camera poses throughout).

    Frames  one visit's depth (strided), as the nearest and farthest depth in a small window, its colours and poses
    Cloud   voxelised world points of one visit: position, colour, instance id of the pixel they came from
    Unit    what the memory knows: a part (an eligible door or drawer, with its non-eligible children such as knobs,
            its ground-truth joint type, axis, pivot, range and visit-1 theta) or an object; plus the truth used only
            for scoring (label, delta theta)

The memory is built from visit 1 with ground-truth segmentation (the parts and objects of the instance masks). Visit
2 enters as raw depth and colour; the instance ids of its points are kept only for the upper-bound row (ground-truth
registration) and for scoring.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from affordance3d.revisits.manifest import quat_matrix

PART, OBJECT = "part", "object"
UNCHANGED, PART_STATE, MOVED, ADDITION, REMOVAL = "unchanged", "part_state", "moved", "addition", "removal"
GT_CLASSES = (UNCHANGED, PART_STATE, MOVED, ADDITION, REMOVAL)
_GT_OF_CHANGE = {"articulation": PART_STATE, "rigid_move": MOVED, "addition": ADDITION, "removal": REMOVAL}


@dataclass(frozen=True)
class Frames:
    K: np.ndarray             # (3, 3) intrinsics of the strided images
    world_to_cam: np.ndarray  # (F, 4, 4)
    near: np.ndarray          # (F, h, w) float32, nearest depth in the window; inf where nothing within max depth
    far: np.ndarray           # (F, h, w) float32, farthest depth in the window
    rgb: np.ndarray           # (F, h, w, 3) uint8


@dataclass(frozen=True)
class Cloud:
    xyz: np.ndarray    # (N, 3) float64, world
    rgb: np.ndarray    # (N, 3) float32
    label: np.ndarray  # (N,) int32 instance id of the pixel (0: no instance)


@dataclass(frozen=True)
class Unit:
    uid: int
    kind: str                    # PART or OBJECT
    name: str
    ids: tuple[int, ...]         # instance ids that belong to this unit
    parent: int | None           # uid of the eligible part this one hangs on (moves with it), parts only
    joint_type: str | None = None
    axis: np.ndarray | None = None
    pivot: np.ndarray | None = None
    range: tuple[float, float] | None = None
    theta0: float | None = None  # visit-1 theta (the memory's current state)
    gt: str = UNCHANGED          # truth, for scoring only
    gt_delta: float | None = None
    pose: tuple[np.ndarray | None, np.ndarray | None] = (None, None)  # objects: 4x4 world pose per visit (truth)


@dataclass(frozen=True)
class Pair:
    name: str
    meta: dict
    visits: tuple[Frames, Frames]
    memory: Cloud     # visit 1
    observed: Cloud   # visit 2
    units: tuple[Unit, ...]
    unit_of_id: dict  # instance id -> uid (ids of background parts are absent)


def _read(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image)


def load_frames(visit_dir: Path, stride: int, frames: list[int] | None, window: int,
                max_depth_m: float) -> tuple[Frames, np.ndarray, np.ndarray]:
    """The strided frames of one visit, plus the strided depth in metres (inf: no surface) and instance masks."""
    cams = json.loads((visit_dir / "cameras.json").read_text())
    indices = list(range(len(cams["cam_to_world"]))) if frames is None else frames
    scale = 1e-3 if cams["depth_unit"] == "mm" else 1.0
    depth, rgb, mask = [], [], []
    for k in indices:
        d = _read(visit_dir / "depth" / f"{k:06d}.png")[::stride, ::stride].astype(np.float32) * scale
        depth.append(np.where((d > 0) & (d < max_depth_m), d, np.inf))
        rgb.append(_read(visit_dir / "rgb" / f"{k:06d}.png")[::stride, ::stride, :3])
        mask.append(_read(visit_dir / "mask" / f"{k:06d}.png")[::stride, ::stride].astype(np.int32))
    depth = np.stack(depth)
    K = np.diag([1.0 / stride, 1.0 / stride, 1.0]) @ np.asarray(cams["K"], dtype=float)
    poses = np.asarray(cams["cam_to_world"], dtype=float)[indices]
    return make_frames(K, poses, depth, np.stack(rgb), window), depth, np.stack(mask)


def make_frames(K: np.ndarray, cam_to_world: np.ndarray, depth: np.ndarray, rgb: np.ndarray, window: int) -> Frames:
    """Frames from (F, h, w) depth in metres (inf: no surface), colours and camera-to-world poses."""
    footprint = (1, window, window)
    return Frames(K=np.asarray(K, float), world_to_cam=np.linalg.inv(cam_to_world),
                  near=ndimage.minimum_filter(depth, footprint), far=ndimage.maximum_filter(depth, footprint),
                  rgb=rgb)


def voxel_keys(xyz: np.ndarray, voxel: float) -> np.ndarray:
    cells = np.floor(xyz / voxel).astype(np.int64) + (1 << 20)
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def build_cloud(frames: Frames, depth: np.ndarray, mask: np.ndarray, voxel: float) -> Cloud:
    """Back-project every strided pixel with a surface and keep one point per voxel (mean position and colour; the
    instance id of the first pixel that fell into it, in frame and pixel order)."""
    F, h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    fx, fy, cx, cy = frames.K[0, 0], frames.K[1, 1], frames.K[0, 2], frames.K[1, 2]
    xyz, rgb, label = [], [], []
    for f in range(F):
        ok = np.isfinite(depth[f])
        z = depth[f][ok]
        cam = np.stack([(u[ok] - cx) / fx * z, (v[ok] - cy) / fy * z, z], axis=1)
        c2w = np.linalg.inv(frames.world_to_cam[f])
        xyz.append(cam @ c2w[:3, :3].T + c2w[:3, 3])
        rgb.append(frames.rgb[f][ok])
        label.append(mask[f][ok])
    xyz, rgb, label = np.concatenate(xyz), np.concatenate(rgb).astype(np.float32), np.concatenate(label)
    _, first, inverse, counts = np.unique(voxel_keys(xyz, voxel), return_index=True, return_inverse=True,
                                          return_counts=True)
    mean_xyz = np.stack([np.bincount(inverse, xyz[:, k]) for k in range(3)], axis=1) / counts[:, None]
    mean_rgb = np.stack([np.bincount(inverse, rgb[:, k]) for k in range(3)], axis=1) / counts[:, None]
    return Cloud(xyz=mean_xyz, rgb=mean_rgb.astype(np.float32), label=label[first].astype(np.int32))


def _pose(visit: dict) -> np.ndarray | None:
    if not visit["present"]:
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_matrix(visit["quat_wxyz"]), visit["pos"]
    return T


def build_units(meta: dict) -> tuple[tuple[Unit, ...], dict]:
    """Parts: every eligible part with its non-eligible descendants; an eligible part under another eligible part
    is its own unit that moves with that one. Objects: one unit each. Truth from the change records."""
    parts = {p["name"]: p for p in meta["parts"]}
    truth = {c["target"]: c for c in meta["changes"]}

    def eligible_ancestor(name: str) -> str | None:
        above = parts[name]["parent"]
        while above is not None and not parts[above]["eligible"]:
            above = parts[above]["parent"]
        return above

    eligible = [p for p in meta["parts"] if p["eligible"]]
    uid_of = {p["name"]: k for k, p in enumerate(eligible)}
    members = {p["name"]: [p["id"]] for p in eligible}
    for p in meta["parts"]:
        if not p["eligible"] and (owner := eligible_ancestor(p["name"])) is not None:
            members[owner].append(p["id"])
    units = []
    for p in eligible:
        v0 = p["visits"][0]
        change = truth.get(p["name"])
        owner = eligible_ancestor(p["name"])
        units.append(Unit(uid=uid_of[p["name"]], kind=PART, name=p["name"], ids=tuple(members[p["name"]]),
                          parent=None if owner is None else uid_of[owner], joint_type=p["joint_type"],
                          axis=np.asarray(v0["axis_world"], float), pivot=np.asarray(v0["pivot_world"], float),
                          range=(float(p["range"][0]), float(p["range"][1])), theta0=float(v0["theta"]),
                          gt=PART_STATE if change else UNCHANGED,
                          gt_delta=None if change is None else float(change["after"]["theta"] -
                                                                     change["before"]["theta"])))
    for o in meta["objects"]:
        change = truth.get(o["name"])
        units.append(Unit(uid=len(units), kind=OBJECT, name=o["name"], ids=(o["id"],), parent=None,
                          gt=UNCHANGED if change is None else _GT_OF_CHANGE[change["category"]],
                          pose=(_pose(o["visits"][0]), _pose(o["visits"][1]))))
    unit_of_id = {i: u.uid for u in units for i in u.ids}
    return tuple(units), unit_of_id


def load_pair(pair_dir: Path, cfg: dict) -> Pair:
    inp = cfg["input"]
    meta = json.loads((pair_dir / "meta.json").read_text())
    frames = None if inp["frames"] == "all" else list(inp["frames"])
    loaded = [load_frames(pair_dir / f"visit_{k}", inp["stride"], frames, cfg["evidence"]["window_px"],
                          inp["max_depth_m"]) for k in (0, 1)]
    clouds = [build_cloud(f, d, m, inp["voxel_m"]) for f, d, m in loaded]
    units, unit_of_id = build_units(meta)
    return Pair(name=meta["pair"], meta=meta, visits=(loaded[0][0], loaded[1][0]), memory=clouds[0],
                observed=clouds[1], units=units, unit_of_id=unit_of_id)


def unit_index(label: np.ndarray, unit_of_id: dict) -> np.ndarray:
    """Per point, the uid of its unit, or -1 (background, or a part that is never a unit)."""
    lut = np.full(int(label.max(initial=0)) + 1, -1, dtype=np.int32)
    for i, uid in unit_of_id.items():
        if i < len(lut):
            lut[i] = uid
    return lut[label]
