"""The one see-through test every method shares, and the small geometric helpers around it.

A world point is projected into every frame of a visit (ground-truth poses). In a frame where it lands inside the
image and in front of the camera, the depth window around its pixel gives one of three answers:
    contradicted  every depth in the window lies beyond the point by more than the tolerance: the camera saw
                  through the place where the point should be, so that surface is not there in this visit
    confirmed     the point's depth lies within the window's depth span (tolerance added): a surface is there;
                  its colour is compared with the pixel's (same colour or not)
    occluded      every depth in the window is in front of the point: no evidence
Over all frames: a point is contradicted when at least `min_contra_frames` frames contradict it and they outnumber
the frames that confirm it. A point with no contradicting or confirming frame is unknown (not observed).
Memory points (visit 1) contradicted by visit 2 have vanished; visit-2 points contradicted by visit 1 have appeared.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from affordance3d.explain.scene import Frames
from affordance3d.revisits.manifest import rotation

CHUNK_ELEMENTS = 4_000_000  # points x frames projected at once


@dataclass(frozen=True)
class Counts:
    contra: np.ndarray    # (N,) frames that saw through the point
    conf_ok: np.ndarray   # frames that confirm it with the same colour
    conf_bad: np.ndarray  # frames that confirm it with another colour


@dataclass(frozen=True)
class Status:
    contradicted: np.ndarray  # (N,) bool
    confirmed: np.ndarray     # (N,) bool, not contradicted and confirmed at least once
    colour_bad: np.ndarray    # (N,) bool, confirmed but mostly with another colour
    informative: np.ndarray   # (N,) bool, contradicted or confirmed


def see_through(xyz: np.ndarray, rgb: np.ndarray | None, frames: Frames, ev: dict) -> Counts:
    """Per point, how many frames contradict it and how many confirm it (with the same colour or not)."""
    n, n_frames = len(xyz), len(frames.world_to_cam)
    contra, ok, bad = (np.zeros(n, np.int32) for _ in range(3))
    if n == 0:
        return Counts(contra, ok, bad)
    _, h, w = frames.near.shape
    fx, fy, cx, cy = frames.K[0, 0], frames.K[1, 1], frames.K[0, 2], frames.K[1, 2]
    step = max(1, CHUNK_ELEMENTS // n)
    xyz32 = np.asarray(xyz, np.float32)
    rgb32 = None if rgb is None else np.asarray(rgb, np.float32)
    w2c = frames.world_to_cam.astype(np.float32)
    for f0 in range(0, n_frames, step):
        R, t = w2c[f0:f0 + step, :3, :3], w2c[f0:f0 + step, :3, 3]
        cam = np.einsum("fij,nj->fni", R, xyz32) + t[:, None, :]
        z = cam[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.rint(fx * cam[..., 0] / z + cx)
            v = np.rint(fy * cam[..., 1] / z + cy)
        inside = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        fi, ni = np.nonzero(inside)
        uu, vv, zz = u[fi, ni].astype(np.int64), v[fi, ni].astype(np.int64), z[fi, ni]
        near, far = frames.near[f0 + fi, vv, uu], frames.far[f0 + fi, vv, uu]
        tol = ev["tol_abs_m"] + ev["tol_rel"] * zz
        is_contra = near > zz + tol
        is_conf = ~is_contra & (far >= zz - tol)
        contra += np.bincount(ni[is_contra], minlength=n).astype(np.int32)
        if rgb is None:
            ok += np.bincount(ni[is_conf], minlength=n).astype(np.int32)
            continue
        pix = frames.rgb[f0 + fi[is_conf], vv[is_conf], uu[is_conf]].astype(np.float32)
        same = np.abs(pix - rgb32[ni[is_conf]]).mean(axis=1) <= ev["rgb_tol"]
        ok += np.bincount(ni[is_conf][same], minlength=n).astype(np.int32)
        bad += np.bincount(ni[is_conf][~same], minlength=n).astype(np.int32)
    return Counts(contra, ok, bad)


def status(counts: Counts, ev: dict) -> Status:
    conf = counts.conf_ok + counts.conf_bad
    contradicted = (counts.contra >= ev["min_contra_frames"]) & (counts.contra > conf)
    confirmed = ~contradicted & (conf > 0)
    return Status(contradicted=contradicted, confirmed=confirmed,
                  colour_bad=confirmed & (counts.conf_bad > counts.conf_ok),
                  informative=contradicted | confirmed)


def clusters(xyz: np.ndarray, radius: float) -> np.ndarray:
    """Connected components of points closer than `radius`; labels 0..k-1 (empty input: empty labels)."""
    if len(xyz) == 0:
        return np.zeros(0, np.int64)
    pairs = cKDTree(xyz).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xyz), len(xyz)))
    return connected_components(graph, directed=False)[1]


def apply(T: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    return xyz @ T[:3, :3].T + T[:3, 3]


def joint_motion(joint_type: str, axis: np.ndarray, pivot: np.ndarray, delta: float) -> np.ndarray:
    """4x4 motion of a part whose joint coordinate changes by `delta` (rad about the axis through the pivot, or m
    along the axis), with the conventions of the stage-1a records."""
    T = np.eye(4)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    if joint_type == "revolute":
        T[:3, :3] = rotation(a, delta)
        T[:3, 3] = pivot - T[:3, :3] @ pivot
    elif joint_type == "prismatic":
        T[:3, 3] = delta * a
    else:
        raise ValueError(f"unknown joint type {joint_type}")
    return T


def subsample(n: int, limit: int) -> np.ndarray:
    """At most `limit` evenly spaced indices into range(n) (deterministic)."""
    if n <= limit:
        return np.arange(n)
    return np.linspace(0, n - 1, limit).round().astype(np.int64)
