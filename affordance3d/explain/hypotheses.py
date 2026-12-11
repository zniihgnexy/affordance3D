"""Scoring a rigid explanation of a change, and finding the best one of a given kind.

An explanation moves a memory entity by a rigid motion T (a part along its axis: 1 degree of freedom; anything as a
rigid body: 6). It is tested in both directions with the shared see-through test:
    forward   the entity's memory points moved by T, against visit 2: where visit 2 sees through them (or sees
              another colour there), the explanation is contradicted; where visit 2 confirms them, it is supported
    backward  the appeared points it claims to explain, moved back by T^-1, against visit 1: they should land on
              the entity as visit 1 saw it (supported), or where visit 1 saw nothing (neutral)
u = contradicted area, s = supporting area (m^2, both directions). The search keeps the motion with the lowest u - s;
the selection rule (ladder.choose) then weighs u relative to the residual it was asked to explain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from affordance3d.explain.evidence import apply, joint_motion, see_through, status, subsample
from affordance3d.explain.scene import Frames, Unit


@dataclass(frozen=True)
class Points:
    xyz: np.ndarray
    rgb: np.ndarray
    weight: float  # surface area each point stands for (m^2)


@dataclass(frozen=True)
class Score:
    u: float  # contradicted area
    s: float  # supporting area

    @property
    def objective(self) -> float:
        return self.u - self.s


def points(xyz: np.ndarray, rgb: np.ndarray, limit: int, voxel_area: float) -> Points:
    """At most `limit` of the given points, each weighted so the set keeps its total area."""
    keep = subsample(len(xyz), limit)
    weight = voxel_area * len(xyz) / max(len(keep), 1)
    return Points(xyz=xyz[keep], rgb=rgb[keep], weight=weight)


def score_rigid(T: np.ndarray, X: Points, C: Points, v1: Frames, v2: Frames, ev: dict) -> Score:
    fwd = status(see_through(apply(T, X.xyz), X.rgb, v2, ev), ev)
    bwd = status(see_through(apply(np.linalg.inv(T), C.xyz), C.rgb, v1, ev), ev)
    u = X.weight * np.sum(fwd.contradicted | fwd.colour_bad) + C.weight * np.sum(bwd.contradicted | bwd.colour_bad)
    s = X.weight * np.sum(fwd.confirmed & ~fwd.colour_bad) + C.weight * np.sum(bwd.confirmed & ~bwd.colour_bad)
    return Score(u=float(u), s=float(s))


def claims(T: np.ndarray, xyz: np.ndarray, rgb: np.ndarray, v1: Frames, ev: dict) -> np.ndarray:
    """Which appeared points an accepted motion takes as its own: those not contradicted once moved back."""
    back = status(see_through(apply(np.linalg.inv(T), xyz), rgb, v1, ev), ev)
    return ~(back.contradicted | back.colour_bad)


def _grid(lo: float, hi: float, step: float, extra: float) -> np.ndarray:
    return np.unique(np.clip(np.r_[np.arange(lo, hi, step), hi, extra], lo, hi))


def search_axis(unit: Unit, X: Points, C: Points, v1: Frames, v2: Frames, cfg: dict) -> tuple[float, Score]:
    """L1: theta over the part's range on a coarse grid, then a fine grid around the best; returns (theta, score)."""
    search = cfg["ladder"]["theta_search"]
    if unit.joint_type == "revolute":
        coarse, fine = np.deg2rad(search["revolute_coarse_deg"]), np.deg2rad(search["revolute_fine_deg"])
    else:
        coarse, fine = search["prismatic_coarse_m"], search["prismatic_fine_m"]
    lo, hi = unit.range
    ev = cfg["evidence"]

    def best_of(thetas: np.ndarray) -> tuple[float, Score]:
        scored = [(t, score_rigid(joint_motion(unit.joint_type, unit.axis, unit.pivot, t - unit.theta0), X, C, v1,
                                  v2, ev)) for t in thetas]
        return min(scored, key=lambda ts: (ts[1].objective, abs(ts[0] - unit.theta0)))

    theta, _ = best_of(_grid(lo, hi, coarse, unit.theta0))
    return best_of(_grid(max(lo, theta - coarse), min(hi, theta + coarse), fine, theta))


def swept_tree(unit: Unit, xyz: np.ndarray, cfg: dict) -> cKDTree:
    """The places a part's points can occupy over its whole range (sampled), for finding appeared points near it."""
    sweep = cfg["ladder"]["sweep"]
    lo, hi = unit.range
    step = np.deg2rad(sweep["revolute_step_deg"]) if unit.joint_type == "revolute" else sweep["prismatic_step_m"]
    thetas = _grid(lo, hi, step, unit.theta0)
    samples = [apply(joint_motion(unit.joint_type, unit.axis, unit.pivot, t - unit.theta0), xyz) for t in thetas]
    return cKDTree(np.concatenate(samples))


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rigid 4x4 motion that best maps points a onto points b (least squares)."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    T = np.eye(4)
    T[:3, :3] = Vt.T @ D @ U.T
    T[:3, 3] = cb - T[:3, :3] @ ca
    return T


def icp(src: np.ndarray, dst: np.ndarray, init: np.ndarray, icp_cfg: dict) -> np.ndarray:
    """Point-to-point ICP with a shrinking match distance (iterations split evenly over the schedule)."""
    tree = cKDTree(dst)
    T = init.copy()
    schedule = icp_cfg["max_dist_m"]
    per_stage = max(1, icp_cfg["iterations"] // len(schedule))
    for dmax in schedule:
        for _ in range(per_stage):
            moved = apply(T, src)
            dist, j = tree.query(moved, distance_upper_bound=dmax)
            keep = np.isfinite(dist)
            if keep.sum() < 3:
                return T
            T = kabsch(moved[keep], dst[j[keep]]) @ T
    return T


def yaw_inits(X: Points, C: Points, yaws_deg: list[float]) -> list[np.ndarray]:
    """Start poses for registering X onto C: centroids aligned, turned about the vertical (world z) axis."""
    inits = []
    cx, cc = X.xyz.mean(axis=0), C.xyz.mean(axis=0)
    for yaw in np.deg2rad(yaws_deg):
        T = np.eye(4)
        T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
        T[:3, 3] = cc - T[:3, :3] @ cx
        inits.append(T)
    return inits


def register(X: Points, C: Points, inits: list[np.ndarray], v1: Frames, v2: Frames,
             cfg: dict) -> tuple[np.ndarray, Score]:
    """L2: ICP from every start pose; the result with the lowest u - s."""
    results = []
    for init in inits:
        T = icp(X.xyz, C.xyz, init, cfg["ladder"]["icp"])
        results.append((T, score_rigid(T, X, C, v1, v2, cfg["evidence"])))
    return min(results, key=lambda ts: ts[1].objective)


def motion_size(T: np.ndarray, xyz: np.ndarray) -> float:
    """Largest displacement (m) of the given points under T."""
    return float(np.linalg.norm(apply(T, xyz) - xyz, axis=1).max(initial=0.0))
