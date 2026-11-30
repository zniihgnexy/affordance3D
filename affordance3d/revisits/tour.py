"""A passive camera walk through a kitchen: free floor space, viewpoints in front of the fixtures, a route between them.

Plain numpy on 2D boxes and 3D points, so it is tested without the simulator. The route is the same in both visits
(it keeps clear of the fixtures as they are in either visit, open doors included); the second visit walks it with a
small smooth offset, as a person repeating a walk would.

1. Free space: floor boxes minus obstacle boxes grown by a clearance, on a grid; the largest connected piece.
2. Look targets: points of interest (door and drawer centres, counter tops) split by height band and clustered.
3. One viewpoint per cluster: a free cell at the preferred stand-off with a clear line of sight (callback).
4. Viewpoints ordered by angle around the free space; consecutive ones joined by grid shortest paths.
5. The walk: at each viewpoint a short pan, between them the route; resampled by length to a fixed frame count.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from affordance3d.mem.render import look_at

UP = np.array([0.0, 0.0, 1.0])
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
LOS_CANDIDATES = 60  # free cells tried per viewpoint, best stand-off first


class TourError(Exception):
    """No walk fits this kitchen; the generator tries another scene."""


@dataclass(frozen=True)
class Grid:
    origin: np.ndarray  # world xy of the centre of cell (0, 0)
    cell: float
    shape: tuple[int, int]  # (nx, ny)

    def centre(self, ij: np.ndarray) -> np.ndarray:
        return self.origin + np.asarray(ij, dtype=float) * self.cell

    def index(self, xy: np.ndarray) -> np.ndarray:
        return np.round((np.asarray(xy, dtype=float) - self.origin) / self.cell).astype(int)


@dataclass(frozen=True)
class Viewpoint:
    eye: np.ndarray  # (3,)
    target: np.ndarray  # (3,)
    cell: tuple[int, int]


def _paint(mask: np.ndarray, grid: Grid, boxes: np.ndarray, pad: float) -> None:
    for xmin, ymin, xmax, ymax in np.asarray(boxes, dtype=float).reshape(-1, 4):
        lo = np.ceil((np.array([xmin - pad, ymin - pad]) - grid.origin) / grid.cell).astype(int)
        hi = np.floor((np.array([xmax + pad, ymax + pad]) - grid.origin) / grid.cell).astype(int)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, np.array(grid.shape) - 1)
        if (hi >= lo).all():
            mask[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1] = True


def free_space(floor: np.ndarray, obstacles: np.ndarray, cell: float, clearance: float) -> tuple[Grid, np.ndarray]:
    """Grid cells on the floor, at least `clearance` from every obstacle box; only the largest connected piece."""
    floor = np.asarray(floor, dtype=float).reshape(-1, 4)
    lo, hi = floor[:, :2].min(axis=0), floor[:, 2:].max(axis=0)
    shape = tuple(int(n) for n in np.floor((hi - lo) / cell).astype(int) + 1)
    grid = Grid(lo, cell, shape)
    on_floor, blocked = np.zeros(shape, bool), np.zeros(shape, bool)
    _paint(on_floor, grid, floor, 0.0)
    _paint(blocked, grid, obstacles, clearance)
    free = on_floor & ~blocked
    labels, count = ndimage.label(free)
    if count == 0:
        return grid, free
    sizes = ndimage.sum(free, labels, index=range(1, count + 1))
    return grid, labels == 1 + int(np.argmax(sizes))


def cluster_targets(points: np.ndarray, bands: list[float], radius: float) -> list[np.ndarray]:
    """Group points of interest: first by height band, then greedily within `radius` in the floor plane."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    band = np.searchsorted(np.asarray(bands, dtype=float), points[:, 2])
    order = np.lexsort((points[:, 1], points[:, 0], band))
    remaining = list(order)
    clusters = []
    while remaining:
        seed = points[remaining[0]]
        members = [i for i in remaining if band[i] == band[remaining[0]]
                   and np.linalg.norm(points[i, :2] - seed[:2]) <= radius]
        clusters.append(points[members])
        remaining = [i for i in remaining if i not in members]
    return clusters


def choose_viewpoint(grid: Grid, free: np.ndarray, target: np.ndarray, height: float, standoff: tuple[float, float],
                     visible: Callable[[np.ndarray, np.ndarray], bool]) -> Viewpoint | None:
    """The free cell whose distance to the target is nearest the middle of `standoff`, with a clear line of sight."""
    cells = np.argwhere(free)
    if len(cells) == 0:
        return None
    distance = np.linalg.norm(grid.centre(cells) - target[:2], axis=1)
    keep = (distance >= standoff[0]) & (distance <= standoff[1])
    cells, distance = cells[keep], distance[keep]
    clearance = ndimage.distance_transform_edt(free)[cells[:, 0], cells[:, 1]] if len(cells) else np.zeros(0)
    order = np.lexsort((-clearance, np.abs(distance - np.mean(standoff))))
    for i in order[:LOS_CANDIDATES]:
        eye = np.append(grid.centre(cells[i]), height)
        if visible(eye, target):
            return Viewpoint(eye, np.asarray(target, dtype=float), (int(cells[i][0]), int(cells[i][1])))
    return None


def route(free: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    """Shortest 8-connected path of free cells (breadth first; diagonal steps may not cut blocked corners)."""
    previous = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            break
        for di, dj in NEIGHBOURS:
            nxt = (cell[0] + di, cell[1] + dj)
            if nxt in previous or not (0 <= nxt[0] < free.shape[0] and 0 <= nxt[1] < free.shape[1]):
                continue
            if not free[nxt] or not (free[cell[0] + di, cell[1]] and free[cell[0], cell[1] + dj]):
                continue
            previous[nxt] = cell
            queue.append(nxt)
    if goal not in previous:
        return []
    path, cell = [], goal
    while cell is not None:
        path.append(cell)
        cell = previous[cell]
    return path[::-1]


def order_viewpoints(viewpoints: list[Viewpoint], centre: np.ndarray) -> list[Viewpoint]:
    """Around the free space by angle, so the walk goes round the room once."""
    angles = [np.arctan2(v.eye[1] - centre[1], v.eye[0] - centre[0]) for v in viewpoints]
    return [viewpoints[i] for i in np.lexsort(([v.target[2] for v in viewpoints], angles))]


def _rotate_z(vector: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1], vector[2]])


def _legs(grid: Grid, free: np.ndarray, viewpoints: list[Viewpoint], height: float, dwell: float,
          pan: float) -> list[tuple[float, Callable[[float], tuple[np.ndarray, np.ndarray]]]]:
    """(length, t -> (eye, target)) pieces: a pan at every viewpoint, a walk along the route between them."""
    legs = []

    def pan_leg(v: Viewpoint):
        return dwell, lambda t: (v.eye, v.eye + _rotate_z(v.target - v.eye, (2 * t - 1) * pan))

    for k, v in enumerate(viewpoints):
        legs.append(pan_leg(v))
        if k + 1 == len(viewpoints):
            break
        nxt = viewpoints[k + 1]
        cells = route(free, v.cell, nxt.cell)
        if len(cells) < 2:
            continue
        xy = grid.centre(np.array(cells))
        xy[0], xy[-1] = v.eye[:2], nxt.eye[:2]
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        along = np.concatenate([[0.0], np.cumsum(steps)])
        start_target = v.eye + _rotate_z(v.target - v.eye, pan)
        end_target = nxt.eye + _rotate_z(nxt.target - nxt.eye, -pan)

        def walk(t, xy=xy, along=along, a=start_target, b=end_target):
            s = t * along[-1]
            eye = np.array([np.interp(s, along, xy[:, 0]), np.interp(s, along, xy[:, 1]), height])
            w = t * t * (3 - 2 * t)
            return eye, (1 - w) * a + w * b

        legs.append((float(along[-1]), walk))
    return legs


def sample_walk(legs: list, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Eyes and targets (n_frames, 3) evenly spaced along the summed leg lengths."""
    lengths = np.array([length for length, _ in legs])
    ends = np.cumsum(lengths)
    eyes, targets = [], []
    for s in np.linspace(0.0, ends[-1], n_frames):
        k = min(int(np.searchsorted(ends, s, side="left")), len(legs) - 1)
        start = ends[k] - lengths[k]
        t = 0.0 if lengths[k] <= 0 else float(np.clip((s - start) / lengths[k], 0.0, 1.0))
        eye, target = legs[k][1](t)
        eyes.append(eye)
        targets.append(target)
    return np.array(eyes), np.array(targets)


def plan_walk(floor: np.ndarray, obstacles: np.ndarray, points: np.ndarray, cfg: dict,
              visible: Callable[[np.ndarray, np.ndarray], bool]) -> dict:
    """The walk of a kitchen. `cfg` is the config's `camera` section. Returns eyes, targets and the viewpoints."""
    grid, free = free_space(floor, obstacles, cfg["grid_m"], cfg["clearance_m"])
    if not free.any():
        raise TourError("no free floor space for the camera")
    viewpoints, clusters = [], cluster_targets(points, cfg["look_bands_m"], cfg["cluster_radius_m"])
    for members in clusters:
        v = choose_viewpoint(grid, free, members.mean(axis=0), cfg["height_m"], tuple(cfg["standoff_m"]), visible)
        if v is not None:
            viewpoints.append(v)
    if not viewpoints:
        raise TourError("no viewpoint sees any point of interest")
    centre = grid.centre(np.argwhere(free).mean(axis=0))
    viewpoints = order_viewpoints(viewpoints, centre)
    legs = _legs(grid, free, viewpoints, cfg["height_m"], cfg["dwell_m"], np.deg2rad(cfg["pan_deg"]))
    eyes, targets = sample_walk(legs, cfg["frames_per_visit"])
    return {"eyes": eyes, "targets": targets, "viewpoints": viewpoints, "clusters": len(clusters),
            "free_cells": int(free.sum())}


def smooth_offsets(rng: np.random.Generator, n_frames: int, amplitude: float) -> np.ndarray:
    """(n_frames, 3) offsets: one slow sine per axis with random phase and 1 to 3 cycles per walk; z at half size."""
    t = np.linspace(0.0, 1.0, n_frames)[:, None]
    cycles = rng.integers(1, 4, size=3)
    phase = rng.uniform(0.0, 2 * np.pi, size=3)
    return amplitude * np.array([1.0, 1.0, 0.5]) * np.sin(2 * np.pi * cycles * t + phase)


def camera_poses(eyes: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """(N, 4, 4) camera-to-world poses, OpenCV axes, no roll."""
    return np.stack([look_at(e, t, UP) for e, t in zip(eyes, targets)])


def intrinsics(width: int, height: int, fovy_deg: float) -> np.ndarray:
    """Pinhole K of a renderer with vertical field of view `fovy_deg` and square pixels (pixel centres at integers)."""
    f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2)
    return np.array([[f, 0.0, (width - 1) / 2], [0.0, f, (height - 1) / 2], [0.0, 0.0, 1.0]])
