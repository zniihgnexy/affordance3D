"""The residual between the two visits, computed once per pair and shared by the ladder and every baseline.

    vanished  memory points (visit 1) that visit 2 sees through
    appeared  visit-2 points that visit 1 saw through; clusters smaller than the noise line are dropped here (L0)
    per unit  observed area (memory points visit 2 could check), vanished area, area confirmed in another colour

A method's output (Result) is a label per memory unit, a code per visit-2 point (what claimed it: added, part
state, moved) and the clusters it reported as added.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from affordance3d.explain.evidence import Status, clusters, see_through, status
from affordance3d.explain.scene import OBJECT, Pair, unit_index

# unit labels a method can give
UNCHANGED, UNOBSERVED, CARRIED = "unchanged", "unobserved", "carried"
PART_STATE, MOVED, REMOVED, MODIFIED = "part_state", "moved", "removed", "modified"
# what claimed a visit-2 point
CODE_NONE, CODE_ADDED, CODE_PART, CODE_MOVED = 0, 1, 2, 3


@dataclass(frozen=True)
class UnitStats:
    observed: float  # m^2 of the unit's memory points that visit 2 contradicts or confirms
    vanished: float  # m^2 contradicted
    recoloured: float  # m^2 confirmed but in another colour


@dataclass(frozen=True)
class Residual:
    voxel_area: float
    mem: Status
    obs: Status
    mem_uid: np.ndarray   # memory point -> uid, -1 for background
    obs_uid: np.ndarray   # visit-2 point -> uid by truth (upper-bound row and scoring only)
    appeared: np.ndarray  # bool over visit-2 points, noise clusters removed
    stats: dict           # uid -> UnitStats
    in_memory: frozenset  # uids the memory holds (all parts; objects present in visit 1)


@dataclass
class Result:
    units: dict                      # uid -> {"label": ..., "via": ..., "delta": ..., ...}
    obs_code: np.ndarray             # int8 per visit-2 point
    added: list = field(default_factory=list)  # index arrays (visit-2 points) of the clusters reported as added


def noise_line(cfg: dict) -> tuple[float, float]:
    return cfg["noise_line"]["area_m2"], cfg["noise_line"]["fraction"]


def big_clusters(xyz: np.ndarray, idx: np.ndarray, radius: float, min_area: float, voxel_area: float) -> list:
    """Index arrays (into the full cloud) of the connected clusters of points `idx` with at least `min_area`."""
    if len(idx) == 0:
        return []
    labels = clusters(xyz[idx], radius)
    groups = [idx[labels == k] for k in range(labels.max() + 1)]
    return [g for g in groups if len(g) * voxel_area >= min_area]


def prepare(pair: Pair, cfg: dict) -> Residual:
    ev = cfg["evidence"]
    voxel_area = cfg["input"]["voxel_m"] ** 2
    mem = status(see_through(pair.memory.xyz, pair.memory.rgb, pair.visits[1], ev), ev)
    obs = status(see_through(pair.observed.xyz, pair.observed.rgb, pair.visits[0], ev), ev)
    mem_uid = unit_index(pair.memory.label, pair.unit_of_id)
    obs_uid = unit_index(pair.observed.label, pair.unit_of_id)
    area, _ = noise_line(cfg)
    kept = big_clusters(pair.observed.xyz, np.flatnonzero(obs.contradicted), cfg["ladder"]["cluster_radius_m"], area,
                        voxel_area)
    appeared = np.zeros(len(pair.observed.xyz), bool)
    for group in kept:
        appeared[group] = True
    stats = {}
    for unit in pair.units:
        own = mem_uid == unit.uid
        stats[unit.uid] = UnitStats(observed=voxel_area * float(np.sum(own & mem.informative)),
                                    vanished=voxel_area * float(np.sum(own & mem.contradicted)),
                                    recoloured=voxel_area * float(np.sum(own & mem.colour_bad)))
    in_memory = frozenset(u.uid for u in pair.units if u.kind != OBJECT or u.pose[0] is not None)
    return Residual(voxel_area=voxel_area, mem=mem, obs=obs, mem_uid=mem_uid, obs_uid=obs_uid, appeared=appeared,
                    stats=stats, in_memory=in_memory)


def above_noise(area: float, observed: float, cfg: dict) -> bool:
    """A unit's vanished (or changed) area counts as a residual only above the noise line: both the area and its
    share of what visit 2 could check."""
    min_area, min_fraction = noise_line(cfg)
    return area >= min_area and area >= min_fraction * observed


def removable(stats: UnitStats, cfg: dict) -> bool:
    """L3 removal (and every baseline's deletion): enough vanished, and most of what visit 2 could check."""
    return stats.vanished >= cfg["noise_line"]["area_m2"] and stats.vanished >= cfg["ladder"]["remove_fraction"] * \
        stats.observed


def unobserved(stats: UnitStats, cfg: dict) -> bool:
    return stats.observed < cfg["noise_line"]["area_m2"]


def report_added(pair: Pair, res: Residual, available: np.ndarray, cfg: dict, obs_code: np.ndarray,
                 by_truth: bool = False) -> list:
    """Every cluster of the still unexplained appeared points above the noise line becomes an addition. With
    `by_truth` (upper-bound row) the points are first grouped by their true unit."""
    radius, area = cfg["ladder"]["cluster_radius_m"], cfg["noise_line"]["area_m2"]
    idx = np.flatnonzero(available)
    groups = []
    if by_truth:
        for uid in np.unique(res.obs_uid[idx]):
            members = idx[res.obs_uid[idx] == uid]
            groups += [members] if uid >= 0 else big_clusters(pair.observed.xyz, members, radius, 0.0, res.voxel_area)
        groups = [g for g in groups if len(g) * res.voxel_area >= area]
    else:
        groups = big_clusters(pair.observed.xyz, idx, radius, area, res.voxel_area)
    for g in groups:
        obs_code[g] = CODE_ADDED
    return groups
