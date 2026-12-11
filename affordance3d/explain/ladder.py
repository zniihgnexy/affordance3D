"""The explanation ladder (ground-truth parts and axes) and its selection rule.

For the residual of a pair (residual.prepare):
    L0  appeared clusters and unit residuals below the noise line count as no change
    L1  every part with residual (vanished points, or appeared points where the part can swing or slide): search
        theta along its ground-truth axis within its range; a part's children move with it
    L2  the same residual as one rigid 6-DoF motion; and every object that has gone from its old place, registered
        onto each cluster of the appeared points that are left
        each candidate costs  u / r + lambda * dof  (u: contradicted area, r: the residual it was asked to explain,
        dof 1 for L1, 6 for L2, 12 for L3); L3 (addition or removal) is always available at u = 0, so a motion is
        kept only when it explains well enough; the lowest cost wins, ties go to fewer degrees of freedom
    vis units visit 2 could not check (out of view, behind an open door) keep their memory: unobserved
    L3  units mostly gone become removals; appeared points nobody explained become additions
An accepted motion takes the appeared points that are not contradicted once moved back, including points newly
exposed inside its swept volume (the inside of a drawer that came out).

The upper-bound row (`oracle=True`) is the same ladder with ground-truth registration: appeared points are grouped
by their true unit, a part's candidates are the appeared points of its own subtree, and an object's L2 candidate is
its own appeared points under its true motion. It is marked in every table and never counted as a method result.
"""

from __future__ import annotations

import numpy as np

from affordance3d.explain import hypotheses as H
from affordance3d.explain.evidence import joint_motion
from affordance3d.explain.residual import (
    CARRIED,
    CODE_MOVED,
    CODE_NONE,
    CODE_PART,
    MOVED,
    PART_STATE,
    REMOVED,
    UNCHANGED,
    UNOBSERVED,
    Residual,
    Result,
    above_noise,
    big_clusters,
    removable,
    report_added,
    unobserved,
)
from affordance3d.explain.scene import OBJECT, PART, Pair, Unit

LEVELS = ("L1", "L2", "L3")


def choose(u_rel: dict, lam: float, dof: dict) -> str:
    """The selection rule. `u_rel` maps an explanation level to its unexplained residual share (None: not
    available or not valid); L3 is always available at 0. Lowest u_rel + lam * dof wins; ties go to fewer dof."""
    options = {k: v for k, v in u_rel.items() if v is not None}
    options.setdefault("L3", 0.0)
    return min(options, key=lambda k: (options[k] + lam * dof[k], dof[k]))


def _depth(unit: Unit, by_uid: dict) -> int:
    depth, above = 0, unit.parent
    while above is not None:
        depth, above = depth + 1, by_uid[above].parent
    return depth


def subtree(unit: Unit, units: tuple) -> set:
    """uids of a part and every part that hangs on it."""
    by_uid = {u.uid: u for u in units}
    out = {unit.uid}
    for u in units:
        above = u.parent
        while above is not None:
            if above == unit.uid:
                out.add(u.uid)
                break
            above = by_uid[above].parent
    return out


def _valid(score: H.Score, r: float, cfg: dict) -> bool:
    return score.s >= max(cfg["noise_line"]["area_m2"], cfg["ladder"]["support_fraction"] * r)


def _min_delta(unit: Unit, cfg: dict) -> float:
    m = cfg["ladder"]["min_delta"]
    return np.deg2rad(m["revolute_deg"]) if unit.joint_type == "revolute" else m["prismatic_m"]


def _part_step(pair: Pair, res: Residual, unit: Unit, available: np.ndarray, cfg: dict, oracle: bool) -> dict | None:
    """L1 against L2 against L3 for one part; None when the part shows no residual above the noise line."""
    lad, va = cfg["ladder"], res.voxel_area
    members = subtree(unit, pair.units)
    own = np.isin(res.mem_uid, list(members))
    if not own.any():
        return None
    vanished = va * float(np.sum(own & res.mem.contradicted))
    observed = va * float(np.sum(own & res.mem.informative))
    X = H.points(pair.memory.xyz[own], pair.memory.rgb[own], lad["max_points"], va)
    cand = np.flatnonzero(available)
    if oracle:
        cand = cand[np.isin(res.obs_uid[cand], list(members))]
    elif len(cand):
        dist, _ = H.swept_tree(unit, X.xyz, cfg).query(pair.observed.xyz[cand], distance_upper_bound=lad["sweep"]
                                                       ["radius_m"])
        cand = cand[np.isfinite(dist)]
    c_area = va * len(cand)
    if not (above_noise(vanished, observed, cfg) or c_area >= cfg["noise_line"]["area_m2"]):
        return None
    r = vanished + c_area
    C = H.points(pair.observed.xyz[cand], pair.observed.rgb[cand], lad["max_points"], va)
    v1, v2 = pair.visits
    theta, s1 = H.search_axis(unit, X, C, v1, v2, cfg)
    delta = theta - unit.theta0
    T1 = joint_motion(unit.joint_type, unit.axis, unit.pivot, delta)
    u1 = s1.u / r if abs(delta) >= _min_delta(unit, cfg) and _valid(s1, r, cfg) else None
    u2, T2 = None, None
    if len(cand):
        T2, s2 = H.register(X, C, [np.eye(4), T1], v1, v2, cfg)
        if H.motion_size(T2, X.xyz) >= lad["min_delta"]["prismatic_m"] and _valid(s2, r, cfg):
            u2 = s2.u / r
    level = choose({"L1": u1, "L2": u2}, lad["lambda"], lad["dof"])
    record = {"r": r, "u_rel": {"L1": u1, "L2": u2}, "theta": theta, "level": level}
    if level == "L3":
        return record
    T = T1 if level == "L1" else T2
    taken = cand[H.claims(T, pair.observed.xyz[cand], pair.observed.rgb[cand], v1, cfg["evidence"])]
    return {**record, "T": T, "taken": taken, "members": members, "delta": delta if level == "L1" else None}


def _object_candidates(pair: Pair, res: Residual, labels: dict, available: np.ndarray, cfg: dict,
                       oracle: bool) -> list:
    """(cost, uid, cluster index array, T, u_rel) for every gone object against every cluster that is left."""
    lad, va = cfg["ladder"], res.voxel_area
    gone = [u for u in pair.units if u.kind == OBJECT and u.uid in res.in_memory and u.uid not in labels
            and removable(res.stats[u.uid], cfg)]
    idx = np.flatnonzero(available)
    if oracle:
        groups = [idx[res.obs_uid[idx] == u.uid] for u in gone]
        groups = [g for g in groups if len(g) * va >= cfg["noise_line"]["area_m2"]]
    else:
        groups = big_clusters(pair.observed.xyz, idx, lad["cluster_radius_m"], cfg["noise_line"]["area_m2"], va)
    v1, v2 = pair.visits
    out = []
    for unit in gone:
        own = res.mem_uid == unit.uid
        X = H.points(pair.memory.xyz[own], pair.memory.rgb[own], lad["max_points"], va)
        for group in groups:
            ratio = (len(group) * va) / max(res.stats[unit.uid].vanished, va)
            if oracle and not np.all(res.obs_uid[group] == unit.uid):
                continue
            if not oracle and not 1.0 / lad["pair_size_ratio"] <= ratio <= lad["pair_size_ratio"]:
                continue
            C = H.points(pair.observed.xyz[group], pair.observed.rgb[group], lad["max_points"], va)
            if oracle:
                T = unit.pose[1] @ np.linalg.inv(unit.pose[0])
                score = H.score_rigid(T, X, C, v1, v2, cfg["evidence"])
            else:
                T, score = H.register(X, C, H.yaw_inits(X, C, lad["icp"]["yaw_inits_deg"]), v1, v2, cfg)
            r = res.stats[unit.uid].vanished + len(group) * va
            u2 = score.u / r if _valid(score, r, cfg) else None
            if choose({"L2": u2}, lad["lambda"], lad["dof"]) == "L2":
                out.append((u2 + lad["lambda"] * lad["dof"]["L2"], unit.uid, group, T, u2))
    return sorted(out, key=lambda c: (c[0], c[1]))


def explain(pair: Pair, res: Residual, cfg: dict, oracle: bool = False) -> Result:
    available = res.appeared.copy()
    obs_code = np.full(len(available), CODE_NONE, np.int8)
    decided, pending = {}, {}
    by_uid = {u.uid: u for u in pair.units}
    parts = sorted((u for u in pair.units if u.kind == PART), key=lambda u: (_depth(u, by_uid), u.uid))
    for unit in parts:
        if unit.parent is not None and decided.get(unit.parent, {}).get("label") in (PART_STATE, MOVED, CARRIED):
            decided[unit.uid] = {"label": CARRIED, "via": "parent"}
            continue
        step = _part_step(pair, res, unit, available, cfg, oracle)
        if step is None:
            continue
        if step["level"] == "L3":
            pending[unit.uid] = {"u_rel": step["u_rel"], "theta": step["theta"]}
            continue
        available[step["taken"]] = False
        obs_code[step["taken"]] = CODE_PART if step["level"] == "L1" else CODE_MOVED
        decided[unit.uid] = {"label": PART_STATE if step["level"] == "L1" else MOVED, "via": step["level"],
                             "delta": step["delta"], "u_rel": step["u_rel"], "T": step["T"].tolist()}
    used = set()
    for _, uid, group, T, u2 in _object_candidates(pair, res, decided, available, cfg, oracle):
        if uid in used:
            continue
        group = group[available[group]]
        taken = group if oracle else group[H.claims(T, pair.observed.xyz[group], pair.observed.rgb[group],
                                                    pair.visits[0], cfg["evidence"])]
        if len(taken) == 0:
            continue
        used.add(uid)
        available[taken] = False
        obs_code[taken] = CODE_MOVED
        decided[uid] = {"label": MOVED, "via": "L2", "u_rel": {"L2": u2}, "T": T.tolist()}
    for uid in sorted(res.in_memory - set(decided)):
        stats = res.stats[uid]
        extra = {"u_rel": pending[uid]["u_rel"]} if uid in pending else {}
        if unobserved(stats, cfg):
            decided[uid] = {"label": UNOBSERVED, "via": "visibility"}
        elif removable(stats, cfg):
            decided[uid] = {"label": REMOVED, "via": "L3", **extra}
        else:
            decided[uid] = {"label": UNCHANGED, "via": "L0" if uid not in pending else "L3-kept", **extra}
    added = report_added(pair, res, available, cfg, obs_code, by_truth=oracle)
    return Result(units=decided, obs_code=obs_code, added=added)
