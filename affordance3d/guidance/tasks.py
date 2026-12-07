"""Ground-truth RESTORE tasks from one stage-1a pair (meta.json alone): "put the scene back the way it was at visit 1".

The user stands in the scene as it is at visit 2. Per change (meta["changes"]):
  articulation  articulate the part from theta at visit 2 back to theta at visit 1 (delta = theta_1 - theta_2), with
                the axis and pivot of visit 2 and a contact REGION in its visit-2 pose
  rigid_move    move_object from its visit-2 position back to its visit-1 position
  addition      take_away at its visit-2 position
  removal       missing, last seen at its visit-1 position (cannot be restored)

One task per pair with every change (in meta order; restore order is not constrained), and one task per change.

Contact regions come from the parts' world-aligned boxes (aabb_world) and are only as good as those boxes:
  prismatic  the face of the visit-2 box whose outward normal is the opening direction (open_side sign * axis), a
             rectangle. The opening direction must lie within `box_alignment_deg` of a world axis.
  revolute   the panel slab: the box of the visit in which the part is closest to closed (a turned panel's
             world-aligned box is not the panel), within `closed_tolerance.revolute_rad` of closed, else unavailable.
             Panel frame: u along the hinge axis, w from the hinge towards the box centre (each snapped to the
             nearest world axis, as the box is world-aligned), n = u x w. Kept: points
             whose distance from the hinge, measured along w, is at least `hinge_min_fraction` of the panel width
             (the box's extent along w). The slab is then turned to its visit-2 pose (report.ar_demo_scene.move_points).
             Hinge axis and w must lie within `box_alignment_deg` of world axes.
The canonical contact point is the region's centre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance3d.guidance.primitives import (REGION_OK, RESTORE, Articulate, ContactRegion, Missing, MoveObject, Step,
                                              TakeAway, Task, vec3)
from affordance3d.revisits.manifest import carried
from affordance3d.revisits.plan import PRISMATIC, REVOLUTE, open_side
from report.ar_demo_scene import move_points

NOW, BEFORE = 1, 0  # visit indices: the user acts in visit 2's scene to restore visit 1's


@dataclass(frozen=True)
class ContactConfig:
    hinge_min_fraction: float
    closed_tol_rad: float
    closed_tol_m: float
    box_alignment_deg: float
    eps_m: float

    def closed_tol(self, joint_type: str) -> float:
        return self.closed_tol_rad if joint_type == REVOLUTE else self.closed_tol_m


def contact_config(section: dict) -> ContactConfig:
    """From the config's `contact` section."""
    tol = section["closed_tolerance"]
    cfg = ContactConfig(float(section["hinge_min_fraction"]), float(tol["revolute_rad"]), float(tol["prismatic_m"]),
                        float(section["box_alignment_deg"]), float(section["eps_m"]))
    if not 0.0 <= cfg.hinge_min_fraction < 1.0:
        raise ValueError(f"hinge_min_fraction {cfg.hinge_min_fraction} must be in [0, 1)")
    return cfg


def _unit(v: object) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    return a / np.linalg.norm(a)


def _aligned(direction: np.ndarray, cfg: ContactConfig) -> bool:
    """Within box_alignment_deg of a world axis."""
    return float(np.abs(direction).max()) >= np.cos(np.radians(cfg.box_alignment_deg))


def _snap(direction: np.ndarray) -> np.ndarray:
    """The signed world axis nearest `direction`."""
    k = int(np.argmax(np.abs(direction)))
    return np.sign(direction[k]) * np.eye(3)[k]


def _corners(aabb: list) -> np.ndarray:
    lo, hi = np.asarray(aabb[0], dtype=float), np.asarray(aabb[1], dtype=float)
    return np.array([[(hi if i >> k & 1 else lo)[k] for k in range(3)] for i in range(8)])


def _region(centre: np.ndarray, axes: np.ndarray, half: np.ndarray, shape: str) -> ContactRegion:
    return ContactRegion(vec3(centre, "centre"), tuple(vec3(a, "axis") for a in axes),  # type: ignore[arg-type]
                         vec3(half, "half"), shape)


def is_closed(part: dict, theta: float, cfg: ContactConfig) -> bool:
    return abs(theta - part["theta_closed"]) <= cfg.closed_tol(part["joint_type"])


def prismatic_front(part: dict, cfg: ContactConfig) -> tuple[ContactRegion | None, str]:
    """The front face of the visit-2 box (see the module docstring), or (None, reason)."""
    v = part["visits"][NOW]
    sign, _ = open_side(*part["range"])
    opening = sign * _unit(v["axis_world"])
    if not _aligned(opening, cfg):
        return None, f"opening direction {np.round(opening, 3).tolist()} not within {cfg.box_alignment_deg} deg of a world axis"
    k = int(np.argmax(np.abs(opening)))
    lo, hi = np.asarray(v["aabb_world"][0], dtype=float), np.asarray(v["aabb_world"][1], dtype=float)
    centre = (lo + hi) / 2
    centre[k] = hi[k] if opening[k] > 0 else lo[k]
    i, j = [d for d in range(3) if d != k]
    eye = np.eye(3)
    normal = eye[k] * np.sign(opening[k])
    half = np.array([(hi[i] - lo[i]) / 2, (hi[j] - lo[j]) / 2, 0.0])
    return _region(centre, np.stack([eye[i], eye[j], normal]), half, "face"), REGION_OK


def closest_closed_visit(part: dict) -> int:
    """The visit (0 or 1) whose theta is nearer the closed value (visit 2 on a tie)."""
    gaps = [abs(v["theta"] - part["theta_closed"]) for v in part["visits"]]
    return BEFORE if gaps[BEFORE] < gaps[NOW] else NOW


def revolute_panel(part: dict, cfg: ContactConfig) -> tuple[ContactRegion | None, str]:
    """The panel slab away from the hinge, in its visit-2 pose (see the module docstring), or (None, reason)."""
    b = closest_closed_visit(part)
    vb = part["visits"][b]
    gap = abs(vb["theta"] - part["theta_closed"])
    if gap > cfg.closed_tol_rad:
        return None, f"no visit within {cfg.closed_tol_rad} rad of closed (nearest {gap:.3f} rad)"
    u, pivot = _unit(vb["axis_world"]), np.asarray(vb["pivot_world"], dtype=float)
    if not _aligned(u, cfg):
        return None, f"hinge axis {np.round(u, 3).tolist()} not within {cfg.box_alignment_deg} deg of a world axis"
    corners = _corners(vb["aabb_world"])
    r = corners.mean(axis=0) - pivot
    r_perp = r - (r @ u) * u
    if np.linalg.norm(r_perp) < cfg.eps_m:
        return None, "box centre on the hinge axis"
    w = r_perp / np.linalg.norm(r_perp)
    if not _aligned(w, cfg):
        return None, f"panel width direction {np.round(w, 3).tolist()} not within {cfg.box_alignment_deg} deg of a world axis"
    u, w = _snap(u), _snap(w)  # the box is world-aligned: measure it along world axes
    frame = np.stack([u, w, np.cross(u, w)])
    local = (corners - pivot) @ frame.T  # (8, 3): along u, w, n
    lo, hi = local.min(axis=0), local.max(axis=0)
    width = hi[1] - lo[1]
    lo[1] = max(lo[1], cfg.hinge_min_fraction * width)
    if lo[1] >= hi[1]:
        return None, "nothing of the panel is far enough from the hinge"
    centre_b = pivot + ((lo + hi) / 2) @ frame
    turn = part["visits"][NOW]["theta"] - vb["theta"]  # from the closed visit's pose to the visit-2 pose
    moved = move_points(np.vstack([centre_b, centre_b + frame]), part, NOW, turn)
    centre, axes = moved[0], moved[1:] - moved[0]
    return _region(centre, axes, (hi - lo) / 2, "slab"), REGION_OK


def contact_region(part: dict, meta: dict, cfg: ContactConfig) -> tuple[ContactRegion | None, str]:
    if part["name"] in carried(meta):
        return None, "carried by a changed parent part"
    if part["joint_type"] == PRISMATIC:
        return prismatic_front(part, cfg)
    if part["joint_type"] == REVOLUTE:
        return revolute_panel(part, cfg)
    return None, f"unknown joint type {part['joint_type']}"


def restore_articulation(part: dict, meta: dict, cfg: ContactConfig) -> Articulate:
    now, before = part["visits"][NOW], part["visits"][BEFORE]
    region, status = contact_region(part, meta, cfg)
    return Articulate(part["name"], int(part["id"]), part["joint_type"], None if region is None else region.centre,
                      vec3(now["axis_world"], "axis_world"), vec3(now["pivot_world"], "pivot_world"),
                      float(before["theta"] - now["theta"]), float(before["theta"]), region, status,
                      is_closed(part, now["theta"], cfg), is_closed(part, before["theta"], cfg))


def restore_step(meta: dict, change: dict, cfg: ContactConfig) -> Step:
    """The step that undoes one change (see the module docstring)."""
    category, name = change["category"], change["target"]
    if category == "articulation":
        return restore_articulation(next(p for p in meta["parts"] if p["name"] == name), meta, cfg)
    obj = next(o for o in meta["objects"] if o["name"] == name)
    before, now = obj["visits"][BEFORE], obj["visits"][NOW]
    if category == "rigid_move":
        return MoveObject(name, int(obj["id"]), vec3(now["pos"], "pos"), vec3(before["pos"], "pos"))
    if category == "addition":
        return TakeAway(name, int(obj["id"]), vec3(now["pos"], "pos"))
    if category == "removal":
        return Missing(name, int(obj["id"]), vec3(before["pos"], "pos"))
    raise ValueError(f"{meta['pair']}: unknown change category {category!r}")


def pair_tasks(meta: dict, cfg: ContactConfig, pair_task: bool = True, single_tasks: bool = True,
               empty_pair_task: bool = True) -> list[Task]:
    """The restore tasks of one pair: one with every change ("<pair>/all", also for a pair without changes when
    `empty_pair_task`), and one per change ("<pair>/c<i>")."""
    steps = [restore_step(meta, c, cfg) for c in meta["changes"]]
    pair = meta["pair"]
    tasks = []
    if pair_task and (steps or empty_pair_task):
        tasks.append(Task(f"{pair}/all", pair, RESTORE, tuple(steps), "pair", tuple(range(len(steps)))))
    if single_tasks:
        tasks += [Task(f"{pair}/c{i}", pair, RESTORE, (s,), "single", (i,)) for i, s in enumerate(steps)]
    return tasks


def oracle_step(step: Step) -> Step:
    """A prediction copied from ground truth: contact at the canonical point (none when the region is unavailable),
    no region."""
    if not isinstance(step, Articulate):
        return step
    return Articulate(step.target, step.instance, step.joint_type, step.contact, step.axis_world, step.pivot_world,
                      step.delta, step.theta_target)


def oracle_tasks(tasks: list[Task]) -> list[Task]:
    return [Task(t.id, t.pair, t.kind, tuple(oracle_step(s) for s in t.steps)) for t in tasks]


def task_counts(metas: list[dict], tasks: list[Task]) -> dict:
    """Counts to compare with the stage-1a manifest: pairs, changes per category, tasks per group, articulate steps
    per joint type, regions unavailable per joint type and reason (single-change tasks, i.e. once per change)."""
    changes: dict[str, int] = {}
    for meta in metas:
        for c in meta["changes"]:
            changes[c["category"]] = changes.get(c["category"], 0) + 1
    groups: dict[str, int] = {}
    for t in tasks:
        groups[t.group] = groups.get(t.group, 0) + 1
    seen: dict[tuple[str, int], Articulate] = {}
    for t in tasks:
        for s in t.steps:
            if isinstance(s, Articulate):
                seen[(t.pair, s.instance)] = s
    articulate: dict[str, dict] = {}
    for s in seen.values():
        row = articulate.setdefault(s.joint_type, {"steps": 0, "region_unavailable": 0, "reasons": {},
                                                    "now_closed": 0, "target_closed": 0})
        row["steps"] += 1
        row["now_closed"] += int(bool(s.now_closed))
        row["target_closed"] += int(bool(s.target_closed))
        if s.region is None:
            row["region_unavailable"] += 1
            reason = s.region_status.split(" (")[0]
            row["reasons"][reason] = row["reasons"].get(reason, 0) + 1
    return {"pairs": len(metas), "unchanged_pairs": sum(1 for m in metas if not m["changes"]),
            "changes": changes, "tasks": groups, "articulate": articulate}
