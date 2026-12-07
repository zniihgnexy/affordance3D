"""Predicted guidance tasks scored against the ground truth (affordance3d/guidance/tasks.py).

Steps are matched by instance id (the stage-1a part or object id). A ground-truth step without a predicted step of
the same id is missed; a predicted step whose id is not in the task (or repeats one) is spurious. A matched step of
another kind scores kind_correct false and no geometry.

Per articulate step (n/a, i.e. None, where a quantity is undefined):
  part_correct         a predicted articulate step names this part (true for every matched articulate step)
  contact_valid        the predicted contact lies in the ground-truth region inflated by margin_in_plane_m along the
                       two in-plane axes and margin_off_plane_m along the normal; n/a without region or contact
  contact_distance_m   from the predicted contact to the region's centre (the canonical point)
  direction_error_deg  angle between the predicted direction at the predicted contact (from the prediction's own
                       joint) and the true direction there (primitives.motion_direction); n/a where either is undefined
  magnitude_error      |delta_pred - delta_true| in joint units (rad or m); n/a if the joint types differ
  magnitude_error_rel  the same over |delta_true|
  travel_error_m       metres of travel at the contact: magnitude_error for a drawer, magnitude_error times the canonical
                       point's distance from the hinge for a door (n/a without region)
Per move_object step: from_error_m, to_error_m. Per take_away / missing step: position_error_m.
Per task: missed, spurious, all_found (none missed or spurious), first_step_correct (the first predicted step has the
id and kind of the first ground-truth step; restore tasks do not constrain the order, so it is reported only).

The summary is per task group ("pair", "single"): for every quantity, n, n/a, mean and median with 95% intervals
from a seeded cluster bootstrap that resamples tasks (a task's steps stay together).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance3d.guidance.primitives import (ARTICULATE, MISSING, MOVE_OBJECT, TAKE_AWAY, Articulate, MoveObject,
                                              Step, Task, hinge_radius, motion_direction)
from affordance3d.revisits.plan import PRISMATIC

ARTICULATE_KEYS = ("part_correct", "contact_valid", "contact_distance_m", "direction_error_deg", "magnitude_error",
                   "magnitude_error_rel", "travel_error_m")
OBJECT_KEYS = {MOVE_OBJECT: ("from_error_m", "to_error_m"), TAKE_AWAY: ("position_error_m",),
               MISSING: ("position_error_m",)}
TASK_KEYS = ("missed", "spurious", "all_found", "first_step_correct")


@dataclass(frozen=True)
class ScoreConfig:
    margin_in_plane_m: float
    margin_off_plane_m: float
    degenerate_radius_m: float


@dataclass(frozen=True)
class BootstrapConfig:
    samples: int
    seed: int
    level: float


def score_config(section: dict) -> ScoreConfig:
    return ScoreConfig(float(section["margin_in_plane_m"]), float(section["margin_off_plane_m"]),
                       float(section["degenerate_radius_m"]))


def bootstrap_config(section: dict) -> BootstrapConfig:
    cfg = BootstrapConfig(int(section["samples"]), int(section["seed"]), float(section["level"]))
    if cfg.samples < 1 or not 0.0 < cfg.level < 1.0:
        raise ValueError(f"bad bootstrap settings {section}")
    return cfg


def _dist(a: object, b: object) -> float:
    return float(np.linalg.norm(np.subtract(a, b)))


def contact_valid(gt: Articulate, point: tuple, cfg: ScoreConfig) -> bool:
    q = np.abs(gt.region.local(point))  # type: ignore[union-attr]
    half = np.asarray(gt.region.half)  # type: ignore[union-attr]
    limit = half + np.array([cfg.margin_in_plane_m, cfg.margin_in_plane_m, cfg.margin_off_plane_m])
    return bool((q <= limit + 1e-12).all())


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between unit vectors; atan2 keeps it exact near 0 and 180 degrees, where arccos is not."""
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), float(a @ b))))


def articulate_scores(gt: Articulate, pred: Articulate, cfg: ScoreConfig) -> dict:
    out = dict.fromkeys(ARTICULATE_KEYS)
    out["part_correct"] = pred.instance == gt.instance
    out["joint_type_correct"] = pred.joint_type == gt.joint_type
    if gt.region is not None and pred.contact is not None:
        out["contact_valid"] = contact_valid(gt, pred.contact, cfg)
        out["contact_distance_m"] = _dist(pred.contact, gt.region.centre)
    eps = cfg.degenerate_radius_m
    said = motion_direction(pred.joint_type, pred.axis_world, pred.pivot_world, pred.delta, pred.contact, eps)
    true = motion_direction(gt.joint_type, gt.axis_world, gt.pivot_world, gt.delta, pred.contact, eps)
    if said is not None and true is not None:
        out["direction_error_deg"] = _angle_deg(said, true)
    if out["joint_type_correct"]:
        error = abs(pred.delta - gt.delta)
        out["magnitude_error"] = error
        out["magnitude_error_rel"] = error / abs(gt.delta) if gt.delta else None
        if gt.joint_type == PRISMATIC:
            out["travel_error_m"] = error
        elif gt.region is not None:
            out["travel_error_m"] = error * hinge_radius(gt.axis_world, gt.pivot_world, gt.region.centre)
    return out


def object_scores(gt: Step, pred: Step) -> dict:
    if isinstance(gt, MoveObject):
        return {"from_error_m": _dist(pred.from_pos, gt.from_pos), "to_error_m": _dist(pred.to_pos, gt.to_pos)}  # type: ignore[union-attr]
    attr = "position" if gt.kind == TAKE_AWAY else "last_seen"
    return {"position_error_m": _dist(getattr(pred, attr), getattr(gt, attr))}


def step_row(gt: Step, pred: Step | None, cfg: ScoreConfig) -> dict:
    """One ground-truth step's scores; geometry only when a step of the same kind was predicted for it."""
    row = {"kind": gt.kind, "target": gt.target, "instance": gt.instance, "matched": pred is not None,
           "kind_correct": None if pred is None else pred.kind == gt.kind}
    if isinstance(gt, Articulate):
        row["joint_type"] = gt.joint_type
        row["region_status"] = gt.region_status
        row.update(dict.fromkeys(ARTICULATE_KEYS))
        row["part_correct"] = bool(pred is not None and pred.kind == ARTICULATE and pred.instance == gt.instance)
    else:
        row.update(dict.fromkeys(OBJECT_KEYS[gt.kind]))
    if pred is None or pred.kind != gt.kind:
        return row
    row.update(articulate_scores(gt, pred, cfg) if isinstance(gt, Articulate) else object_scores(gt, pred))
    return row


def task_row(gt: Task, pred: Task | None, cfg: ScoreConfig) -> dict:
    predicted = list(pred.steps) if pred is not None else []
    by_id: dict[int, Step] = {}
    spurious = 0
    wanted = {s.instance for s in gt.steps}
    for s in predicted:
        if s.instance in wanted and s.instance not in by_id:
            by_id[s.instance] = s
        else:
            spurious += 1
    steps = [step_row(s, by_id.get(s.instance), cfg) for s in gt.steps]
    missed = sum(1 for r in steps if not r["matched"])
    first = None
    if gt.steps:
        first = bool(predicted) and predicted[0].instance == gt.steps[0].instance and predicted[0].kind == gt.steps[0].kind
    return {"task": gt.id, "pair": gt.pair, "group": gt.group, "kind": gt.kind, "predicted": pred is not None,
            "n_true": len(gt.steps), "n_pred": len(predicted), "missed": missed, "spurious": spurious,
            "all_found": missed == 0 and spurious == 0, "first_step_correct": first, "order_constrained": False,
            "steps": steps}


def score_tasks(truth: list[Task], predictions: list[Task], cfg: ScoreConfig) -> tuple[list[dict], dict]:
    """(one row per ground-truth task, counts of tasks without prediction and of predictions for unknown tasks)."""
    pred = {t.id: t for t in predictions}
    rows = [task_row(t, pred.get(t.id), cfg) for t in truth]
    known = {t.id for t in truth}
    return rows, {"tasks_without_prediction": sum(1 for r in rows if not r["predicted"]),
                  "predictions_for_unknown_tasks": sum(1 for t in predictions if t.id not in known)}


def _stat(groups: list[np.ndarray], n_na: int, boot: BootstrapConfig) -> dict:
    """n, n/a, mean, median and their bootstrap intervals over values grouped by task (cluster bootstrap)."""
    flat = np.concatenate(groups) if groups else np.zeros(0)
    out = {"n": int(flat.size), "n_na": n_na, "mean": None, "median": None, "mean_ci": None, "median_ci": None}
    if flat.size == 0:
        return out
    out["mean"], out["median"] = float(flat.mean()), float(np.median(flat))
    rng = np.random.default_rng(boot.seed)
    tails = [100 * (1 - boot.level) / 2, 100 * (1 + boot.level) / 2]
    means, medians = [], []
    for _ in range(boot.samples):
        picked = [groups[i] for i in rng.integers(0, len(groups), size=len(groups))]
        sample = np.concatenate(picked)
        if sample.size:
            means.append(sample.mean())
            medians.append(np.median(sample))
    if means:
        out["mean_ci"] = [float(v) for v in np.percentile(means, tails)]
        out["median_ci"] = [float(v) for v in np.percentile(medians, tails)]
    return out


def _collect(rows: list[dict], key: str, select) -> tuple[list[np.ndarray], int]:
    """Per task, the non-n/a values of `key` over the steps (or the task itself) that `select` keeps; and n/a count."""
    groups, n_na = [], 0
    for row in rows:
        values = []
        for item in select(row):
            value = item.get(key)
            if value is None:
                n_na += 1
            else:
                values.append(float(value))
        groups.append(np.asarray(values, dtype=float))
    return groups, n_na


def _steps(kind: str, joint_type: str | None = None):
    return lambda row: [s for s in row["steps"] if s["kind"] == kind and (joint_type is None or s.get("joint_type") == joint_type)]


def summarise(rows: list[dict], boot: BootstrapConfig) -> dict:
    """Per task group: task quantities, then step quantities per step kind (articulate also per joint type)."""
    summary = {}
    for group in sorted({r["group"] for r in rows}):
        mine = [r for r in rows if r["group"] == group]
        block = {"tasks": len(mine), "task": {}, "steps": {}}
        for key in TASK_KEYS:
            block["task"][key] = _stat(*_collect(mine, key, lambda row: [row]), boot)
        strata = {ARTICULATE: _steps(ARTICULATE)}
        joint_types = sorted({s["joint_type"] for r in mine for s in r["steps"] if s["kind"] == ARTICULATE})
        strata.update({f"{ARTICULATE}/{j}": _steps(ARTICULATE, j) for j in joint_types})
        strata.update({k: _steps(k) for k in OBJECT_KEYS})
        for name, select in strata.items():
            kind = name.split("/")[0]
            keys = ("matched", "kind_correct") + (ARTICULATE_KEYS if kind == ARTICULATE else OBJECT_KEYS[kind])
            total = sum(len(select(r)) for r in mine)
            if total:
                block["steps"][name] = {"steps": total, **{k: _stat(*_collect(mine, k, select), boot) for k in keys}}
        summary[group] = block
    return summary
