"""Scoring: one predicted class per ground-truth unit, then the three tables and the G1 verdict.

Per unit, a method's answer has two sides: what it did with the unit's memory (m: its unit label) and what it said
about the unit's visit-2 points that appeared (o: the claim with the largest area, if above the noise line). The
predicted class is
    m part_state or moved -> that;  m removed -> removal;  m modified -> modified;
    else o added -> addition;  o part_state or moved -> that;  else unchanged (unobserved and carried included).
Two readings map it to the five classes (unchanged, part_state, moved, addition, removal):
    strict    as is; "modified" is its own column and is never right
    generous  a label that says "still there, but changed" counts as the right kind of change for the unit:
              modified -> part_state on a part, moved on an object; moved on a part -> part_state
G1 is read on the generous reading (the harder one for the ladder: it helps the baselines only).

State error (changed parts only): |predicted - true delta theta| in degrees or centimetres. The primary reading is
the memory's state after the update: a part labelled part_state has its estimate; a part the method left alone
keeps its old theta (error = |true delta|); a deleted part has no state (infinite error). The secondary reading
counts only the parts labelled part_state.
"""

from __future__ import annotations

import numpy as np

from affordance3d.explain.residual import CODE_ADDED, CODE_MOVED, CODE_PART, MODIFIED, MOVED, PART_STATE, REMOVED
from affordance3d.explain.scene import ADDITION, GT_CLASSES, PART, REMOVAL, UNCHANGED, Pair

PRED_COLUMNS = GT_CLASSES + ("modified",)
READINGS = ("strict", "generous")
BIG = 1e9
_CODE_NAMES = {CODE_ADDED: "added", CODE_PART: PART_STATE, CODE_MOVED: MOVED}


def final_prediction(m: str | None, o: str | None) -> str:
    if m in (PART_STATE, MOVED):
        return m
    if m == REMOVED:
        return REMOVAL
    if m == MODIFIED:
        return MODIFIED
    if o == "added":
        return ADDITION
    if o in (PART_STATE, MOVED):
        return o
    return UNCHANGED


def as_class(pred: str, kind: str, reading: str) -> str:
    if reading == "generous":
        if pred == MODIFIED:
            return PART_STATE if kind == PART else MOVED
        if pred == MOVED and kind == PART:
            return PART_STATE
    return pred


def unit_records(pair: Pair, res, result, cfg: dict) -> list[dict]:
    min_area = cfg["noise_line"]["area_m2"]
    out = []
    for unit in pair.units:
        decision = result.units.get(unit.uid, {}) if unit.uid in res.in_memory else {}
        m = decision.get("label")
        codes = result.obs_code[res.obs_uid == unit.uid]
        areas = {c: res.voxel_area * float(np.sum(codes == c)) for c in _CODE_NAMES}
        best = max(areas, key=lambda c: (areas[c], -c))
        o = _CODE_NAMES[best] if areas[best] >= min_area else None
        pred = final_prediction(m, o)
        out.append({"uid": unit.uid, "name": unit.name, "kind": unit.kind, "joint_type": unit.joint_type,
                    "gt": unit.gt, "gt_delta": unit.gt_delta, "m": m, "o": o, "via": decision.get("via"),
                    "pred": pred, "delta": decision.get("delta"),
                    **{r: as_class(pred, unit.kind, r) for r in READINGS}})
    return out


def added_records(res, result) -> list[dict]:
    """Each reported addition: its area and the true unit most of its points belong to (-1: background)."""
    out = []
    for group in result.added:
        uids, counts = np.unique(res.obs_uid[group], return_counts=True)
        out.append({"area": res.voxel_area * len(group), "truth": int(uids[np.argmax(counts)])})
    return out


def state_error(rec: dict, primary: bool) -> float | None:
    """Degrees or centimetres; None when the record does not count under this reading."""
    scale = 180.0 / np.pi if rec["joint_type"] == "revolute" else 100.0
    if rec["m"] == PART_STATE and rec["delta"] is not None:
        return abs(rec["delta"] - rec["gt_delta"]) * scale
    if not primary:
        return None
    return float("inf") if rec["m"] == REMOVED else abs(rec["gt_delta"]) * scale


def _rate(hits: int, total: int) -> float | None:
    return None if total == 0 else hits / total


def attribution(units: list[dict], reading: str) -> dict:
    confusion = {g: {p: 0 for p in PRED_COLUMNS} for g in GT_CLASSES}
    for u in units:
        confusion[u["gt"]][u[reading]] += 1
    changed_parts = [u for u in units if u["gt"] == PART_STATE]
    changed = [u for u in units if u["gt"] != UNCHANGED]
    return {"changed_parts": _rate(sum(u[reading] == PART_STATE for u in changed_parts), len(changed_parts)),
            "changed": _rate(sum(u[reading] == u["gt"] for u in changed), len(changed)),
            "all": _rate(sum(u[reading] == u["gt"] for u in units), len(units)),
            "recall": {g: _rate(confusion[g][g], sum(confusion[g].values())) for g in GT_CLASSES},
            "confusion": confusion, "n": {g: sum(confusion[g].values()) for g in GT_CLASSES}}


def _quantiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    a = np.asarray(values, float)
    finite = np.where(np.isinf(a), BIG, a)  # deleted parts: infinite error; keep interpolation finite
    q = {k: float(np.percentile(finite, p)) for k, p in (("p25", 25), ("median", 50), ("p75", 75), ("p90", 90))}
    q = {k: (float("inf") if v >= BIG / 10 else v) for k, v in q.items()}
    return {"n": len(values), **q, "max": float(a.max()), "infinite": int(np.isinf(a).sum())}


def state_errors(units: list[dict]) -> dict:
    out = {}
    for joint in ("revolute", "prismatic"):
        changed = [u for u in units if u["gt"] == PART_STATE and u["joint_type"] == joint]
        for primary in (True, False):
            values = [e for u in changed if (e := state_error(u, primary)) is not None]
            out[f"{joint}_{'memory' if primary else 'attributed'}"] = _quantiles(values)
        out[f"{joint}_not_updated"] = _quantiles([abs(u["gt_delta"]) * (180 / np.pi if joint == "revolute" else 100)
                                                  for u in changed])
    return out


def deletions(units: list[dict]) -> dict:
    parts = [u for u in units if u["kind"] == PART and u["m"] is not None]
    present_objects = [u for u in units if u["kind"] != PART and u["m"] is not None and u["gt"] != REMOVAL]
    gone = lambda group: sum(u["m"] == REMOVED for u in group)  # noqa: E731
    changed = [u for u in parts if u["gt"] == PART_STATE]
    unchanged = [u for u in parts if u["gt"] == UNCHANGED]
    return {"parts": _rate(gone(parts), len(parts)), "parts_n": len(parts), "parts_deleted": gone(parts),
            "changed_parts": _rate(gone(changed), len(changed)), "unchanged_parts": _rate(gone(unchanged),
                                                                                         len(unchanged)),
            "present_objects": _rate(gone(present_objects), len(present_objects))}


def spurious(pairs: list[dict], method: str) -> dict:
    """Reported additions whose points are mostly not a truly added object."""
    total, wrong = 0, 0
    for p in pairs:
        added_uids = {u["uid"] for u in p["methods"][method]["units"] if u["gt"] == ADDITION}
        for a in p["methods"][method]["added"]:
            total += 1
            wrong += a["truth"] not in added_uids
    return {"reported": total, "spurious": wrong, "per_pair": wrong / max(len(pairs), 1)}


def changed_part_accuracy(pairs: list[dict], method: str, reading: str) -> tuple[int, int]:
    hits = total = 0
    for p in pairs:
        for u in p["methods"][method]["units"]:
            if u["gt"] == PART_STATE:
                total += 1
                hits += u[reading] == PART_STATE
    return hits, total


def bootstrap_margin(pairs: list[dict], method: str, rival: str, reading: str, resamples: int, seed: int) -> dict:
    """Pairs resampled with replacement: the margin (points) on changed parts, 95% interval."""
    per_pair = np.array([[*changed_part_accuracy([p], method, reading), changed_part_accuracy([p], rival, reading)[0]]
                         for p in pairs], float)
    rng = np.random.default_rng(seed)
    margins = []
    for _ in range(resamples):
        s = per_pair[rng.integers(0, len(pairs), len(pairs))]
        if s[:, 1].sum() > 0:
            margins.append(100.0 * (s[:, 0].sum() - s[:, 2].sum()) / s[:, 1].sum())
    return {"low": float(np.percentile(margins, 2.5)), "high": float(np.percentile(margins, 97.5)),
            "resamples": len(margins)}


def g1_verdict(summary: dict, cfg: dict) -> dict:
    g = cfg["g1"]
    method, rival, reading = g["method"], g["compared_to"], g["reading"]
    acc = summary[method]["attribution"][reading]["changed_parts"]
    rival_acc = summary[rival]["attribution"][reading]["changed_parts"]
    margin = 100.0 * (acc - rival_acc)
    errors = summary[method]["state_error"]
    med_rev = errors["revolute_memory"].get("median")
    med_pri = errors["prismatic_memory"].get("median")
    # a joint type with no changed part in the data is not applicable (None); at least one must apply
    checks = {"attribution_margin": margin >= g["attribution_margin_points"],
              "revolute_median": None if med_rev is None else med_rev <= g["revolute_median_deg"],
              "prismatic_median": None if med_pri is None else med_pri <= g["prismatic_median_cm"]}
    applies = checks["revolute_median"] is not None or checks["prismatic_median"] is not None
    return {"method": method, "compared_to": rival, "reading": reading, "accuracy": acc, "rival_accuracy": rival_acc,
            "margin_points": margin, "revolute_median_deg": med_rev, "prismatic_median_cm": med_pri,
            "checks": checks, "pass": applies and all(v is not False for v in checks.values())}


def summarise(pairs: list[dict], cfg: dict) -> dict:
    summary = {}
    for method in cfg["methods"]:
        units = [u for p in pairs for u in p["methods"][method]["units"]]
        summary[method] = {"attribution": {r: attribution(units, r) for r in READINGS},
                           "state_error": state_errors(units), "deletions": deletions(units),
                           "additions": spurious(pairs, method),
                           "unobserved_changed": sum(u["m"] == "unobserved" and u["gt"] != UNCHANGED for u in units)}
    g = cfg["g1"]
    summary["g1"] = g1_verdict(summary, cfg)
    summary["g1"]["bootstrap"] = bootstrap_margin(pairs, g["method"], g["compared_to"], g["reading"],
                                                  cfg["bootstrap"]["resamples"], cfg["bootstrap"]["seed"])
    return summary
