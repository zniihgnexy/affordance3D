"""Report-only trace of stage 2c (AFFO-77): why the explanation ladder deleted parts whose state changed (main
version: misaligned pairs left out). Not part of G1 or of the unchanged-parts line.

For each changed, scored part the ladder labelled removed, the first cause that applies (`classify`):
    annotation     the annotation and the meshes disagree: the change measured on the two meshes (`mesh_delta` of the
                   pair record) differs from the annotated one by at least the changed threshold (10 deg, 3 cm), or
                   cannot be measured. The ground truth the ladder was given is then itself in doubt.
    visibility     the new state left no evidence: the area of the part's own scan-b points (its subtree, by truth)
                   that appeared, i.e. that scan a sees through and L0 keeps, is below the area line. Sub-cause
                   "not seen": the part's scan-b points themselves are below the area line (scan b did not look);
                   "not told apart": scan b saw it, but from scan a's view the new place is hidden or occupied.
    tolerance      the annotated new state, scored as L1 scores a state (same candidate points: the appeared points
                   in the part's swept volume, as at the start of the ladder), would lose to deletion at this run's
                   tolerance and win at the largest tolerance of the calibration grid
    true state rejected   it would lose at both tolerances: the geometry at the annotated state does not fit
    search         the annotated state would have won; the search did not reach it (or other parts had claimed its
                   points first, which the trace does not replay)
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from affordance3d.explain import hypotheses as H
from affordance3d.explain import ladder as L
from affordance3d.explain.evidence import joint_motion
from affordance3d.explain.multiscan_noise import with_tolerance
from affordance3d.explain.multiscan_pair import load_ms_pair
from affordance3d.explain.residual import REMOVED, Residual, prepare
from affordance3d.explain.run import _plain
from affordance3d.explain.scene import PART_STATE, Pair, Unit

CAUSES = ("annotation", "visibility", "tolerance", "true state rejected", "search")
CHANGED_RAD, CHANGED_M = np.deg2rad(10.0), 0.03  # stage 1b's changed threshold


def deleted_changed(records: dict) -> dict:
    """pair -> uids of its scored changed parts the ladder deleted (main version only)."""
    out = {}
    for name, rec in records.items():
        if rec["misaligned"]:
            continue
        keep = set(rec["scored"])
        uids = [u["uid"] for u in rec["methods"]["ladder"]["units"]
                if u["uid"] in keep and u["gt"] == PART_STATE and u["m"] == REMOVED]
        if uids:
            out[name] = sorted(uids)
    return out


def annotation_disagrees(joint_type: str, gt_delta: float, mesh_delta: float | None) -> bool:
    if mesh_delta is None:
        return True
    return abs(mesh_delta - gt_delta) >= (CHANGED_RAD if joint_type == "revolute" else CHANGED_M)


def classify(annotation_off: bool, appeared: float, scan_b_area: float, area: float, wins_now: bool,
             wins_wide: bool) -> tuple[str, str | None]:
    """(cause, sub-cause), the first that applies in the order of the module docstring."""
    if annotation_off:
        return "annotation", None
    if appeared < area:
        return "visibility", "not seen" if scan_b_area < area else "not told apart"
    if wins_now:
        return "search", None
    return ("tolerance", None) if wins_wide else ("true state rejected", None)


def true_state(pair: Pair, res: Residual, unit: Unit, delta: float, cfg: dict) -> dict:
    """L1's verdict on the annotated state: the part's subtree moved by the annotated change, scored against the
    appeared points in its swept volume (the ladder's candidates before any part has claimed points)."""
    lad, va = cfg["ladder"], res.voxel_area
    own = np.isin(res.mem_uid, list(L.subtree(unit, pair.units)))
    vanished = va * float(np.sum(own & res.mem.contradicted))
    X = H.points(pair.memory.xyz[own], pair.memory.rgb[own], lad["max_points"], va)
    cand = np.flatnonzero(res.appeared)
    if len(cand):
        dist, _ = H.swept_tree(unit, X.xyz, cfg).query(pair.observed.xyz[cand],
                                                       distance_upper_bound=lad["sweep"]["radius_m"])
        cand = cand[np.isfinite(dist)]
    r = vanished + va * len(cand)
    if r <= 0:
        return {"r": 0.0, "u_rel": None, "support": 0.0, "wins": False}
    C = H.points(pair.observed.xyz[cand], pair.observed.rgb[cand], lad["max_points"], va)
    score = H.score_rigid(joint_motion(unit.joint_type, unit.axis, unit.pivot, delta), X, C, *pair.visits,
                          cfg["evidence"])
    valid = abs(delta) >= L._min_delta(unit, cfg) and L._valid(score, r, cfg)
    u_rel = score.u / r
    wins = valid and L.choose({"L1": u_rel}, lad["lambda"], lad["dof"]) == "L1"
    return {"r": r, "u_rel": u_rel, "support": score.s, "wins": bool(wins)}


def trace_pair(entry: dict, rows: list[dict], uids: list[int], record: dict, cfg: dict, root: Path) -> dict:
    """The causes for the deleted changed parts `uids` of one pair (`record`: its run record)."""
    pair, truth = load_ms_pair(entry, rows, cfg, root)
    wide = with_tolerance(cfg, cfg["calibration"]["tolerance_grid_m"][-1])
    res, res_wide = prepare(pair, cfg), prepare(pair, wide)
    by_uid = {u.uid: u for u in pair.units}
    decisions = {int(k): v for k, v in record["methods"]["ladder"]["decisions"].items()}
    area, va = cfg["noise_line"]["area_m2"], res.voxel_area
    out = []
    for uid in uids:
        unit = by_uid[uid]
        mine = np.isin(res.obs_uid, list(L.subtree(unit, pair.units)))
        appeared, scan_b = va * float(np.sum(mine & res.appeared)), va * float(np.sum(mine))
        mesh = record["mesh_delta"].get(str(uid))
        now, wide_v = true_state(pair, res, unit, unit.gt_delta, cfg), true_state(pair, res_wide, unit, unit.gt_delta,
                                                                                 wide)
        off = annotation_disagrees(unit.joint_type, unit.gt_delta, mesh)
        cause, sub = classify(off, appeared, scan_b, area, now["wins"], wide_v["wins"])
        out.append({"pair": entry["pair"], "uid": uid, "name": unit.name, "joint_type": unit.joint_type,
                    "gt_delta": unit.gt_delta, "mesh_delta": mesh, "appeared_m2": appeared, "scan_b_m2": scan_b,
                    "vanished_m2": res.stats[uid].vanished, "observed_m2": res.stats[uid].observed,
                    "ladder": decisions.get(uid), "true_state": now, "true_state_wide": wide_v,
                    "cause": cause, "sub_cause": sub})
    return _plain({"pair": entry["pair"], "parts": out})


def _readable(joint_type: str, x: float | None) -> str:
    if x is None:
        return "not measurable"
    return f"{np.rad2deg(x):.1f} deg" if joint_type == "revolute" else f"{100 * x:.1f} cm"


def summarise_trace(records: list[dict], cfg: dict) -> tuple[dict, str]:
    """Counts per cause (and joint type), one example per cause (the first by pair name), and a Markdown page."""
    parts = sorted((p for r in records for p in r["parts"]), key=lambda p: (p["pair"], p["uid"]))
    counts = {c: Counter(p["joint_type"] for p in parts if p["cause"] == c) for c in CAUSES}
    subs = Counter(p["sub_cause"] for p in parts if p["sub_cause"])
    examples = {c: next((p for p in parts if p["cause"] == c), None) for c in CAUSES}
    lines = [f"# {cfg['name']}: why the ladder deleted changed parts (main version; reported only, not G1)", "",
             f"{len(parts)} deleted changed parts in {len(records)} pairs.", "",
             "| Cause | Revolute | Prismatic | Total | Example |", "|---|---|---|---|---|"]
    for c in CAUSES:
        ex = examples[c]
        text = "–" if ex is None else (
            f"{ex['pair']} {ex['name']}: annotated {_readable(ex['joint_type'], ex['gt_delta'])}, meshes "
            f"{_readable(ex['joint_type'], ex['mesh_delta'])}; appeared {1e4 * ex['appeared_m2']:.0f} cm^2 of "
            f"{1e4 * ex['scan_b_m2']:.0f} cm^2 seen in scan b")
        n = counts[c]
        lines.append(f"| {c} | {n['revolute']} | {n['prismatic']} | {sum(n.values())} | {text} |")
    lines += ["", "Visibility, by sub-cause: " + (", ".join(f"{k} {v}" for k, v in sorted(subs.items())) or "none")]
    summary = {"parts": len(parts), "pairs": len(records), "counts": {c: dict(n) for c, n in counts.items()},
               "visibility_sub_causes": dict(subs), "examples": examples, "all": parts}
    return _plain(summary), "\n".join(lines) + "\n"
