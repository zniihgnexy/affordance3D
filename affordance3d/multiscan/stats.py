"""Counts and distributions of the part pairs: how many parts changed state between two scans, and by how much."""

from __future__ import annotations

from collections import Counter

import numpy as np

from affordance3d.multiscan.annotations import JOINT_TYPES, READABLE_UNIT
from affordance3d.multiscan.state_audit import quantiles


def histogram(values: list[float], edges: list[float]) -> list[dict]:
    """Counts of |value| in [edge_k, edge_k+1); the last bin is open at the top."""
    magnitudes = np.abs(np.asarray(values, float))
    bins = []
    for low, high in zip(edges, list(edges[1:]) + [None]):
        inside = magnitudes >= low if high is None else (magnitudes >= low) & (magnitudes < high)
        bins.append({"from": low, "to": high, "count": int(inside.sum())})
    return bins


def _per_type(rows: list[dict], joint_type: str, edges: list[float]) -> dict:
    group = [r for r in rows if r["joint_type"] == joint_type]
    changed = [r for r in group if r["changed"]]
    deltas = [r["delta_readable"] for r in changed]
    return {
        "unit": READABLE_UNIT[joint_type],
        "matched": len(group),
        "changed": len(changed),
        "changed_secondary": sum(r["changed_secondary"] for r in group),
        "closed_flag_flipped": sum(r["closed_flip"] for r in group),
        "opened": sum(r["closed_a"] and not r["closed_b"] for r in changed),
        "closed": sum(not r["closed_a"] and r["closed_b"] for r in changed),
        "open_in_both": sum(not r["closed_a"] and not r["closed_b"] for r in changed),
        "abs_change_quantiles": quantiles([abs(d) for d in deltas]),
        "abs_change_histogram": histogram(deltas, edges),
        "by_category": dict(Counter(r["category"] for r in changed).most_common()),
        "unchanged_nonzero": quantiles([abs(r["delta_readable"]) for r in group if not r["changed"] and r["delta"] != 0]),
    }


def summarise(pairs: list[dict], rows: list[dict], unmatched: list[dict], cfg: dict) -> dict:
    """The statistics table of the run (also what the comment on the issue reports)."""
    edges = cfg["stats"]["histogram_edges"]
    joints_a = sum(p["joints_a"] for p in pairs)
    joints_b = sum(p["joints_b"] for p in pairs)
    changed = [r for r in rows if r["changed"]]
    minimum = cfg["stats"]["min_changed_for_main_table"]
    residuals = [p["alignment_residual_m"] for p in pairs if p["alignment_residual_m"] is not None]
    return {
        "scan_pairs": len(pairs),
        "scenes": len({p["scene"] for p in pairs}),
        "joints_in_scan_a": joints_a,
        "joints_in_scan_b": joints_b,
        "matched": len(rows),
        "matched_share_of_a": round(len(rows) / joints_a, 4) if joints_a else None,
        "matched_share_of_b": round(len(rows) / joints_b, 4) if joints_b else None,
        "ambiguous_matches": sum(r["ambiguous"] for r in rows),
        "changed": len(changed),
        "changed_secondary": sum(r["changed_secondary"] for r in rows),
        "pairs_with_a_change": len({(r["scan_a"], r["scan_b"]) for r in changed}),
        "scenes_with_a_change": len({r["scene"] for r in changed}),
        "by_type": {t: _per_type(rows, t, edges[t]) for t in JOINT_TYPES},
        "unmatched_by_reason": dict(Counter(u["reason_code"] for u in unmatched).most_common()),
        "unmatched_by_category": dict(Counter(u["category"] for u in unmatched).most_common()),
        "alignment_residual_m": quantiles(residuals),
        "enough_for_main_table": len(changed) >= minimum,
        "main_table_rule": f"at least {minimum} changed parts (primary threshold)",
    }
