"""Scan pairs and the rule that finds the same articulated part in two scans of one scene.

The rule (its numbers live in the config, section `match`):
1. Scan b's joints are carried into scan a's frame with the dataset's alignment.
2. A joint of a and a joint of b are comparable when they have the same articulation type and the same part
   category (the label before the dot: door, drawer, window, lid, ...).
3. Three distances, all independent of the part's state (a joint's origin and axis stay put while the part moves):
   angle between the axes (signed: the axis direction is the opening direction, so two doors hung on one hinge line
   and opening away from each other have opposite axes), distance between the axis lines, and offset of the origins
   along the axis. A comparable pair is allowed when each is within its gate.
4. Cost of an allowed pair = sum of the three distances, each divided by its scale. Matching is greedy: the allowed
   pair of least cost is matched first, its two parts leave, and so on until no allowed pair remains (ties go to the
   lower part index). Every part is matched at most once, and an exact match is never given up to make room for two
   poorer ones, as a minimum-total-cost assignment could.
5. A match is flagged ambiguous when another allowed candidate of either part costs less than `ambiguity_margin` more.
Parts left over are listed with the reason.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter

import numpy as np

from affordance3d.multiscan.annotations import (
    READABLE_UNIT,
    STATE_UNIT,
    Joint,
    readable,
    scan_index,
    scene_of,
)

DISTANCES = ("angle_deg", "perp_m", "along_m")


def scan_pairs(scans: list[str]) -> list[tuple[str, str]]:
    """Consecutive scans of every scene with at least two scans, in scene and scan order."""
    by_scene: dict[str, list[str]] = {}
    for scan in scans:
        by_scene.setdefault(scene_of(scan), []).append(scan)
    pairs = []
    for scene in sorted(by_scene):
        ordered = sorted(by_scene[scene], key=scan_index)
        pairs.extend(itertools.pairwise(ordered))
    return pairs


def joint_geometry(p: Joint, q: Joint, signed_axis: bool = True) -> dict:
    """Axis angle (degrees), distance between the axis lines and origin offset along p's axis (metres).

    Both joints must be in the same frame.
    """
    u, w = np.asarray(p.axis), np.asarray(q.axis)
    cosine = float(np.clip(u @ w, -1.0, 1.0))
    angle = math.degrees(math.acos(cosine if signed_axis else abs(cosine)))
    offset = np.asarray(q.origin) - np.asarray(p.origin)
    along = float(offset @ u)
    return {"angle_deg": angle, "perp_m": float(np.linalg.norm(offset - along * u)), "along_m": abs(along)}


def comparable(p: Joint, q: Joint, rule: dict) -> bool:
    return p.joint_type == q.joint_type and (not rule["same_category"] or p.category == q.category)


def failed_gates(geometry: dict, gates: dict) -> list[str]:
    return [name for name in DISTANCES if geometry[name] > gates[name]]


def match_cost(geometry: dict, scales: dict) -> float:
    return sum(geometry[name] / scales[name] for name in DISTANCES)


def _greedy(cost: np.ndarray, allowed: np.ndarray) -> list[tuple[int, int]]:
    """Allowed pairs in order of increasing cost, each part used once."""
    order = sorted((float(cost[i, j]), int(i), int(j)) for i, j in zip(*np.nonzero(allowed)))
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in order:
        if i not in used_a and j not in used_b:
            pairs.append((i, j))
            used_a.add(i)
            used_b.add(j)
    return pairs


def _reason(k: int, side: str, geometry: list[list[dict | None]], allowed: np.ndarray, others: list[Joint],
            rule: dict) -> dict:
    """Why joint k of one side has no match: no comparable joint, every comparable one fails a gate, or taken."""
    line = [geometry[k][j] for j in range(len(others))] if side == "a" else [geometry[i][k] for i in range(len(others))]
    ok = allowed[k] if side == "a" else allowed[:, k]
    if any(ok):
        taken = [others[j].part_id for j in np.flatnonzero(ok)]
        return {"reason_code": "taken", "reason": f"every allowed candidate (parts {taken}) matched a closer part",
                "nearest_part": taken[0], "nearest": None}
    candidates = [(match_cost(g, rule["scales"]), j, g) for j, g in enumerate(line) if g is not None]
    if not candidates:
        return {"reason_code": "no_comparable", "nearest_part": None, "nearest": None,
                "reason": "no joint of the same type and category in the other scan"}
    _, j, g = min(candidates, key=lambda c: c[0])
    failed = failed_gates(g, rule["gates"])
    reversed_axis = " (axis reversed)" if g["angle_deg"] > 90 else ""
    text = ", ".join(f"{name} {g[name]:.3g} > {rule['gates'][name]}" for name in failed)
    return {"reason_code": "gates", "reason": f"nearest comparable part {others[j].part_id} fails: {text}{reversed_axis}",
            "nearest_part": others[j].part_id, "nearest": {name: round(g[name], 4) for name in DISTANCES}}


def match_joints(joints_a: list[Joint], joints_b: list[Joint], rule: dict) -> tuple[list[dict], list[dict]]:
    """Match the joints of scan a with those of scan b (already carried into a's frame).

    Returns the matches (indices, distances, cost, second-best cost, ambiguity) and the unmatched joints with reasons.
    """
    n, m = len(joints_a), len(joints_b)
    geometry = [[joint_geometry(p, q, rule["signed_axis"]) if comparable(p, q, rule) else None for q in joints_b]
                for p in joints_a]
    allowed, cost = np.zeros((n, m), bool), np.full((n, m), np.inf)
    for i in range(n):
        for j in range(m):
            g = geometry[i][j]
            if g is not None and not failed_gates(g, rule["gates"]):
                allowed[i, j], cost[i, j] = True, match_cost(g, rule["scales"])
    pairs = _greedy(cost, allowed)
    matches = []
    for i, j in pairs:
        rivals = [cost[i, k] for k in range(m) if k != j and allowed[i, k]]
        rivals += [cost[k, j] for k in range(n) if k != i and allowed[k, j]]
        second = min(rivals) if rivals else None
        matches.append({"i": i, "j": j, **geometry[i][j], "cost": float(cost[i, j]),
                        "second_cost": None if second is None else float(second),
                        "ambiguous": second is not None and second - cost[i, j] < rule["ambiguity_margin"]})
    matched_a, matched_b = {i for i, _ in pairs}, {j for _, j in pairs}
    unmatched = [{"side": "a", "k": i, **_reason(i, "a", geometry, allowed, joints_b, rule)}
                 for i in range(n) if i not in matched_a]
    unmatched += [{"side": "b", "k": j, **_reason(j, "b", geometry, allowed, joints_a, rule)}
                  for j in range(m) if j not in matched_b]
    return matches, unmatched


def _vector(values: tuple[float, ...]) -> list[float]:
    return [round(v, 5) for v in values]


def match_row(scan_a: str, scan_b: str, p: Joint, q: Joint, match: dict, changed_rule: dict) -> dict:
    """One row of the part-pair table; q is scan b's joint carried into scan a's frame."""
    delta = q.state - p.state
    primary, secondary = changed_rule["primary"], changed_rule["secondary"]
    key = "rotation_rad" if p.joint_type == "rotation" else "translation_m"
    return {
        "scene": scene_of(scan_a), "scan_a": scan_a, "scan_b": scan_b, "part_a": p.part_id, "art_a": p.index,
        "part_b": q.part_id, "art_b": q.index, "label_a": p.label, "label_b": q.label, "category": p.category,
        "joint_type": p.joint_type, "unit": STATE_UNIT[p.joint_type], "frame": scan_a,
        "axis_a": _vector(p.axis), "origin_a": _vector(p.origin), "axis_b": _vector(q.axis), "origin_b": _vector(q.origin),
        "state_a": round(p.state, 6), "state_b": round(q.state, 6), "delta": round(delta, 6),
        "delta_readable": round(readable(p.joint_type, delta), 3), "readable_unit": READABLE_UNIT[p.joint_type],
        "closed_a": p.is_closed, "closed_b": q.is_closed, "range_a": [p.range_min, p.range_max],
        "range_b": [q.range_min, q.range_max], "parent_a": p.parent_label, "parent_b": q.parent_label,
        "object_a": p.object_label, "object_b": q.object_label,
        "changed": abs(delta) >= primary[key], "changed_secondary": abs(delta) >= secondary[key],
        "closed_flip": p.is_closed != q.is_closed,
        "angle_deg": round(match["angle_deg"], 3), "perp_m": round(match["perp_m"], 4),
        "along_m": round(match["along_m"], 4), "cost": round(match["cost"], 4),
        "second_cost": None if match["second_cost"] is None else round(match["second_cost"], 4),
        "ambiguous": match["ambiguous"],
    }


def unmatched_row(scan_a: str, scan_b: str, joint: Joint, entry: dict) -> dict:
    """One row of the unmatched table; `joint` is in its own scan's frame."""
    return {"scene": scene_of(scan_a), "scan_a": scan_a, "scan_b": scan_b, "side": entry["side"], "scan": joint.scan,
            "part": joint.part_id, "art": joint.index, "label": joint.label, "category": joint.category,
            "joint_type": joint.joint_type, "state": round(joint.state, 6), "closed": joint.is_closed,
            "object": joint.object_label, "reason_code": entry["reason_code"], "reason": entry["reason"],
            "nearest_part": entry["nearest_part"], "nearest": entry["nearest"]}


def check_sample(rows: list[dict], check: dict, dev_scenes: list[str]) -> list[dict]:
    """Part pairs for the hand check: `changed` changed and `unchanged` unchanged ones, drawn with the seed from scenes
    outside the development scenes, at most one per scan pair when `one_per_pair`; numbered from 1."""
    rng = random.Random(check["seed"])
    eligible = [r for r in rows if r["scene"] not in set(dev_scenes)]
    used, chosen = set(), []
    for want_changed, count in ((True, check["changed"]), (False, check["unchanged"])):
        pool = [r for r in eligible if r["changed"] == want_changed]
        rng.shuffle(pool)
        taken = 0
        for row in pool:
            pair = (row["scan_a"], row["scan_b"])
            if taken == count:
                break
            if check["one_per_pair"] and pair in used:
                continue
            chosen.append(row)
            used.add(pair)
            taken += 1
    return [{"row": k + 1, **row} for k, row in enumerate(chosen)]


def check_verdict(sample: list[dict], judged: list[dict], pass_share: float) -> dict:
    """Score the hand judgements of the check sample: a row counts as right only when judged "right"."""
    by_row = {j["row"]: j for j in judged}
    problems = []
    for row in sample:
        mark = by_row.get(row["row"])
        if mark is None:
            problems.append(f"row {row['row']} not judged")
        elif [mark[k] for k in ("scan_a", "part_a", "scan_b", "part_b")] != [row[k] for k in ("scan_a", "part_a", "scan_b", "part_b")]:
            problems.append(f"row {row['row']} judged for another part pair")
        elif mark["match"] not in ("right", "wrong", "unclear"):
            problems.append(f"row {row['row']}: match must be right, wrong or unclear")
    if problems:
        raise ValueError("; ".join(problems))
    marks = [by_row[row["row"]] for row in sample]
    right = sum(m["match"] == "right" for m in marks)
    share = right / len(sample) if sample else 0.0
    return {"rows": len(sample), "right": right, "share": round(share, 4), "pass_share": pass_share,
            "passed": bool(sample) and share >= pass_share,
            "wrong": [m["row"] for m in marks if m["match"] == "wrong"],
            "unclear": [m["row"] for m in marks if m["match"] == "unclear"],
            "state_judgement": dict(Counter(m.get("state", "not judged") for m in marks))}
