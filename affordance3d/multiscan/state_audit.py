"""What MultiScan's `state` means, checked on the data instead of read from the documentation.

Two kinds of evidence:
- `field_checks`, over every joint of every scan: is rangeMin 0, is the state inside [rangeMin, rangeMax], does
  isClosed agree with "state < 0.1", is a closed part's state exactly 0, and do open parts have a negative rangeMin
  (as they would if the range were relative to the current state, as the documentation says)?
- `measured_delta`, on the meshes of a matched part in two scans: how far the part's centroid turned about (or slid
  along) the annotated axis. If the state is the joint coordinate measured from the closed pose in radians or metres,
  with the right-hand rule about the annotated axis, this equals state_b - state_a.
"""

from __future__ import annotations

import math

import numpy as np

from affordance3d.multiscan.annotations import JOINT_TYPES, Joint, readable

TOLERANCE = 1e-9
EXAMPLES = 10


def quantiles(values: list[float], points: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)) -> dict:
    """Quantiles of a list ({} when empty), keyed by the percentage."""
    if not values:
        return {}
    return {f"p{round(q * 100)}": round(float(np.quantile(values, q)), 4) for q in points}


def _count(joints: list[Joint], test) -> tuple[int, list[str]]:
    failing = [j for j in joints if not test(j)]
    return len(joints) - len(failing), [f"{j.scan}:{j.part_id}:{j.label} state={j.state:.4g} range=[{j.range_min:.4g}, "
                                        f"{j.range_max:.4g}] closed={j.is_closed}" for j in failing[:EXAMPLES]]


def field_checks(joints: list[Joint], closed_threshold: float) -> dict:
    """Per articulation type: how many joints pass each check, with up to ten failing examples per check."""
    out = {}
    for joint_type in JOINT_TYPES:
        group = [j for j in joints if j.joint_type == joint_type]
        open_parts = [j for j in group if not j.is_closed]
        closed_parts = [j for j in group if j.is_closed]
        checks = {
            "range_min_is_zero": (group, lambda j: abs(j.range_min) <= TOLERANCE),
            "state_inside_range": (group, lambda j: j.range_min - TOLERANCE <= j.state <= j.range_max + TOLERANCE),
            "closed_flag_is_state_below_threshold": (group, lambda j: j.is_closed == (j.state < closed_threshold)),
            "closed_parts_have_state_zero": (closed_parts, lambda j: abs(j.state) <= TOLERANCE),
            "open_parts_have_range_min_zero": (open_parts, lambda j: abs(j.range_min) <= TOLERANCE),
        }
        result = {"joints": len(group), "open": len(open_parts), "closed": len(closed_parts)}
        for name, (members, test) in checks.items():
            passed, examples = _count(members, test)
            result[name] = {"of": len(members), "pass": passed, "fail_examples": examples}
        result["range_max_readable"] = quantiles([readable(joint_type, j.range_max) for j in group])
        result["open_state_readable"] = quantiles([readable(joint_type, j.state) for j in open_parts])
        out[joint_type] = result
    return out


def measured_delta(joint_a: Joint, points_a: np.ndarray, points_b: np.ndarray, min_radius_m: float) -> dict:
    """How far the part moved between the scans, measured on its mesh vertices (both sets in scan a's frame).

    Rotation: signed angle (rad, right-hand rule about joint_a's axis) from the centroid of a to that of b, both taken
    relative to the axis line. Translation: displacement of the centroid along the axis (m). `measured` is None when
    a scan has no vertices of the part or, for a rotation, the centroid lies within `min_radius_m` of the axis.
    """
    if len(points_a) == 0 or len(points_b) == 0:
        return {"measured": None, "why": "no mesh faces of the part in a scan"}
    u, origin = np.asarray(joint_a.axis), np.asarray(joint_a.origin)
    centre_a, centre_b = points_a.mean(axis=0), points_b.mean(axis=0)
    if joint_a.joint_type == "translation":
        return {"measured": float((centre_b - centre_a) @ u), "why": None}
    arm_a, arm_b = centre_a - origin, centre_b - origin
    arm_a, arm_b = arm_a - (arm_a @ u) * u, arm_b - (arm_b @ u) * u
    radius_a, radius_b = float(np.linalg.norm(arm_a)), float(np.linalg.norm(arm_b))
    if min(radius_a, radius_b) < min_radius_m:
        return {"measured": None, "why": f"centroid within {min_radius_m} m of the axis", "radius_m": [radius_a, radius_b]}
    angle = math.atan2(float(u @ np.cross(arm_a, arm_b)), float(arm_a @ arm_b))
    return {"measured": angle, "why": None, "radius_m": [round(radius_a, 4), round(radius_b, 4)]}


def agreement(joint_type: str, annotated_delta: float, measured: float, tolerance: dict) -> dict:
    """Difference between the measured and the annotated change, and whether it is within tolerance."""
    error = measured - annotated_delta
    if joint_type == "rotation":
        error = math.atan2(math.sin(error), math.cos(error))
        limit = math.radians(tolerance["rotation_deg"])
    else:
        limit = tolerance["translation_m"]
    return {"error": error, "error_readable": round(readable(joint_type, error), 3), "within": abs(error) <= limit,
            "sign_agrees": abs(annotated_delta) > 0 and math.copysign(1, measured) == math.copysign(1, annotated_delta)}
