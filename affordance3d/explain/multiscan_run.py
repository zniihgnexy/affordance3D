"""Per-pair work of stage 2b (AFFO-74) on MultiScan: every method on one scan pair, the state change measured on the
meshes (a secondary truth), and the pair list.

The pair record is stage 2a's (`run.evaluate`) plus: which units have truth (`scored`; the tables use only these),
whether the pair is one of the misaligned pairs (left out of the main result), the frame counts, and per changed part
the change measured on the two meshes (`mesh_delta`, reported only, never used by G1):
    rotation     signed angle of the part's mesh centroid about the annotated axis (stage 1b's `measured_delta`)
    translation  shift along the axis of the part's front face: the 98th percentile of its mesh vertices along the
                 axis (stage 1b found the centroid method biased by about half: an opened drawer shows its sides)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from affordance3d.explain import run as R
from affordance3d.explain.multiscan_pair import Truth, load_ms_pair
from affordance3d.geometry import transform_points
from affordance3d.multiscan.annotations import Joint
from affordance3d.multiscan.mesh import part_points, read_mesh
from affordance3d.multiscan.pairset import changed_pairs, misaligned_pairs
from affordance3d.multiscan.state_audit import measured_delta


def _read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def pair_jobs(cfg: dict, root: Path) -> list[tuple[dict, list[dict]]]:
    """(scan-pair entry, its stage-1b part-pair rows) for every pair the config uses, in pair order."""
    folder = root / cfg["data"]["stage1_dir"]
    summary = _read(folder / "pair_summary.json")
    wanted = changed_pairs(summary) if cfg["data"]["pairs"] == "changed" else sorted(cfg["data"]["pairs"])
    entries = {e["pair"]: e for e in _read(folder / "scan_pairs.json")}
    rows: dict[tuple[str, str], list[dict]] = {}
    for row in _read(folder / "part_matches.json"):
        rows.setdefault((row["scan_a"], row["scan_b"]), []).append(row)
    return [(entries[p], rows.get((entries[p]["scan_a"], entries[p]["scan_b"]), [])) for p in wanted]


def misaligned(cfg: dict, root: Path) -> list[str]:
    summary = _read(root / cfg["data"]["stage1_dir"] / "pair_summary.json")
    return misaligned_pairs(summary, cfg["data"]["misaligned"]["max_unmatched_share"])


def front_shift(axis: np.ndarray, points_a: np.ndarray, points_b: np.ndarray, quantile: float) -> float | None:
    """Shift (m) along the axis of the part's front face, the `quantile` of its points along the axis, from a to b."""
    if len(points_a) == 0 or len(points_b) == 0:
        return None
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    return float(np.quantile(points_b @ u, quantile) - np.quantile(points_a @ u, quantile))


def _joint(row: dict) -> Joint:
    return Joint(scan=row["scan_a"], part_id=row["part_a"], index=row["art_a"], label=row["label_a"],
                 joint_type=row["joint_type"], origin=tuple(row["origin_a"]), axis=tuple(row["axis_a"]),
                 state=row["state_a"], range_min=row["range_a"][0], range_max=row["range_a"][1], is_closed=row["closed_a"],
                 parent_label=row["parent_a"], object_label=row["object_a"])


def mesh_deltas(truth: Truth, entry: dict, cfg: dict, root: Path) -> dict:
    """uid -> the change measured on the meshes (rad or m; None when it cannot be measured), changed scored parts."""
    data, m = root / cfg["data"]["scans_dir"], cfg["mesh_truth"]
    changed = [u for u in truth.units if u.uid in truth.scored and u.gt_delta is not None]
    if not changed:
        return {}
    mesh_a = read_mesh(data / entry["scan_a"] / f"{entry['scan_a']}.ply")
    mesh_b = read_mesh(data / entry["scan_b"] / f"{entry['scan_b']}.ply")
    to_a = np.asarray(entry["transform_b_to_a"], float)
    out = {}
    for unit in changed:
        row = truth.rows[unit.uid]
        pa = part_points(mesh_a, row["part_a"])
        own_b = part_points(mesh_b, row["part_b"])
        pb = transform_points(to_a, own_b) if len(own_b) else own_b
        if row["joint_type"] == "rotation":
            out[unit.uid] = measured_delta(_joint(row), pa, pb, m["min_radius_m"])["measured"]
        else:
            out[unit.uid] = front_shift(np.asarray(row["axis_a"]), pa, pb, m["front_quantile"])
    return out


def run_ms_pair(entry: dict, rows: list[dict], cfg: dict, root: Path) -> dict:
    started = time.time()
    pair, truth = load_ms_pair(entry, rows, cfg, root)
    record = R.evaluate(pair, cfg, time.time() - started)
    record.update(R._plain({"scored": sorted(truth.scored), "misaligned": entry["pair"] in set(misaligned(cfg, root)),
                            "frames": pair.meta["frames"], "mesh_delta": mesh_deltas(truth, entry, cfg, root),
                            "labelled_share": {"memory": float(np.mean(pair.memory.label > 0)),
                                               "observed": float(np.mean(pair.observed.label > 0))}}))
    return record
