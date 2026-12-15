"""The noise check of stage 2b (AFFO-74): one scan against itself, its even selected frames as the memory and its odd
frames as the new visit, so nothing changed by construction. Scan b is never read.

Two inputs:
    rendered  the run's input (depth rendered from the scan's own mesh), on scan a of every pair
    sensor    the scan's own LiDAR stream (ARKit confidence >= `min_confidence`, cut at `max_depth_m`; other pixels
              unknown, as holes in the rendered input), on the scans
              whose stream was downloaded; part labels and colours come from the rendered pixel on the same ray when
              it lies within `label_gap_m` of the sensor depth. The depth tolerance is set from this one: it is the
              only check on real depth measurements (the rendered check is the same mesh seen twice).
Per scan: the per-unit areas over the noise line (`run.consistency`; for sensor scans at every absolute tolerance of
`tolerance_grid_m`, the relative term kept); the depth disagreement e = (nearest depth in the other half's window at
the point's pixel) - (the point's depth) on a sample of projections, with the point's depth (described per depth bin,
not used by the rule); for sensor scans also the gap between sensor and rendered depth on the same pixels.

The rule (`choose_tolerance`): the smallest grid tolerance at which no unit of the sensor check is over the noise
line, stage 2a's line kept (20 cm^2 and 20% of what could be checked), as stage 2a's own check found (0 of 617
units). The line itself is not raised: at that tolerance it already lets no unit through; the units with large
vanished areas are large objects whose vanished share stays far below 20%. Appeared clusters are reported, not used:
in sensor depth they come from flying pixels, which rendered depth does not have.
A per-projection quantile of e is not the rule: ARKit depth has flying pixels at depth edges (p99 of e about 20 cm
on scene_00000_00) that the see-through test already discounts (two frames, more contradicting than confirming).
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from affordance3d.explain import run as R
from affordance3d.explain.evidence import subsample
from affordance3d.explain.multiscan_pair import (
    Scan,
    build_truth,
    chosen_frames,
    face_labels,
    scan_halves,
    unknown_as_unseen,
)
from affordance3d.explain.scene import Frames, build_cloud
from affordance3d.multiscan import streams as S
from affordance3d.multiscan.annotations import load_json
from affordance3d.multiscan.mesh import read_mesh
from affordance3d.multiscan.render import render


def disagreement(xyz: np.ndarray, frames: Frames, limit: int) -> np.ndarray:
    """(M, 2) rows (point depth, nearest window depth - point depth) over the projections of an even sample of at
    most `limit` points into every frame where they land inside the image with a surface in the window."""
    pts = xyz[subsample(len(xyz), limit)]
    _, h, w = frames.near.shape
    K = frames.K
    out = []
    for f, w2c in enumerate(frames.world_to_cam):
        cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = np.rint(K[0, 0] * cam[:, 0] / z + K[0, 2]), np.rint(K[1, 1] * cam[:, 1] / z + K[1, 2])
        ok = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        near = frames.near[f, v[ok].astype(int), u[ok].astype(int)]
        keep = np.isfinite(near)
        out.append(np.column_stack([z[ok][keep], near[keep] - z[ok][keep]]))
    return np.concatenate(out) if out else np.zeros((0, 2))


def _thin(rows: np.ndarray, limit: int) -> list:
    return np.round(rows[subsample(len(rows), limit)], 4).tolist()


def rendered_record(entry: dict, cfg: dict, root) -> dict:
    halves, truth = scan_halves(entry, cfg, root)
    record = R.consistency(entry["scan_a"], halves, truth.units, truth.unit_of_id, cfg)
    memory = build_cloud(*halves[0], cfg["input"]["voxel_m"])
    nc = cfg["noise_check"]
    record["disagreement"] = _thin(disagreement(memory.xyz, halves[1][0], nc["points"]), nc["samples"])
    return record


def _sensor_half(scan: Scan, indices: list[int], labels: dict, cfg: dict) -> tuple[tuple, dict]:
    inp, nc = cfg["input"], cfg["noise_check"]
    K_all, poses = scan.poses()
    K = S.depth_intrinsics(np.median(K_all[indices], axis=0))
    depth = S.depth_frames(scan.path(".depth.zlib"), indices)
    conf = S.confidence_frames(scan.path(".confidence.zlib"), indices)
    depth = np.where((depth > 0) & (depth < inp["max_depth_m"]) & (conf >= nc["min_confidence"]), depth, np.inf)
    mesh = read_mesh(scan.path(".ply"))
    shot = render(mesh, K, poses[indices], S.FRAME_SHAPE)
    both = np.isfinite(depth) & np.isfinite(shot.depth)
    near = both & (np.abs(depth - shot.depth) <= nc["label_gap_m"])
    ids = np.where(near, face_labels(mesh, labels)[np.maximum(shot.face, 0)], 0).astype(np.int32)
    gap = np.abs(depth - shot.depth)[both]
    tol = cfg["evidence"]["tol_abs_m"] + cfg["evidence"]["tol_rel"] * depth[both]
    stats = {"pixels": int(both.sum()), "sensor_only": int((np.isfinite(depth) & ~np.isfinite(shot.depth)).sum()),
             "gap_m": {f"p{q}": float(np.percentile(gap, q)) for q in (50, 90, 99)} if len(gap) else {},
             "gap_over_tolerance": float(np.mean(gap > tol)) if len(gap) else None}
    frames = unknown_as_unseen(K, poses[indices], depth.astype(np.float32), shot.rgb, cfg["evidence"]["window_px"])
    return (frames, depth.astype(np.float32), ids), stats


def with_tolerance(cfg: dict, tol_abs_m: float) -> dict:
    return {**cfg, "evidence": {**cfg["evidence"], "tol_abs_m": tol_abs_m}}


def sensor_record(scan_id: str, cfg: dict, root) -> dict:
    """The sensor check of one scan at every absolute tolerance of `noise_check.tolerance_grid_m`."""
    scan = Scan(root / cfg["data"]["scans_dir"], scan_id)
    annotation = load_json(scan.path(".annotations.json"))
    truth = build_truth(annotation, annotation, [])
    _, poses = scan.poses()
    chosen = chosen_frames(len(poses), cfg)
    halves, stats = zip(*[_sensor_half(scan, chosen[k::2], truth.labels_a, cfg) for k in (0, 1)])
    nc = cfg["noise_check"]
    grid = [{"tol_abs_m": t, **R.consistency(scan_id, list(halves), truth.units, truth.unit_of_id,
                                              with_tolerance(cfg, t))} for t in nc["tolerance_grid_m"]]
    memory = build_cloud(*halves[0], cfg["input"]["voxel_m"])
    return {"pair": scan_id, "grid": grid, "sensor_vs_rendered": list(stats),
            "disagreement": _thin(disagreement(memory.xyz, halves[1][0], nc["points"]), nc["samples"])}


def bin_quantiles(rows: np.ndarray, edges: list[float], quantile: float, occluded_m: float) -> list[dict]:
    """Per depth bin: samples (not plainly occluded) and the `quantile` of the disagreement."""
    out = []
    rows = rows[rows[:, 1] > -occluded_m] if len(rows) else rows
    for lo, hi in pairwise(edges):
        e = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi), 1] if len(rows) else np.zeros(0)
        out.append({"from_m": lo, "to_m": hi, "n": len(e),
                    "q": float(np.quantile(e, quantile)) if len(e) else None})
    return out


def choose_tolerance(sensor: list[dict], cfg: dict) -> dict:
    """The smallest grid tolerance at which no unit of the sensor check is over the config's noise line."""
    rows = []
    for k, t in enumerate(cfg["noise_check"]["tolerance_grid_m"]):
        records = [{"pair": r["pair"], **r["grid"][k]} for r in sensor]
        rows.append({"tol_abs_m": t, **R.summarise_noise(records, cfg)})
    ok = [r for r in rows if r["units_over_noise_line"] == 0]
    return {"grid": rows, "tol_abs_m": ok[0]["tol_abs_m"] if ok else None, "found": bool(ok)}


def summarise(rendered: list[dict], sensor: list[dict], cfg: dict) -> dict:
    """The rendered check at the config's values; the sensor check per grid tolerance and the rule's choice (and
    whether the config holds it)."""
    nc = cfg["noise_check"]
    out = {"rendered": R.summarise_noise(rendered, cfg) if rendered else None}
    if rendered:
        rows = np.concatenate([np.asarray(r["disagreement"]).reshape(-1, 2) for r in rendered])
        out["rendered"]["disagreement_bins"] = bin_quantiles(rows, nc["depth_bins_m"], nc["quantile"], nc["occluded_m"])
    if sensor:
        rows = np.concatenate([np.asarray(r["disagreement"]).reshape(-1, 2) for r in sensor])
        rule = choose_tolerance(sensor, cfg)
        # with a calibration section (stage 2c) the tolerance comes from the cross-scan calibration; this rule is
        # then reported only
        out["sensor"] = {"scans": [r["pair"] for r in sensor], "rule": rule,
                         "tolerance_set_by": "calibration" if "calibration" in cfg else "this rule",
                         "config_matches_rule": rule["tol_abs_m"] == cfg["evidence"]["tol_abs_m"],
                         "disagreement_bins": bin_quantiles(rows, nc["depth_bins_m"], nc["quantile"],
                                                            nc["occluded_m"]),
                         "sensor_vs_rendered": [s for r in sensor for s in r["sensor_vs_rendered"]]}
    return out
