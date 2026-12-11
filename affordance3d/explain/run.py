"""Per-pair work of the stage-2a entrypoint: every method on one pair, and the self-consistency noise check.

The noise check compares a visit with itself (its even frames as the memory, its odd frames as the new visit), so
there is no change by construction: whatever crosses the noise line there is noise. It reads visit 1 only and never
compares the two visits, so it can run before the predictions are committed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from affordance3d.explain import baselines as B
from affordance3d.explain import ladder as L
from affordance3d.explain import metrics as M
from affordance3d.explain.evidence import see_through, status
from affordance3d.explain.residual import big_clusters, prepare
from affordance3d.explain.scene import Pair, build_cloud, build_units, load_frames, load_pair, unit_index

RUNNERS = {"ladder": lambda p, r, c: L.explain(p, r, c),
           "oracle": lambda p, r, c: L.explain(p, r, c, oracle=True),
           "latest": B.latest, "triad": B.triad, "scenediff": B.scenediff}


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    return x


def run_pair(pair_dir: Path, cfg: dict) -> dict:
    started = time.time()
    pair = load_pair(pair_dir, cfg)
    return evaluate(pair, cfg, time.time() - started)


def evaluate(pair: Pair, cfg: dict, load_s: float) -> dict:
    """Every method of the config on one loaded pair: per-unit records, reported additions, timing."""
    loaded = time.time()
    res = prepare(pair, cfg)
    prepared = time.time()
    methods, timing = {}, {"load_s": load_s, "residual_s": prepared - loaded}
    for name in cfg["methods"]:
        t0 = time.time()
        result = RUNNERS[name](pair, res, cfg)
        timing[f"{name}_s"] = time.time() - t0
        methods[name] = {"units": M.unit_records(pair, res, result, cfg), "added": M.added_records(res, result),
                         "decisions": result.units}
    va = res.voxel_area
    return _plain({"pair": pair.name, "methods": methods, "timing": timing,
                   "points": {"memory": len(pair.memory.xyz), "observed": len(pair.observed.xyz)},
                   "residual": {"vanished_m2": va * float(res.mem.contradicted.sum()),
                                "appeared_m2": va * float(res.appeared.sum())}})


def self_consistency(pair_dir: Path, cfg: dict) -> dict:
    """Visit 1 against itself: even frames as the memory, odd frames as the new visit."""
    inp, ev = cfg["input"], cfg["evidence"]
    meta = json.loads((pair_dir / "meta.json").read_text())
    n = meta["visits"][0]["frames"]
    halves = [load_frames(pair_dir / "visit_0", inp["stride"], list(range(k, n, 2)), ev["window_px"],
                          inp["max_depth_m"]) for k in (0, 1)]
    units, unit_of_id = build_units(meta)
    return consistency(meta["pair"], halves, units, unit_of_id, cfg)


def consistency(name: str, halves: list, units: tuple, unit_of_id: dict, cfg: dict) -> dict:
    """The noise check on two halves of one visit, each (Frames, depth, instance ids): per unit the area of the first
    half's memory that the second half sees through (or sees in another colour), and the appeared clusters."""
    inp, ev = cfg["input"], cfg["evidence"]
    clouds = [build_cloud(f, d, m, inp["voxel_m"]) for f, d, m in halves]
    va = inp["voxel_m"] ** 2
    mem = status(see_through(clouds[0].xyz, clouds[0].rgb, halves[1][0], ev), ev)
    obs = status(see_through(clouds[1].xyz, clouds[1].rgb, halves[0][0], ev), ev)
    uid = unit_index(clouds[0].label, unit_of_id)
    per_unit = []
    for u in units:
        own = uid == u.uid
        observed = va * float(np.sum(own & mem.informative))
        if observed > 0:
            per_unit.append({"uid": u.uid, "observed": observed, "vanished": va * float(np.sum(own & mem.contradicted)),
                             "recoloured": va * float(np.sum(own & mem.colour_bad))})
    appeared = big_clusters(clouds[1].xyz, np.flatnonzero(obs.contradicted), cfg["ladder"]["cluster_radius_m"], 0.0,
                            va)
    return _plain({"pair": name, "units": per_unit, "appeared_clusters_m2": sorted(va * len(g) for g in appeared)})


def summarise_noise(records: list[dict], cfg: dict) -> dict:
    area, fraction = cfg["noise_line"]["area_m2"], cfg["noise_line"]["fraction"]
    units = [u for r in records for u in r["units"]]
    over = [u for u in units if u["vanished"] >= area and u["vanished"] >= fraction * u["observed"]]
    changed = [u for u in units if u["vanished"] + u["recoloured"] >= area and
               u["vanished"] + u["recoloured"] >= fraction * u["observed"]]
    clusters = [a for r in records for a in r["appeared_clusters_m2"]]
    return {"pairs": len(records), "units": len(units), "units_over_noise_line": len(over),
            "units_changed_over_noise_line": len(changed),
            "vanished_m2_p99": float(np.percentile([u["vanished"] for u in units], 99)) if units else None,
            "appeared_clusters": len(clusters), "appeared_clusters_over_noise_line": sum(a >= area for a in clusters),
            "largest_appeared_cluster_m2": max(clusters, default=0.0)}
