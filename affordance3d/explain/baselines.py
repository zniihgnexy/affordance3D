"""The three baselines, on the same residual as the ladder (same see-through test, same noise line, same memory
segmentation). None of them knows how a part can move.

    latest     Latest frame wins: what visit 2 sees through is deleted, what it newly sees is added. A memory unit
               mostly gone is deleted; every appeared cluster is an addition.
    triad      Appearance three-way, GEMS-style (arXiv 2610.33158; code not released, reproduced from the paper):
               changed regions are split by depth into added (new surface in front), removed (old surface gone)
               and modified (same depth, other appearance). Per memory unit: removed if mostly gone, else modified
               if enough of it vanished or changed colour, else unchanged; appeared clusters are added.
    scenediff  SceneDiff's classification rule (arXiv 2512.16908, github.com/yuqunw/scene_diff, MIT). Its original
               needs Pi3, SAM ViT-H and DINOv3 ViT-H+ on a GPU (and a DINOv3 licence request), so the rule is
               REPRODUCED here, not the original run: changed objects are detected in each visit separately (memory
               units with enough vanished or recoloured area; appeared clusters), then a visit-1 detection and a
               visit-2 detection with appearance similarity above the threshold (0.7, as its
               object_similarity_threshold) are the same object moved; unpaired ones are removed or added. A colour
               histogram stands in for DINOv3 features, and the ground-truth memory segments for SAM regions.
"""

from __future__ import annotations

import numpy as np

from affordance3d.explain.residual import (
    CODE_ADDED,
    CODE_MOVED,
    CODE_NONE,
    MODIFIED,
    MOVED,
    REMOVED,
    UNCHANGED,
    UNOBSERVED,
    Residual,
    Result,
    above_noise,
    removable,
    report_added,
    unobserved,
)
from affordance3d.explain.scene import Pair

METHODS = ("latest", "triad", "scenediff")


def _memory_labels(res: Residual, cfg: dict, modified: bool) -> dict:
    out = {}
    for uid in sorted(res.in_memory):
        stats = res.stats[uid]
        if unobserved(stats, cfg):
            out[uid] = UNOBSERVED
        elif removable(stats, cfg):
            out[uid] = REMOVED
        elif modified and above_noise(stats.vanished + stats.recoloured, stats.observed, cfg):
            out[uid] = MODIFIED
        else:
            out[uid] = UNCHANGED
    return out


def latest(pair: Pair, res: Residual, cfg: dict) -> Result:
    obs_code = np.full(len(res.appeared), CODE_NONE, np.int8)
    added = report_added(pair, res, res.appeared, cfg, obs_code)
    return Result(units={k: {"label": v, "via": "latest"} for k, v in _memory_labels(res, cfg, False).items()},
                  obs_code=obs_code, added=added)


def triad(pair: Pair, res: Residual, cfg: dict) -> Result:
    obs_code = np.full(len(res.appeared), CODE_NONE, np.int8)
    added = report_added(pair, res, res.appeared, cfg, obs_code)
    return Result(units={k: {"label": v, "via": "triad"} for k, v in _memory_labels(res, cfg, True).items()},
                  obs_code=obs_code, added=added)


def colour_histogram(rgb: np.ndarray, bins: int) -> np.ndarray:
    cells = np.clip((rgb / 256.0 * bins).astype(np.int64), 0, bins - 1)
    hist = np.bincount((cells[:, 0] * bins + cells[:, 1]) * bins + cells[:, 2], minlength=bins ** 3).astype(float)
    return hist / max(hist.sum(), 1.0)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Histogram intersection of two normalised histograms (1: same colour distribution)."""
    return float(np.minimum(a, b).sum())


def scenediff(pair: Pair, res: Residual, cfg: dict) -> Result:
    sd = cfg["baselines"]["scenediff"]
    labels = _memory_labels(res, cfg, True)
    detected = [uid for uid, lab in labels.items() if lab in (REMOVED, MODIFIED)]
    obs_code = np.full(len(res.appeared), CODE_NONE, np.int8)
    clusters = report_added(pair, res, res.appeared, cfg, obs_code)
    hist_v1 = {uid: colour_histogram(pair.memory.rgb[res.mem_uid == uid], sd["histogram_bins"]) for uid in detected}
    hist_v2 = [colour_histogram(pair.observed.rgb[g], sd["histogram_bins"]) for g in clusters]
    scored = sorted(((similarity(hist_v1[uid], h2), uid, k) for uid in detected for k, h2 in enumerate(hist_v2)),
                    key=lambda t: (-t[0], t[1], t[2]))
    paired_v1, paired_v2 = set(), set()
    for sim, uid, k in scored:
        if sim <= sd["appearance_similarity"] or uid in paired_v1 or k in paired_v2:
            continue
        paired_v1.add(uid)
        paired_v2.add(k)
        labels[uid] = MOVED
        obs_code[clusters[k]] = CODE_MOVED
    for uid in detected:
        if uid not in paired_v1:
            labels[uid] = REMOVED
    added = [g for k, g in enumerate(clusters) if k not in paired_v2]
    for g in added:
        obs_code[g] = CODE_ADDED
    return Result(units={k: {"label": v, "via": "scenediff"} for k, v in labels.items()}, obs_code=obs_code,
                  added=added)
