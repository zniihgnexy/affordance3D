"""Projection self-checks of the guidance stills against MuJoCo itself (scripts/make_ar_guidance.py --stage check).
Needs MuJoCo and OpenCV: runs in the Mac env "affordance3d-arsim".

box_silhouette   MuJoCo draws an opaque 3D box alone (every kitchen geom hidden) from the same camera; its pixels are
                 compared with the polygon our projection gives for the box's 8 corners (IoU, bounding boxes)
part_mask        a grid of mj_ray rays finds the pixels where the part's own visible geoms are the first hit; the share
                 of them inside the projected aabb hull, and the bounding boxes of the two
ray_at           a ray through the projected pixel of a drawn 3D point hits the expected part, near that point
Tolerances: the config's `check` section; `verdict` turns the numbers into pass / fail per check.
"""

from __future__ import annotations

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from report.ar_guidance import Box, Cam, box_corners
from report.ar_guidance_draw import Canvas


def hull_mask(px_xy: np.ndarray, width: int, height: int, supersample: int) -> np.ndarray:
    """Boolean mask of the convex hull of projected points (pixel i covers [i, i+1])."""
    hull = cv2.convexHull(np.asarray(px_xy, np.float32)).reshape(-1, 2)
    img = Image.new("L", (width * supersample, height * supersample), 0)
    ImageDraw.Draw(img).polygon([(float(x) * supersample, float(y) * supersample) for x, y in hull], fill=255)
    return np.asarray(img.resize((width, height), Image.BOX)) > 127


def bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    return None if len(xs) == 0 else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def box_silhouette(stage, cam: Cam, box: Box, cfg: dict) -> dict:
    """Silhouette of an opaque MuJoCo box (nothing else drawn) against the hull of our projected corners."""
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    saved = stage.option.geomgroup.copy()
    stage.option.geomgroup[:] = 0  # kitchen hidden: only decor geoms are drawn

    def render(with_box: bool) -> np.ndarray:
        cam.view.camera(stage.camera)
        mujoco.mjv_updateScene(stage.kitchen.model, stage.kitchen.data, stage.option, stage.perturb, stage.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, stage.scene)
        if with_box:  # a filled box only (no edge capsules: their radius would widen the silhouette)
            geom = stage.scene.geoms[stage.scene.ngeom]
            stage.scene.ngeom += 1
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, (hi - lo) / 2, (lo + hi) / 2, np.eye(3).ravel(),
                                np.array([1, 0, 1, 1], np.float32))
            geom.category, geom.emission = mujoco.mjtCatBit.mjCAT_DECOR, 1.0
        mujoco.mjr_render(stage.rect, stage.scene, stage.context)
        return stage.read()

    try:
        empty, with_box = render(False), render(True)
    finally:
        stage.option.geomgroup[:] = saved
    mine = np.abs(with_box.astype(int) - empty.astype(int)).sum(axis=2) > cfg["box_diff_threshold"]
    ours = hull_mask(cam.project(box_corners(lo, hi))[:, :2], cam.width, cam.height, cfg["hull_supersample"])
    inter, union = int((mine & ours).sum()), int((mine | ours).sum())
    return {"iou": round(inter / union, 4), "mujoco_bbox": bbox(mine), "projected_bbox": bbox(ours),
            "mujoco_px": int(mine.sum()), "projected_px": int(ours.sum())}


def _ray(kitchen, cam: Cam, x: float, y: float) -> tuple[int, float]:
    """(geom id, distance) of the first visual (group 1) geom on the ray through pixel (x, y); (-1, -1) for none."""
    groups = np.zeros(6, np.uint8)
    groups[1] = 1
    geomid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(kitchen.model, kitchen.data, cam.eye.astype(np.float64), cam.ray(x, y).astype(np.float64),
                         groups, 1, -1, geomid)
    return (int(geomid[0]), float(dist)) if dist >= 0 else (-1, -1.0)


def part_mask(kitchen, cam: Cam, geoms: np.ndarray, box: Box, cfg: dict) -> dict:
    """Where rays first hit the part's visible geoms, against the projected aabb of that part."""
    step, ids = cfg["grid_step_px"], set(int(g) for g in geoms)
    hits = np.zeros((cam.height // step, cam.width // step), bool)
    for j in range(hits.shape[0]):
        for i in range(hits.shape[1]):
            hits[j, i] = _ray(kitchen, cam, (i + 0.5) * step, (j + 0.5) * step)[0] in ids
    hull = hull_mask(cam.project(box_corners(*box))[:, :2], cam.width, cam.height, cfg["hull_supersample"])
    grid = np.argwhere(hits)
    inside = int(sum(hull[min(int((j + 0.5) * step), cam.height - 1), min(int((i + 0.5) * step), cam.width - 1)]
                     for j, i in grid))
    found = None if len(grid) == 0 else [int(grid[:, 1].min() * step), int(grid[:, 0].min() * step),
                                         int((grid[:, 1].max() + 1) * step), int((grid[:, 0].max() + 1) * step)]
    return {"part_pixels_sampled": len(grid), "share_inside_projected_aabb": round(inside / max(len(grid), 1), 4),
            "part_mask_bbox": found, "projected_aabb_bbox": bbox(hull), "grid_step_px": step}


def ray_at(kitchen, cam: Cam, point: np.ndarray, geoms: np.ndarray) -> dict:
    """Ray through the projected pixel of a 3D point: does it hit the part, and how far from the point?"""
    x, y, depth = cam.project(point)[0]
    geom, dist = _ray(kitchen, cam, x, y)
    hit = cam.eye + cam.ray(x, y) * dist if dist >= 0 else None
    return {"pixel": [round(float(x), 2), round(float(y), 2)], "depth_m": round(float(depth), 4),
            "hit_geom": mujoco.mj_id2name(kitchen.model, mujoco.mjtObj.mjOBJ_GEOM, geom) if geom >= 0 else None,
            "hits_expected_part": bool(geom in set(int(g) for g in geoms)),
            "hit_point": None if hit is None else [round(float(v), 4) for v in hit],
            "hit_minus_point_m": None if hit is None else round(float(np.linalg.norm(hit - point)), 4)}


def verdict(name: str, result: dict, cfg: dict) -> bool:
    """Pass / fail of one check by its kind (the name starts with box_, part_mask_ or ray_)."""
    if name.startswith("box_"):
        return result["iou"] >= cfg["min_box_iou"]
    if name.startswith("part_mask_"):
        return result["share_inside_projected_aabb"] >= cfg["min_part_inside"]
    miss = result["hit_minus_point_m"]
    return bool(result["hits_expected_part"] and miss is not None and miss <= cfg["max_ray_miss_m"])


def debug_image(render: Image.Image, cam: Cam, box: Box, style: dict, font_files) -> Image.Image:
    """The plain render with the projected box (magenta) and its corners (yellow rings): to look at when a check fails."""
    cv = Canvas(cam, style, font_files)
    for x, y, _ in cv.wire_box(*box, cv.rgb("debug_box"), 2.5):
        cv.d.ellipse([(x - 6) * cv.ss, (y - 6) * cv.ss, (x + 6) * cv.ss, (y + 6) * cv.ss], outline=(*cv.rgb("debug_corner"), 255),
                     width=4)
    return cv.composite(render)
