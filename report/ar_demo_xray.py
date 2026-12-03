"""Clip 2 of the AR demo (issue AFFO-37), see-through memory: a door that was open last time and is closed now. On the
closed door, what the first visit saw behind it (carried over with its depth into the "now" view) is laid over it, with
the objects seen in there named. Illustration only: from the simulator's truth (masks, depth, poses), not a method.
Made by scripts/make_ar_demo.py with configs/report/ar_demo_xray.yaml; the slide is the one of clip 1
(report/ar_demo_draw.py).
"""

from __future__ import annotations

import cv2
import numpy as np

from affordance3d.frames import Frame
from affordance3d.geometry import backproject_pixels, project
from report import ar_demo_draw as D
from report import ar_demo_scene as S


def behind(frame_0: Frame, mask_0: np.ndarray, frame_1: Frame, mask_1: np.ndarray, door: int, depth_tol: float,
           close_px: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the "last time" frame saw behind the door's surface in the "now" frame: every first-visit pixel (the door
    itself aside) carried into the now view that lands on the door and lies farther than it. Nearest point wins.
    Returns (RGB image, mask, instance id per pixel; 0 where nothing)."""
    h, w = frame_1.image_hw
    image, seen, ids = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool), np.zeros((h, w), np.int32)
    rows, cols = np.nonzero((mask_0 != door) & (frame_0.depth_m > 0))
    points, valid = backproject_pixels(frame_0, np.stack([cols, rows], axis=1).astype(float))
    rows, cols = rows[valid], cols[valid]
    uv, z, inside = project(points[valid], frame_1)
    u, v = np.rint(uv[inside]).astype(int).T if inside.any() else (np.zeros(0, int), np.zeros(0, int))
    z, rows, cols = z[inside], rows[inside], cols[inside]
    keep = (mask_1[v, u] == door) & (z > frame_1.depth_m[v, u] + depth_tol)
    order = np.argsort(-z[keep])  # far first, so the nearest point is written last
    u, v, rows, cols = u[keep][order], v[keep][order], rows[keep][order], cols[keep][order]
    image[v, u] = frame_0.rgb[rows, cols]
    ids[v, u] = mask_0[rows, cols]
    seen[v, u] = True
    if close_px > 0:
        kernel = np.ones((close_px, close_px), np.uint8)
        filled = (cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0) & (mask_1 == door)
        image = np.where((filled & ~seen)[..., None], cv2.dilate(image, kernel), image)
        seen = filled
    return image, seen, ids


def doors(pair: S.Pair, min_open: float) -> list[dict]:
    """Doors (revolute) open at least `min_open` of their range last time and closed now."""
    found = []
    for change in pair.meta["changes"]:
        if change["category"] != "articulation":
            continue
        part = pair.part(change["target"])
        before, after = (v["open_fraction"] for v in part["visits"])
        if part["joint_type"] == "revolute" and before >= min_open and after == 0:
            found.append(part)
    return found


def contents(pair: S.Pair, ids: np.ndarray, min_pixels: int, names: dict) -> list[str]:
    """Names of the objects seen behind the door (at least `min_pixels` of the carried-over pixels)."""
    first_object = len(pair.meta["parts"]) + 1
    counts = np.bincount(ids.ravel(), minlength=first_object + len(pair.meta["objects"]))
    return [S.object_name(o["category"], names) for o in pair.meta["objects"] if counts[o["id"]] >= min_pixels]


def choose_xray_view(pair: S.Pair, door: dict, config: dict) -> tuple[int, int]:
    """(now frame, carried-over pixels): of the `candidates` frames where the door is seen most in both visits, the
    one where most of what was behind it is carried over."""
    x, view = config["xray"], config["view"]
    v0, v1 = pair.visits
    nearest = [S.nearest_pose(v0.poses, pose, view["metres_per_rad"]) for pose in v1.poses]
    both = np.array([min(v1.pixels[i, door["id"]], v0.pixels[j, door["id"]]) for i, j in enumerate(nearest)])
    best = (0, -1)
    for i in np.argsort(-both)[: x["candidates"]]:
        (f0, m0), (f1, m1) = v0.frame(nearest[i]), v1.frame(int(i))
        coverage = int(behind(f0, m0, f1, m1, door["id"], config["style"]["depth_tol_m"], 0)[1].sum())
        if coverage > best[1]:
            best = (int(i), coverage)
    return best


def xray_mark(pair: S.Pair, door: dict, inside: list[str], config: dict) -> S.Mark:
    text = config["text"]
    title = text["xray_title"].format(part=S.part_name(door, config["names"]["parts"]))
    detail = text["xray_inside"].format(items="、".join(inside)) if inside else text["xray_empty"]
    return S.Mark(door["name"], "xray", door["id"], title, detail)


def xray_panel(pair: S.Pair, mark: S.Mark, views: tuple, painter: D.Painter, reveal: float) -> tuple[np.ndarray, list]:
    """The "now" frame with the closed door outlined and, fading in, what was behind it last time."""
    (frame_0, mask_0), (frame_1, mask_1) = views
    st = painter.config["style"]
    image = frame_1.rgb.copy()
    if reveal < 0:
        return image, []
    seen_image, seen = behind(frame_0, mask_0, frame_1, mask_1, mark.instance, st["depth_tol_m"], st["close_px"])[:2]
    a = painter.config["xray"]["alpha"] * D.ramp(reveal, st["arrow_start_s"], st["arrow_s"])
    image[seen] = (image[seen] * (1 - a) + seen_image[seen] * a).astype(np.uint8)
    bgr = np.ascontiguousarray(image[..., ::-1])
    door = mask_1 == mark.instance
    D.highlight(bgr, door, painter.colour("xray"), 0.0, st["grow_px"])
    if seen.any():
        D.dashed_outline(bgr, seen, painter.colour("xray"), 2, st["dash_px"])
    tags = [(mark, D.top_centre(door))] if door.any() and reveal >= st["tag_start_s"] else []
    blocked = [tuple(st["reserved_box"]), D.box_of(door)] if door.any() else [tuple(st["reserved_box"])]
    return D.draw_tags(bgr[..., ::-1], tags, blocked, painter), [m.key for m, _ in tags]
