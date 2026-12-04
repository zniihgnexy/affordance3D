"""The AR demo's drawing on top of MuJoCo's render (issue AFFO-38): marks as decor geoms in the 3D scene, their labels
and the text panels in screen space. The view and the frame (window or offscreen) are the caller's (viewer.py).

    add_marks(scene, marks, visit, cfg)       boxes, ghosts and arrows of one visit's view into an MjvScene
    draw_panels(context, view, frame_state)   labels at their projected anchors, state banner, list of changes,
                                              key hints, frame rate, and the "illustration" badge (always drawn)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import mujoco
import numpy as np

from affordance3d.arsim.camera import View, clear_of
from affordance3d.arsim.marks import Box, Mark

EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b).bit_count() == 1]  # cube corners by bits
OUTLINE_M = 0.006  # radius of a box's edges
EMISSION = 0.5  # marks stay bright whatever the kitchen's lighting
DARK = (0.06, 0.06, 0.07)
BADGE_RGB = (0.941, 0.894, 0.259)
PAD_PX = 6
BANNER_PAD_PX = 12
EDGE_PX = 8


def _new_geom(scene: mujoco.MjvScene) -> mujoco.MjvGeom | None:
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    return geom


def _init(geom: mujoco.MjvGeom, kind: int, rgba, size=None, pos=None) -> None:
    size = np.zeros(3) if size is None else np.asarray(size, float)
    pos = np.zeros(3) if pos is None else np.asarray(pos, float)
    mujoco.mjv_initGeom(geom, kind, size, pos, np.eye(3).ravel(),
                        np.asarray(rgba, np.float32))
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    geom.emission = EMISSION


def _segment(scene, kind: int, start: np.ndarray, end: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    geom = _new_geom(scene)
    if geom is not None:
        _init(geom, kind, rgba)
        mujoco.mjv_connector(geom, kind, radius, np.asarray(start, float), np.asarray(end, float))


def add_box(scene, box: Box, rgb: np.ndarray, fill_alpha: float, edge_alpha: float) -> None:
    """A translucent box with solid edges."""
    geom = _new_geom(scene)
    if geom is not None:
        _init(geom, mujoco.mjtGeom.mjGEOM_BOX, [*rgb, fill_alpha], (box.hi - box.lo) / 2, box.centre)
    corners = np.array([[(box.lo, box.hi)[(i >> k) & 1][k] for k in range(3)] for i in range(8)])
    for a, b in EDGES:
        _segment(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, corners[a], corners[b], OUTLINE_M, [*rgb, edge_alpha])


def add_arrow(scene, path: np.ndarray, rgb: np.ndarray, radius: float, head: float) -> None:
    """Capsules along the path, an arrow head on its last `head` metres."""
    total = np.cumsum(np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1)])
    cut = max(0.0, total[-1] - head)
    tip_start = np.array([np.interp(cut, total, path[:, k]) for k in range(3)])
    body = [p for p, s in zip(path, total) if s < cut] + [tip_start]
    for a, b in pairwise(body):
        _segment(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, a, b, radius, [*rgb, 1.0])
    _segment(scene, mujoco.mjtGeom.mjGEOM_ARROW, tip_start, path[-1], radius * 2.2, [*rgb, 1.0])


def add_marks(scene: mujoco.MjvScene, marks: list[Mark], visit: int, cfg: dict) -> None:
    """One visit's view of every mark; `cfg` is the config's `overlay`."""
    for mark in marks:
        rgb = np.asarray(cfg["colours"][mark.kind][:3], dtype=float)
        if mark.boxes[visit] is not None:
            add_box(scene, mark.boxes[visit], rgb, cfg["box_alpha"], 1.0)
        if mark.ghosts[visit] is not None:
            add_box(scene, mark.ghosts[visit], rgb, cfg["ghost_alpha"], 0.45)
        if mark.arrow is not None:
            add_arrow(scene, mark.arrow, rgb, cfg["arrow_radius_m"], cfg["arrow_head_m"])


def text_width(context: mujoco.MjrContext, text: str) -> int:
    widths = context.charWidth
    return int(sum(widths[ord(c)] if ord(c) < len(widths) else widths[ord("?")] for c in text))


def label(context, text: str, x: float, y: float, rgb, alpha: float = 0.92, text_rgb=DARK, pad: int = PAD_PX,
          bounds: tuple[int, int] | None = None) -> tuple[int, int, int, int]:
    """A filled tag with `text`, bottom-left corner at (x, y), kept inside `bounds` (width, height) when given;
    returns its rect (left, bottom, width, height). Normal font only: the big one costs about 3 ms per tag here."""
    width, height = text_width(context, text) + 2 * pad, context.charHeight + pad
    if bounds is not None:
        x = min(max(x, EDGE_PX), bounds[0] - width - EDGE_PX)
        y = min(max(y, EDGE_PX), bounds[1] - height - EDGE_PX)
    rect = (int(x), int(y), width, height)
    mujoco.mjr_label(mujoco.MjrRect(*rect), mujoco.mjtFont.mjFONT_NORMAL, text, *rgb, alpha, *text_rgb, context)
    return rect


@dataclass(frozen=True)
class FrameState:
    width: int
    height: int
    visit: int
    overlay_on: bool
    fps: float | None  # shown top right when given
    title: str  # top right


def draw_panels(context: mujoco.MjrContext, view: View, marks: list[Mark], state: FrameState, cfg: dict) -> None:
    """Everything in screen space, after mjr_render: the state banner and the list of changes (top left), the title and
    the "illustration" badge (top right, always), the key hints (bottom left), then the labels centred above their
    anchors, kept inside the frame and clear of those panels."""
    text, size = cfg["text"], (state.width, state.height)
    dark, white = (0.12, 0.13, 0.15), (1.0, 1.0, 1.0)
    panels = [label(context, text["state"][state.visit], EDGE_PX, state.height, dark, 0.85, white, pad=BANNER_PAD_PX,
                    bounds=size)]
    if state.overlay_on:
        y = panels[0][1] - 4 - context.charHeight - PAD_PX - 2
        panels.append(label(context, text["legend"], EDGE_PX, y, dark, 0.7, white))
        for mark in marks:
            y -= context.charHeight + PAD_PX + 2
            panels.append(label(context, mark.label, EDGE_PX, y, cfg["colours"][mark.kind][:3], 0.85))
    corner = state.title if state.fps is None else f"{state.title}   {state.fps:.0f} fps"
    panels.append(label(context, corner, state.width, state.height, dark, 0.7, white, bounds=size))
    panels.append(label(context, text["badge"], state.width, panels[-1][1] - context.charHeight - BANNER_PAD_PX - 4,
                        BADGE_RGB, 0.95, pad=BANNER_PAD_PX, bounds=size))
    keys = text["keys"] if state.overlay_on else text["keys"] + "   [overlay hidden]"
    panels.append(label(context, keys, EDGE_PX, EDGE_PX, dark, 0.7, white))
    if not state.overlay_on:
        return
    for mark in marks:
        notes = [(mark.label_at[state.visit], mark.label)] + ([mark.note] if mark.note and state.visit == 1 else [])
        for anchor, line in notes:
            at = view.project(anchor, *size)
            if at is None:
                continue
            width, height = text_width(context, line) + 2 * PAD_PX, context.charHeight + PAD_PX
            x = min(max(at[0] - width / 2, EDGE_PX), state.width - width - EDGE_PX)
            y = min(max(at[1], EDGE_PX), state.height - height - EDGE_PX)
            rect = clear_of((int(x), int(y), width, height), panels, state.height)
            label(context, line, rect[0], rect[1], cfg["colours"][mark.kind][:3])
