"""The AR demo's window and its renderer (issue AFFO-38), on the Mac with MuJoCo's OpenGL renderer through GLFW.

A window of our own rather than MuJoCo's built-in viewer: that viewer keeps W, A, S, D, Q, E, V, H and R as its own
shortcuts (wireframe, shadows, reflection, ...), and the demo needs them for walking and switching. Keys (press):
V last visit / now, H overlay on / off, R back to the start view, Esc quit; held: W/A/S/D walk, Q/E down/up, Shift
faster; left mouse drag looks around. The same `Stage` renders offscreen for the recording and the check (record.py).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import glfw
import mujoco
import numpy as np

from affordance3d.arsim import overlay as O
from affordance3d.arsim.camera import View
from affordance3d.arsim.kitchen import Kitchen
from affordance3d.arsim.marks import Mark

FONT_SCALE = mujoco.mjtFontScale.mjFONTSCALE_100  # 150 draws text about 60 times slower on the M1 (2.5 ms per tag)
FPS_WINDOW_S = 1.0  # the frame rate shown is the mean over the last second
MAX_STEP_S = 0.1  # a frame after a stall (window dragged, menu open) walks at most this long


def gl_context(width: int, height: int, title: str, visible: bool):
    """A GLFW window (hidden for offscreen work) with its OpenGL context current; framebuffer = width x height pixels."""
    if not glfw.init():
        raise SystemExit("GLFW could not start (the demo needs the Mac's display)")
    glfw.window_hint(glfw.VISIBLE, glfw.TRUE if visible else glfw.FALSE)
    glfw.window_hint(glfw.COCOA_RETINA_FRAMEBUFFER, glfw.FALSE)  # 1280 x 720 pixels, not doubled on a Retina screen
    glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
    window = glfw.create_window(width, height, title, None, None)
    if not window:
        glfw.terminate()
        raise SystemExit("GLFW could not open a window")
    glfw.make_context_current(window)
    glfw.swap_interval(0)  # no vsync: the frame rate shown is what the renderer manages
    return window


class Stage:
    """MuJoCo scene, render context and options for one kitchen; draws a view with or without the marks."""

    def __init__(self, kitchen: Kitchen, marks: list[Mark], cfg: dict, width: int, height: int, offscreen: bool,
                 render_overrides: dict | None = None):
        self.kitchen, self.marks, self.cfg, self.width, self.height = kitchen, marks, cfg, width, height
        r = {**cfg["render"], **(render_overrides or {})}
        m = kitchen.model
        m.vis.global_.fovy = r["fovy_deg"]
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, width), max(m.vis.global_.offheight, height)
        if r.get("multisample") is not None:
            m.vis.quality.offsamples = int(r["multisample"])
        self.scene = mujoco.MjvScene(m, maxgeom=int(r["max_geoms"]))
        self.context = mujoco.MjrContext(m, FONT_SCALE)
        if offscreen:
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        for g in r["visible_groups"]:
            self.option.geomgroup[g] = 1
        self.option.sitegroup[:] = 0
        flags = mujoco.mjtRndFlag
        for flag, on in ((flags.mjRND_SHADOW, r["shadows"]), (flags.mjRND_REFLECTION, r["reflection"]),
                         (flags.mjRND_SKYBOX, r["skybox"])):
            self.scene.flags[flag] = int(bool(on))
        self.camera, self.perturb = mujoco.MjvCamera(), mujoco.MjvPerturb()
        self.rect = mujoco.MjrRect(0, 0, width, height)

    def draw(self, view: View, state: O.FrameState | None) -> None:
        """Render the kitchen as it is now in `kitchen.data`; marks and panels unless `state` is None."""
        view.camera(self.camera)
        mujoco.mjv_updateScene(self.kitchen.model, self.kitchen.data, self.option, self.perturb, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        if state is not None and state.overlay_on:
            O.add_marks(self.scene, self.marks, state.visit, self.cfg["overlay"])
        mujoco.mjr_render(self.rect, self.scene, self.context)
        if state is not None:
            O.draw_panels(self.context, view, self.marks, state, self.cfg["overlay"])

    def read(self) -> np.ndarray:
        rgb = np.empty((self.height, self.width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(rgb, None, self.rect, self.context)
        return np.flipud(rgb)


@dataclass
class Controls:
    """What the keys and the mouse have set so far."""

    view: View
    start: View
    visit: int = 1
    overlay_on: bool = True
    dragging: bool = False
    cursor: tuple[float, float] = (0.0, 0.0)
    frame_times: list[float] = field(default_factory=list)

    def look(self, dx: float, dy: float, cfg: dict) -> None:
        k = cfg["mouse_deg_per_px"]
        pitch = float(np.clip(self.view.pitch - dy * k, cfg["min_pitch_deg"], cfg["max_pitch_deg"]))
        self.view = replace(self.view, yaw=self.view.yaw - dx * k, pitch=pitch)

    def walk(self, window, dt: float, cfg: dict) -> None:
        held = {key: glfw.get_key(window, key) == glfw.PRESS for key in
                (glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D, glfw.KEY_Q, glfw.KEY_E,
                 glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT)}
        a = np.radians(self.view.yaw)
        ahead, right = np.array([np.cos(a), np.sin(a), 0.0]), np.array([np.sin(a), -np.cos(a), 0.0])
        move = (held[glfw.KEY_W] - held[glfw.KEY_S]) * ahead + (held[glfw.KEY_D] - held[glfw.KEY_A]) * right
        move = move + (held[glfw.KEY_E] - held[glfw.KEY_Q]) * np.array([0.0, 0.0, 1.0])
        speed = cfg["speed_mps"] * (cfg["fast_factor"] if held[glfw.KEY_LEFT_SHIFT] or held[glfw.KEY_RIGHT_SHIFT] else 1.0)
        if move.any():
            self.view = replace(self.view, eye=self.view.eye + speed * dt * move / np.linalg.norm(move))

    def fps(self) -> float | None:
        if len(self.frame_times) < 2:
            return None
        return (len(self.frame_times) - 1) / max(1e-6, self.frame_times[-1] - self.frame_times[0])


def _callbacks(window, controls: Controls, kitchen: Kitchen, cfg: dict) -> None:
    def on_key(win, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_V:
            controls.visit = 1 - controls.visit
            kitchen.set_visit(controls.visit)
        elif key == glfw.KEY_H:
            controls.overlay_on = not controls.overlay_on
        elif key == glfw.KEY_R:
            controls.view = controls.start

    def on_button(win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            controls.dragging = action == glfw.PRESS
            controls.cursor = glfw.get_cursor_pos(win)

    def on_cursor(win, x, y):
        if controls.dragging:
            controls.look(x - controls.cursor[0], y - controls.cursor[1], cfg["controls"])
        controls.cursor = (x, y)

    glfw.set_key_callback(window, on_key)
    glfw.set_mouse_button_callback(window, on_button)
    glfw.set_cursor_pos_callback(window, on_cursor)


def run_window(kitchen: Kitchen, marks: list[Mark], cfg: dict, start: View, title: str,
               route=None, seconds: float | None = None) -> dict:
    """The interactive window until Esc or closed. With `route` (t -> (view, visit)), the camera follows it for
    `seconds` instead of the keys and the window closes by itself: the frame rate test. Returns frame statistics."""
    width, height = cfg["render"]["width"], cfg["render"]["height"]
    window = gl_context(width, height, title, visible=True)
    stage = Stage(kitchen, marks, cfg, width, height, offscreen=False)
    controls = Controls(view=start, start=start)
    kitchen.set_visit(controls.visit)
    _callbacks(window, controls, kitchen, cfg)
    durations, began, last = [], time.perf_counter(), time.perf_counter()
    try:
        while not glfw.window_should_close(window):
            now = time.perf_counter()
            dt, last = min(now - last, MAX_STEP_S), now
            glfw.poll_events()
            if route is not None:
                if now - began > seconds:
                    break
                view, visit = route(now - began)
                controls.view = view
                if visit != controls.visit:
                    controls.visit = visit
                    kitchen.set_visit(visit)
            else:
                controls.walk(window, dt, cfg["controls"])
            controls.frame_times = [t for t in controls.frame_times if now - t <= FPS_WINDOW_S] + [now]
            stage.draw(controls.view, O.FrameState(width, height, controls.visit, controls.overlay_on,
                                                   controls.fps(), title))
            glfw.swap_buffers(window)
            durations.append(time.perf_counter() - now)
    finally:
        glfw.destroy_window(window)
        glfw.terminate()
    frames = np.array(durations[5:]) if len(durations) > 10 else np.array(durations)  # skip the warm-up frames
    total = float(frames.sum()) if len(frames) else 0.0
    return {"frames": len(frames), "seconds": round(total, 3), "fps_mean": round(len(frames) / total, 1) if total else None,
            "frame_ms_median": round(float(np.median(frames)) * 1e3, 2) if len(frames) else None,
            "frame_ms_p95": round(float(np.percentile(frames, 95)) * 1e3, 2) if len(frames) else None}
