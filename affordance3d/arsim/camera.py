"""The AR demo's camera and screen math, without MuJoCo (issue AFFO-38; tested): a free camera looking from an eye with
a yaw and a pitch, projection of world points to pixels, the fixed route through keyframes, the camera of a stage-1a
pose, PSNR, and moving a label clear of the fixed panels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_PIXEL = 255.0


@dataclass(frozen=True)
class View:
    """A free camera: eye, yaw and pitch in degrees (MuJoCo's azimuth and elevation), vertical field of view."""

    eye: np.ndarray
    yaw: float
    pitch: float
    fovy: float

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(forward, up, right) as MuJoCo's free camera (mjv_cameraFrame)."""
        a, e = np.radians(self.yaw), np.radians(self.pitch)
        forward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        up = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
        return forward, up, np.cross(forward, up)

    def camera(self, cam) -> None:
        """Set a mujoco.MjvCamera to this view (free camera one metre in front of the eye)."""
        import mujoco

        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self.eye + self.axes()[0]
        cam.distance, cam.azimuth, cam.elevation = 1.0, self.yaw, self.pitch

    def project(self, point: np.ndarray, width: int, height: int) -> tuple[float, float] | None:
        """Pixel (x from the left, y from the bottom) of a world point; None behind the camera or outside the frame."""
        forward, up, right = self.axes()
        rel = np.asarray(point, dtype=float) - self.eye
        depth = float(rel @ forward)
        if depth < 0.05:
            return None
        tan_half = np.tan(np.radians(self.fovy) / 2)
        x = 0.5 * width * (1 + float(rel @ right) / depth / (tan_half * width / height))
        y = 0.5 * height * (1 + float(rel @ up) / depth / tan_half)
        return (x, y) if 0 <= x <= width and 0 <= y <= height else None


def look_at(eye: np.ndarray, target: np.ndarray, fovy: float) -> View:
    vec = np.asarray(target, dtype=float) - np.asarray(eye, dtype=float)
    yaw = float(np.degrees(np.arctan2(vec[1], vec[0])))
    pitch = float(np.degrees(np.arcsin(vec[2] / np.linalg.norm(vec))))
    return View(np.asarray(eye, dtype=float), yaw, pitch, fovy)


def _ease(s: float) -> float:
    return s * s * (3 - 2 * s)


def route_of(keys: list[dict], fovy: float):
    """t (s) -> (View, visit). The camera eases from keyframe to keyframe; the visit switches at a keyframe's time."""
    times = [k["t"] for k in keys]
    if times != sorted(times):
        raise SystemExit("route keyframes must be in time order")

    def at(t: float) -> tuple[View, int]:
        i = int(np.searchsorted(times, t, side="right")) - 1
        i = max(i, 0)
        a, b = keys[i], keys[min(i + 1, len(keys) - 1)]
        s = 0.0 if b["t"] == a["t"] else _ease(float(np.clip((t - a["t"]) / (b["t"] - a["t"]), 0, 1)))
        eye = (1 - s) * np.asarray(a["eye"], float) + s * np.asarray(b["eye"], float)
        target = (1 - s) * np.asarray(a["target"], float) + s * np.asarray(b["target"], float)
        return look_at(eye, target, fovy), int(a["visit"])

    return at, times[-1]


def view_of_pose(pose: np.ndarray, fovy: float) -> View:
    """The free camera of a stage-1a cam_to_world (OpenCV axes: the third column looks forward)."""
    forward = pose[:3, 2]
    yaw = float(np.degrees(np.arctan2(forward[1], forward[0])))
    pitch = float(np.degrees(np.arcsin(np.clip(forward[2], -1, 1))))
    return View(pose[:3, 3].copy(), yaw, pitch, fovy)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(MAX_PIXEL**2 / mse)


def _overlaps(a: tuple, b: tuple) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def clear_of(rect: tuple, panels: list[tuple], height: int, edge: int = 8) -> tuple:
    """A screen rect (left, bottom, width, height) moved straight down below every fixed panel it overlaps, or up
    above one when there is no room below."""
    for _ in range(len(panels)):
        hit = next((p for p in panels if _overlaps(rect, p)), None)
        if hit is None:
            break
        below = hit[1] - rect[3] - 2
        y = below if hit[1] > height / 2 or below >= edge else hit[1] + hit[3] + 2
        rect = (rect[0], y, rect[2], rect[3])
    return rect
