"""Geometry of the action-guidance stills (scripts/make_ar_guidance.py; follows the AR demo of AFFO-37 and AFFO-38).

Illustration only: every point and number comes from the simulator's truth of a stage-1a pair (meta.json, and boxes read
off the rebuilt RoboCasa kitchen), never from a method. No MuJoCo here (tested without it): the boxes of the handle or
panel come in as arrays. Three kinds of guidance on the "now" view (visit 2 of the pair):

    restore_drawer    where to put the hand on the drawer (the handle's outer face) and how to push: an arrow as long as
                      the joint change that closes it (29 cm), the closed pose as a ghost box
    close_door        the hand's place on the door (inside the free edge, on the face the camera sees), and the arc about
                      the hinge that swings it back to closed (68 degrees), the closed pose as a ghost box
    retrieve_object   where an object that moved is now (target ring at its foot, arrow down onto it) and where it was

The joint geometry is the demo's own (report/ar_demo_scene.py: `move_points`, `motion_path`, `amount`, with the stage-1a
convention pose(theta) = pose(0) rotated by theta about the axis through the pivot, or translated by theta times the axis).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from affordance3d.arsim import camera as C
from affordance3d.arsim.marks import display_object
from report import ar_demo_scene as S

Box = tuple[np.ndarray, np.ndarray]  # (lo, hi) world axis-aligned box


@dataclass(frozen=True)
class Cam:
    """Pinhole of MuJoCo's free camera (affordance3d/arsim/camera.py `View`), projecting without clipping, y from the top:
        x = W/2 + f * (rel . right) / depth,   y = H/2 - f * (rel . up) / depth,   f = (H/2) / tan(fovy/2)
    (`View.project` returns None outside the frame and y from the bottom; guidance points may lie outside it)."""

    view: C.View
    forward: np.ndarray
    up: np.ndarray
    right: np.ndarray
    width: int
    height: int

    @classmethod
    def of(cls, view: C.View, width: int, height: int) -> Cam:
        return cls(view, *view.axes(), width, height)

    @property
    def eye(self) -> np.ndarray:
        return self.view.eye

    @property
    def fovy(self) -> float:
        return self.view.fovy

    @property
    def focal_px(self) -> float:
        return (self.height / 2) / np.tan(np.radians(self.fovy) / 2)

    def project(self, points: np.ndarray) -> np.ndarray:
        """(n, 3) world -> (n, 3): x_px, y_px (from the top; pixel i spans [i, i+1]), depth (m, <= 0 behind the eye)."""
        rel = np.atleast_2d(np.asarray(points, float)) - self.eye
        depth = rel @ self.forward
        safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        return np.stack([self.width / 2 + self.focal_px * (rel @ self.right) / safe,
                         self.height / 2 - self.focal_px * (rel @ self.up) / safe, depth], axis=1)

    def ray(self, x_px: float, y_px: float) -> np.ndarray:
        """Unit world direction through a pixel position (inverse of `project`)."""
        f = self.focal_px
        v = self.forward + self.right * ((x_px - self.width / 2) / f) - self.up * ((y_px - self.height / 2) / f)
        return v / np.linalg.norm(v)

    def in_frame(self, point: np.ndarray) -> bool:
        x, y, depth = self.project(point)[0]
        return bool(depth > 0 and 0 <= x < self.width and 0 <= y < self.height)


def camera_of(spec: dict, width: int, height: int) -> Cam:
    """The camera of a config view: look from `eye` at `target`."""
    return Cam.of(C.look_at(np.asarray(spec["eye"], float), np.asarray(spec["target"], float), spec["fovy_deg"]),
                  width, height)


@dataclass(frozen=True)
class Guidance:
    """What one still shows, in world coordinates (the "now" state)."""

    kind: str
    subject: str
    contact: np.ndarray  # where the hand goes
    normal: np.ndarray  # surface normal at the contact (the hotspot disc lies in its plane)
    path: np.ndarray  # (n, 3) from the contact to where it ends up (the arrow; a drawer: 2 points, a door: the arc)
    now_box: Box
    ghost_box: Box  # closed pose (articulation) or the old place (object)
    amount: float  # what the label says, unrounded: cm, degrees or metres
    amount_unit: str  # "cm" | "deg" | "m"
    delta: float  # joint change that restores the part (m or rad), or the object's moved distance (m)
    label: str
    extra: dict = field(default_factory=dict)  # kind specific: axis, pivot, radius, hinge, old/new foot, ...


def box_corners(lo, hi) -> np.ndarray:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[(lo, hi)[(i >> k) & 1][k] for k in range(3)] for i in range(8)])


def outer_face_point(box: Box, direction: np.ndarray) -> np.ndarray:
    """The centre of `box` moved along unit `direction` onto the box's outermost plane in that direction."""
    centre = (np.asarray(box[0], float) + np.asarray(box[1], float)) / 2
    return centre + direction * (float((box_corners(*box) @ direction).max()) - float(centre @ direction))


def _box(aabb: list) -> Box:
    return np.asarray(aabb[0], float), np.asarray(aabb[1], float)


def label_of(kind: str, amount: float, joint: str | None, text: dict, name: str = "") -> str:
    unit = text["units"][joint or "move"]
    return text[kind].format(amount=unit.format(amount), name=name)


def drawer_guidance(part: dict, handle: Box, text: dict, before: int = 0, now: int = 1) -> Guidance:
    """Push a drawer back to closed. `handle`: the box of its handle geoms in the "now" state (rebuilt kitchen); the hand
    goes on the handle's outer face, at the handle's centre line; the arrow is the joint change from now back to before."""
    v_before, v_now = part["visits"][before], part["visits"][now]
    delta = v_before["theta"] - v_now["theta"]  # +0.290933 m for pair_0085's island drawer
    move = S.move_points(np.zeros((1, 3)), part, now, delta)[0]  # a drawer translates: the closing displacement
    closing = move / np.linalg.norm(move)
    contact = outer_face_point(handle, -closing)
    path = S.motion_path(contact, part, v_before["theta"], v_now["theta"], 2)[::-1]  # contact (now) -> contact (closed)
    now_box, ghost = _box(v_now["aabb_world"]), _box(v_before["aabb_world"])
    amount = S.amount(part, v_before["theta"], v_now["theta"])
    return Guidance("restore_drawer", part["name"], contact, -closing, path, now_box, ghost, amount, "cm", delta,
                    label_of("restore_drawer", amount, part["joint_type"], text),
                    {"axis_world": v_now["axis_world"], "pivot_world": v_now["pivot_world"],
                     "closing_direction": closing, "handle_box": handle,
                     "front_face_centre_from_aabb": outer_face_point(now_box, -closing)})


def door_guidance(part: dict, panel_closed: Box, eye: np.ndarray, text: dict, inset: float, steps: int,
                  before: int = 0, now: int = 1) -> Guidance:
    """Swing a door back to closed. `panel_closed`: the box of its panel geoms (no handle) in the closed pose. The free
    edge is the panel's farthest point from the hinge axis; the hand goes `inset` inside it, at mid height, on the face
    toward `eye`; the arc is that point moved from now (open) back to the closed pose about the hinge."""
    v_before, v_now = part["visits"][before], part["visits"][now]
    axis, pivot = np.asarray(v_now["axis_world"], float), np.asarray(v_now["pivot_world"], float)
    axis = axis / np.linalg.norm(axis)
    lo, hi = np.asarray(panel_closed[0], float), np.asarray(panel_closed[1], float)
    rel = box_corners(lo, hi) - pivot
    rel = rel - np.outer(rel @ axis, axis)  # distance from the hinge axis, in the plane normal to it
    dist = np.linalg.norm(rel, axis=1)
    r_far = float(dist.max())
    radial = rel[dist.argmax()] / r_far  # direction of the free edge
    centre = (lo + hi) / 2
    thin = int(np.argmin(hi - lo))  # the slab's normal axis (its thickness)
    normal0 = np.zeros(3)
    normal0[thin] = 1.0
    normal0 = normal0 if normal0 @ (eye - centre) > 0 else -normal0  # outward = the face the camera sees
    face = centre + normal0 * ((hi - lo)[thin] / 2)
    contact0 = face + radial * ((r_far - inset) - float((face - pivot) @ radial))  # closed pose
    d_now = v_now["theta"] - v_before["theta"]
    contact = S.move_points(contact0[None], part, before, d_now)[0]
    normal = S.move_points((pivot + normal0)[None], part, before, d_now)[0] - pivot
    path = S.motion_path(contact, part, v_before["theta"], v_now["theta"], steps)[::-1]  # contact (now) -> closed
    amount = S.amount(part, v_before["theta"], v_now["theta"])
    on_axis = pivot + axis * float((contact - pivot) @ axis)  # the hinge axis at the contact's height
    return Guidance("close_door", part["name"], contact, normal, path, _box(v_now["aabb_world"]),
                    _box(v_before["aabb_world"]), amount, "deg", v_before["theta"] - v_now["theta"],
                    label_of("close_door", amount, part["joint_type"], text),
                    {"axis_world": axis, "pivot_world": pivot, "radius": r_far - inset, "free_edge_radius": r_far,
                     "contact_closed_pose": contact0, "on_axis_at_contact": on_axis, "panel_box_closed": panel_closed})


def object_guidance(obj: dict, text: dict, names: dict, foot_lift: float, up: np.ndarray, before: int = 0,
                    now: int = 1) -> Guidance:
    """Where a moved object is now: a target ring at the foot of its box (bottom face centre, lifted by `foot_lift`),
    and the old place, from the objects' boxes in meta.json."""
    v_before, v_now = obj["visits"][before], obj["visits"][now]
    a_now, a_old = _box(v_now["aabb_world"]), _box(v_before["aabb_world"])

    def foot(box: Box) -> np.ndarray:
        return np.array([*((box[0] + box[1])[:2] / 2), box[0][2] + foot_lift])

    def top(box: Box) -> np.ndarray:
        return np.array([*((box[0] + box[1])[:2] / 2), box[1][2]])

    moved = float(np.linalg.norm(np.array(v_now["pos"]) - np.array(v_before["pos"])))
    name = display_object(obj["category"], names)
    return Guidance("retrieve_object", obj["name"], foot(a_now), np.asarray(up, float), np.stack([foot(a_now)]), a_now,
                    a_old, moved, "m", moved, label_of("retrieve_object", moved, None, text, name),
                    {"foot_now": foot(a_now), "foot_old": foot(a_old), "top_now": top(a_now), "top_old": top(a_old),
                     "category": obj["category"], "name": name})


def amount_in_meta(part_or_object: dict, change: dict | None) -> float:
    """The value meta.json gives for the same quantity, in display units: |change.delta| of a door (degrees) or drawer
    (cm), or the moved distance (m) of an object."""
    if "distance_m" in (change or {}):
        return float(change["distance_m"])
    unit = part_or_object["unit"]
    return abs(float(change["delta"])) * (100.0 if unit == "m" else 180.0 / np.pi)


def r(values, nd: int = 4) -> list:
    return [round(float(v), nd) for v in np.asarray(values, float).ravel()]


def px(points, cam: Cam) -> list:
    return [[round(float(x), 2), round(float(y), 2)] for x, y, _ in cam.project(points)]


def camera_record(spec: dict, cam: Cam) -> dict:
    return {"eye": r(spec["eye"]), "target": r(spec["target"]), "fovy_deg": cam.fovy, "yaw_deg": round(cam.view.yaw, 3),
            "pitch_deg": round(cam.view.pitch, 3), "forward": r(cam.forward), "up": r(cam.up), "right": r(cam.right),
            "intrinsics": {"fx": round(cam.focal_px, 3), "fy": round(cam.focal_px, 3), "cx": cam.width / 2,
                           "cy": cam.height / 2, "width": cam.width, "height": cam.height}}


def record_of(g: Guidance, cam: Cam, spec: dict, meta_entry: dict, change: dict, before: int = 0, now: int = 1) -> dict:
    """The values table row of a still: every drawn number next to meta.json's, the camera, the points and their pixels."""
    v_before, v_now = meta_entry["visits"][before], meta_entry["visits"][now]
    meta_amount = amount_in_meta(meta_entry, change)
    row = {"image": f"{spec['name']}.png", "image_plain": f"{spec['name']}_plain.png", "pair": spec["pair"],
           "kind": g.kind, "subject": g.subject, "camera": camera_record(spec, cam),
           "drawn": {"label": g.label, "amount": g.amount, "unit": g.amount_unit, "path_start_to_end_m": None},
           "meta_json": {"amount": meta_amount, "unit": g.amount_unit, "change_category": change["category"],
                         "diff_drawn_minus_meta": g.amount - meta_amount},
           "contact_point_3d": r(g.contact), "pixels": {"contact": px(g.contact, cam)[0]},
           "in_frame": {"contact": cam.in_frame(g.contact)},
           "now_box_aabb_world": [r(g.now_box[0]), r(g.now_box[1])],
           "ghost_box_aabb_world": [r(g.ghost_box[0]), r(g.ghost_box[1])]}
    if g.kind == "retrieve_object":
        row["meta_json"].update({"pos_before": v_before["pos"], "pos_now": v_now["pos"]})
        row["drawn"]["moved_m"] = g.delta
        row["old_marker_3d"] = r(g.extra["foot_old"])
        row["pixels"].update({"old_marker": px(g.extra["foot_old"], cam)[0], "top_now": px(g.extra["top_now"], cam)[0]})
        row["in_frame"]["old"] = cam.in_frame(g.extra["foot_old"])
        return row
    length = float(np.linalg.norm(g.path[-1] - g.path[0]))
    row["meta_json"].update({"theta_before": v_before["theta"], "theta_now": v_now["theta"], "joint_unit": meta_entry["unit"],
                             "change_delta": change["delta"], "axis_world": v_now["axis_world"],
                             "pivot_world": v_now["pivot_world"]})
    row["drawn"].update({"delta_joint": g.delta, "joint_unit": meta_entry["unit"], "path_start_to_end_m": length})
    row["path_end_3d"] = r(g.path[-1])
    row["pixels"].update({"path_end": px(g.path[-1], cam)[0], "path_every_5th": px(g.path[::5], cam)})
    row["in_frame"]["path_end"] = cam.in_frame(g.path[-1])
    if g.kind == "restore_drawer":
        row["closing_direction"] = r(g.extra["closing_direction"], 6)
        row["handle_box_now"] = [r(g.extra["handle_box"][0]), r(g.extra["handle_box"][1])]
        row["pixels"]["front_face_centre_from_aabb"] = px(g.extra["front_face_centre_from_aabb"], cam)[0]
        row["front_face_centre_from_aabb_3d"] = r(g.extra["front_face_centre_from_aabb"])
    else:
        row.update({"hinge_to_contact_radius_m": round(g.extra["radius"], 4), "free_edge_radius_m": round(g.extra["free_edge_radius"], 4),
                    "contact_point_closed_pose_3d": r(g.extra["contact_closed_pose"])})
        row["pixels"]["hinge_pivot"] = px(g.extra["pivot_world"], cam)[0]
    return row
