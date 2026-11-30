"""RoboCasa side of the generator: build a kitchen read-only, read its parts and objects, set a visit's state, render.

Runs only under the Python of the RoboCasa install (`AFFORDANCE3D_ROBOCASA_PYTHON`, see the run script); nothing
here is imported by the tests. Nothing is written in that install: numba's cache goes to our scratch folder
(`NUMBA_CACHE_DIR`, set by the run script), and the temporary copy of each object's XML that RoboCasa writes next to
the asset is sent to our scratch folder (`guard_asset_writes`). The robot RoboCasa insists on is hidden from every
image and every ray. Rendering is CPU only: Mesa's software OpenGL (llvmpipe) on a surfaceless EGL display; a GPU
renderer stops the run.
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affordance3d.revisits.plan import PRISMATIC, REVOLUTE, Infeasible, Part, closed_theta, eligible_joint

CPU_GL = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "EGL_PLATFORM": "surfaceless", "LIBGL_ALWAYS_SOFTWARE": "1"}
ROBOT_PREFIXES = ("robot0_", "mobilebase0_", "gripper0_")
HIDDEN_GROUP = 5  # robot geoms are moved here; neither drawn nor hit by rays
PARK_Z = -100.0  # absent objects wait far under the floor
TEMP_XML = re.compile(r"^\d+_\d+_\d+\.xml$")  # RoboCasa's temporary object XML: <time>_<fraction>_<pid>.xml
_KITCHEN = None


class SceneError(Exception):
    """RoboCasa could not build or fill this kitchen; the generator tries another scene."""


class _RedirectedPath:
    def __init__(self, scratch: Path):
        self._scratch = str(scratch)

    def join(self, *parts):
        if len(parts) == 2 and TEMP_XML.match(str(parts[1])):
            return os.path.join(self._scratch, parts[1])
        return os.path.join(*parts)

    def __getattr__(self, name):
        return getattr(os.path, name)


class _RedirectedOs:
    def __init__(self, scratch: Path):
        self.path = _RedirectedPath(scratch)

    def __getattr__(self, name):
        return getattr(os, name)


def guard_asset_writes(scratch: Path) -> None:
    """Write RoboCasa's temporary object XML into `scratch`, with the asset paths in it made absolute first."""
    from robocasa.models.objects import objects as rc_objects

    original = rc_objects.MJCFObject.postprocess_model_xml

    def postprocess(self, xml_str):
        root = ET.fromstring(original(self, xml_str))
        folder = os.path.dirname(self.mjcf_path)
        for node in root.find("asset").findall("./*[@file]"):
            node.set("file", os.path.abspath(os.path.join(folder, node.get("file"))))
        return ET.tostring(root, encoding="unicode")

    rc_objects.MJCFObject.postprocess_model_xml = postprocess
    rc_objects.os = _RedirectedOs(scratch)


def prepare_runtime(scratch: Path) -> None:
    """Check the CPU-only rendering setup, import RoboCasa, and stop it from writing into its install."""
    wrong = {k: os.environ.get(k) for k, v in CPU_GL.items() if os.environ.get(k) != v}
    if wrong or os.environ.get("CUDA_VISIBLE_DEVICES", None) != "" or "NUMBA_CACHE_DIR" not in os.environ:
        raise SystemExit(f"run through scripts/remote/run_robocasa_revisits.sh (CPU rendering settings: {wrong})")
    import mujoco.egl as mujoco_egl
    from mujoco.egl import egl_ext as EGL

    def default_display():  # the device displays need /dev/dri; the default one is Mesa's software renderer
        display = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
        EGL.eglInitialize(display, None, None)
        return display

    mujoco_egl.create_initialized_egl_device_display = default_display
    import robocasa  # noqa: F401  (heavy; registers the environments)

    scratch.mkdir(parents=True, exist_ok=True)
    guard_asset_writes(scratch)


def kitchen_class():
    """A RoboCasa kitchen whose objects stand on its counters at the given slots."""
    global _KITCHEN
    if _KITCHEN is None:
        from robocasa.environments.kitchen.kitchen import Kitchen
        from robocasa.models.fixtures import FixtureType

        class RevisitKitchen(Kitchen):
            def __init__(self, revisit_objects: dict, *args, **kwargs):
                self.revisit_objects = revisit_objects
                super().__init__(*args, **kwargs)

            def _setup_kitchen_references(self):
                super()._setup_kitchen_references()
                self.counter = self.register_fixture_ref("counter", {"id": FixtureType.COUNTER})
                self.init_robot_base_ref = self.counter

            def _get_obj_cfgs(self):
                spec, counters = self.revisit_objects, counters_of(self)
                return [{"name": f"obj_{i:02d}", "obj_groups": spec["groups"], "graspable": spec["graspable"],
                         "placement": placement(counters[rank % len(counters)], x, spec)}
                        for i, (rank, x) in enumerate(spec["slots"])]

        _KITCHEN = RevisitKitchen
    return _KITCHEN


def counters_of(env) -> list:
    from robocasa.models.fixtures import FixtureType, fixture_is_type

    return sorted((f for f in env.fixtures.values() if fixture_is_type(f, FixtureType.COUNTER)), key=lambda f: f.name)


def placement(counter, x: float, spec: dict) -> dict:
    return {"fixture": counter, "size": tuple(spec["region_m"]), "pos": (float(x), float(spec["y_pos"])),
            "offset": (0.0, float(spec["y_offset_m"]))}


def build(layout: int, style: int, env_seed: int, slots: list[tuple[int, float]], cfg: dict):
    """The kitchen after RoboCasa's reset (objects placed and settled). `cfg` is the config's `scenes` section."""
    spec = {"slots": slots, "groups": cfg["object_groups"], "graspable": cfg["graspable"],
            "region_m": cfg["region_m"], "y_pos": cfg["y_pos"], "y_offset_m": cfg["y_offset_m"]}
    try:
        env = kitchen_class()(revisit_objects=spec, robots=cfg["robot"], has_renderer=False,
                              has_offscreen_renderer=False, use_camera_obs=False, layout_ids=[layout],
                              style_ids=[style], seed=env_seed, obj_registries=tuple(cfg["object_registries"]),
                              translucent_robot=False)
        env.reset()
    except Exception as error:  # placement failures and the like; recorded with the attempt
        raise SceneError(f"{type(error).__name__}: {error}") from error
    return env


@dataclass(frozen=True)
class Inventory:
    parts: list[dict]  # name, fixture, fixture_type, joint_type, range, joint id, qpos address, body id, geom ids
    objects: list[dict]  # name, category, asset, qpos address, body id, geom ids
    robot_geoms: np.ndarray
    instance_of_geom: np.ndarray  # geom id -> instance id (parts 1..P, objects P+1..P+O, 0 for the rest)

    def plan_parts(self) -> list[Part]:
        return [Part(p["name"], p["joint_type"], p["range"][0], p["range"][1], p["eligible"]) for p in self.parts]


def _name(model, kind, index: int) -> str:
    import mujoco

    return mujoco.mj_id2name(model, kind, index) or ""


def inventory(env, cfg: dict) -> Inventory:
    """Fixture joints (hinge and slide) as parts, RoboCasa's objects, and the robot's geoms."""
    import mujoco

    m = env.sim.model._model
    body_name = [_name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
    robot_body = np.array([n.startswith(ROBOT_PREFIXES) for n in body_name])
    for b in range(1, m.nbody):  # descendants of robot bodies are robot too (parents come first)
        robot_body[b] |= robot_body[m.body_parentid[b]]
    fixtures = sorted(env.fixtures, key=len, reverse=True)
    parts, part_of_body = [], np.zeros(m.nbody, int)
    for j in range(m.njnt):
        name, body = _name(m, mujoco.mjtObj.mjOBJ_JOINT, j), int(m.jnt_bodyid[j])
        if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) or robot_body[body]:
            continue
        fixture = next((f for f in fixtures if name.startswith(f)), None)
        if fixture is None or not m.jnt_limited[j]:
            continue
        parts.append({"name": name, "fixture": fixture, "fixture_type": type(env.fixtures[fixture]).__name__,
                      "joint_type": REVOLUTE if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE else PRISMATIC,
                      "range": [float(v) for v in m.jnt_range[j]], "joint": j, "qpos": int(m.jnt_qposadr[j]),
                      "body": body, "eligible": eligible_joint(name, cfg["parts"]["include"], cfg["parts"]["exclude"])})
        part_of_body[body] = len(parts)
    for part in parts:  # the nearest part above this one (a button on a dishwasher door moves with the door)
        b, part["parent"] = int(m.body_parentid[part["body"]]), None
        while b > 0 and part["parent"] is None:
            part["parent"] = parts[part_of_body[b] - 1]["name"] if part_of_body[b] else None
            b = int(m.body_parentid[b])
    infos = {c["name"]: c.get("info", {}) for c in env.object_cfgs}
    objects = []
    for name in sorted(env.objects):
        joint = m.joint(env.objects[name].joints[0])
        info = infos.get(name, {})
        asset = str(info.get("mjcf_path", ""))
        objects.append({"name": name, "category": str(info.get("cat", "")), "body": int(joint.bodyid[0]),
                        "qpos": int(joint.qposadr[0]), "asset": asset[asset.find("objects/"):] if asset else ""})
    owner = part_of_body.copy()
    for k, obj in enumerate(objects):
        owner[obj["body"]] = len(parts) + 1 + k
    for b in range(1, m.nbody):  # a body belongs to its nearest part or object ancestor
        if owner[b] == 0:
            owner[b] = owner[m.body_parentid[b]]
    instance_of_geom = owner[m.geom_bodyid]
    for k, item in enumerate(parts + objects):
        item["geoms"] = np.flatnonzero(instance_of_geom == k + 1)
    return Inventory(parts, objects, np.flatnonzero(robot_body[m.geom_bodyid]), instance_of_geom)


def object_poses(env, inv: Inventory) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Current (position, quaternion wxyz) of every object."""
    q = env.sim.data._data.qpos
    return {o["name"]: (q[o["qpos"]:o["qpos"] + 3].copy(), q[o["qpos"] + 3:o["qpos"] + 7].copy()) for o in inv.objects}


def apply_state(env, inv: Inventory, thetas: dict[str, float], poses: dict[str, tuple | None]) -> None:
    """Set every part's theta and every object's pose (None: parked out of sight), with no physics step."""
    import mujoco

    m, d = env.sim.model._model, env.sim.data._data
    for part in inv.parts:
        d.qpos[part["qpos"]] = thetas[part["name"]]
    for k, obj in enumerate(inv.objects):
        pose = poses[obj["name"]]
        pos, quat = (np.array([0.0, 0.0, PARK_Z - 5.0 * k]), np.array([1.0, 0, 0, 0])) if pose is None else pose
        d.qpos[obj["qpos"]:obj["qpos"] + 3], d.qpos[obj["qpos"] + 3:obj["qpos"] + 7] = pos, quat
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


def counter_top(counter) -> tuple[np.ndarray, np.ndarray, float]:
    """(top centre xyz, half extents along the counter's own x and y, yaw) from RoboCasa's fixture size."""
    centre = np.array([counter.pos[0], counter.pos[1], counter.pos[2] + counter.height / 2], dtype=float)
    return centre, np.array([counter.width / 2, counter.depth / 2], dtype=float), float(counter.rot)


def _touches(m, d, geoms: set[int]) -> bool:
    return any(int(c.geom1) in geoms or int(c.geom2) in geoms for c in d.contact[:d.ncon])


def _supported(mujoco, m, d, body: int, xy: np.ndarray, half: np.ndarray, top: float, cfg: dict) -> bool:
    """The counter top is right under the centre and the four inner corners of the object's footprint."""
    drop = 0.1
    for du, dv in ((0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        start = np.array([xy[0] + 0.5 * du * half[0], xy[1] + 0.5 * dv * half[1], top + drop])
        hit = mujoco.mj_ray(m, d, start, np.array([0.0, 0.0, -1.0]), None, 1, body, np.zeros(1, np.int32))
        if hit < 0 or abs(hit - drop) > cfg["support_tolerance_m"]:
            return False
    return True


def sample_move(env, inv: Inventory, name: str, thetas: dict, poses: dict, rng: np.random.Generator,
                cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """A new place on a counter top for object `name` in the given visit state: same orientation, a few millimetres
    above the top, no contact with anything, the top right under it, and `move_min_distance_m` from where it was.
    `cfg` is the config's `scenes` section."""
    import mujoco

    m, d = env.sim.model._model, env.sim.data._data
    obj = next(o for o in inv.objects if o["name"] == name)
    pos0, quat = poses[name]
    apply_state(env, inv, thetas, poses)
    box = np.array(union_box(geom_boxes(env, obj["geoms"])))
    half, lift = (box[1, :2] - box[0, :2]) / 2, pos0[2] - box[0, 2]
    centre_offset = (box[0, :2] + box[1, :2]) / 2 - pos0[:2]
    geoms, counters = {int(g) for g in obj["geoms"]}, counters_of(env)
    for _ in range(cfg["move_tries"]):
        centre, extent, yaw = counter_top(counters[int(rng.integers(len(counters)))])
        room = extent - np.max(half) - cfg["move_margin_m"]
        if (room <= 0).any():
            continue
        local = rng.uniform(-room, room)
        c, s = np.cos(yaw), np.sin(yaw)
        xy = centre[:2] + np.array([c * local[0] - s * local[1], s * local[0] + c * local[1]])
        pos = np.array([*(xy - centre_offset), centre[2] + lift + cfg["move_lift_m"]])
        if np.linalg.norm(pos[:2] - pos0[:2]) < cfg["move_min_distance_m"]:
            continue
        d.qpos[obj["qpos"]:obj["qpos"] + 3], d.qpos[obj["qpos"] + 3:obj["qpos"] + 7] = pos, quat
        mujoco.mj_forward(m, d)
        if not _touches(m, d, geoms) and _supported(mujoco, m, d, obj["body"], xy, half, centre[2], cfg):
            apply_state(env, inv, thetas, poses)
            return pos, np.asarray(quat, dtype=float)
    apply_state(env, inv, thetas, poses)
    raise Infeasible(f"no free place on a counter at least {cfg['move_min_distance_m']} m away for {name}")


def geom_boxes(env, geoms: np.ndarray) -> np.ndarray:
    """(n, 2, 3) world axis-aligned boxes (min, max) of the given geoms in the current state."""
    m, d = env.sim.model._model, env.sim.data._data
    if len(geoms) == 0:
        return np.zeros((0, 2, 3))
    aabb = m.geom_aabb[geoms]
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    local = aabb[:, None, :3] + signs[None] * aabb[:, None, 3:]
    world = np.einsum("gij,gkj->gki", d.geom_xmat[geoms].reshape(-1, 3, 3), local) + d.geom_xpos[geoms][:, None]
    return np.stack([world.min(axis=1), world.max(axis=1)], axis=1)


def union_box(boxes: np.ndarray) -> list[list[float]] | None:
    if len(boxes) == 0:
        return None
    return [boxes[:, 0].min(axis=0).tolist(), boxes[:, 1].max(axis=0).tolist()]


def walk_geometry(env, inv: Inventory, cfg: dict, visit_thetas: tuple[dict, dict]) -> tuple[np.ndarray, ...]:
    """Floor boxes, obstacle boxes (the fixtures as they are in either visit, so the walk never enters an open door)
    and points of interest (door and drawer centres when closed, counter tops)."""
    import mujoco

    m = env.sim.model._model
    cam = cfg["camera"]
    skip = np.zeros(m.ngeom, bool)
    skip[inv.robot_geoms] = True
    for obj in inv.objects:
        skip[obj["geoms"]] = True
    solid = ((m.geom_contype | m.geom_conaffinity) != 0) & (m.geom_type != mujoco.mjtGeom.mjGEOM_PLANE) & ~skip
    body_name = [_name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in m.geom_bodyid]

    def fixture_geoms(prefix: str) -> np.ndarray:
        return np.array([g for g in range(m.ngeom) if body_name[g].startswith(prefix) and not skip[g]], int)

    movable = [p for p in inv.parts if p["eligible"]]
    closed = {p["name"]: closed_theta(*p["range"]) for p in inv.parts}
    obstacles, poses = [], object_poses(env, inv)
    for thetas in visit_thetas:
        apply_state(env, inv, thetas, poses)
        boxes = geom_boxes(env, np.flatnonzero(solid))
        band = (boxes[:, 1, 2] > cam["obstacle_band_m"][0]) & (boxes[:, 0, 2] < cam["obstacle_band_m"][1])
        obstacles.append(boxes[band][:, :, :2].reshape(-1, 4))
    apply_state(env, inv, closed, poses)
    obstacles = np.concatenate(obstacles)
    floors = [n for n, f in env.fixtures.items() if type(f).__name__ == "Floor" and "backing" not in n]
    floor = np.concatenate([geom_boxes(env, fixture_geoms(n))[:, :, :2].reshape(-1, 4) for n in floors] +
                           [np.zeros((0, 4))])
    if len(floor) == 0:  # no floor fixture: the bounding box of everything solid
        floor = np.array([[*obstacles[:, :2].min(axis=0), *obstacles[:, 2:].max(axis=0)]])
    points = [np.mean(union_box(geom_boxes(env, p["geoms"])), axis=0) for p in movable if len(p["geoms"])]
    for counter in counters_of(env):  # counter tops, one point per counter_step_m along the long side
        centre, extent, yaw = counter_top(counter)
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.0]) if extent[0] >= extent[1] else \
            np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        length = 2 * extent.max()
        n = max(1, round(float(length) / cam["counter_step_m"]))
        points += [centre + (f - 0.5) * length * axis for f in (np.arange(n) + 0.5) / n]
    return floor, obstacles, np.array(points)


class Camera:
    """CPU renderer of RGB, planar depth and instance ids from a free camera at (eye, target)."""

    def __init__(self, env, inv: Inventory, cfg: dict):
        import mujoco

        self.mujoco, self.m, self.d = mujoco, env.sim.model._model, env.sim.data._data
        self.m.geom_group[inv.robot_geoms] = HIDDEN_GROUP
        self.m.vis.global_.fovy = cfg["fovy_deg"]
        self.m.vis.global_.ipd = 0.0  # MuJoCo renders from the midpoint of two stereo eyes; make them one
        self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, cfg["width"])
        self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, cfg["height"])
        self.renderer = mujoco.Renderer(self.m, cfg["height"], cfg["width"])
        from OpenGL import GL

        name = GL.glGetString(GL.GL_RENDERER).decode()
        if "llvmpipe" not in name and "softpipe" not in name:
            raise SystemExit(f"renderer is {name!r}, not Mesa's CPU renderer; stopping (CPU only)")
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        for g in cfg["visible_groups"]:
            self.option.geomgroup[g] = 1
        self.option.sitegroup[:] = 0  # sites (the hidden robot's markers among them) write depth even when unseen
        for g in cfg["visible_site_groups"]:
            self.option.sitegroup[g] = 1
        self.ray_groups = np.array(self.option.geomgroup, dtype=np.uint8)
        self.instance_of_geom = np.append(inv.instance_of_geom, 0).astype(np.uint16)

    def visible(self, eye: np.ndarray, target: np.ndarray, tolerance: float) -> bool:
        vec = np.asarray(target, float) - eye
        distance = float(np.linalg.norm(vec))
        hit = self.mujoco.mj_ray(self.m, self.d, np.asarray(eye, float), vec / distance, self.ray_groups, 1, -1,
                                 np.zeros(1, np.int32))
        return hit < 0 or hit >= distance - tolerance

    def ray_depth(self, eye: np.ndarray, direction_world: np.ndarray) -> float:
        hit = self.mujoco.mj_ray(self.m, self.d, eye, direction_world, self.ray_groups, 1, -1, np.zeros(1, np.int32))
        return float(hit)

    def render(self, eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """rgb (H, W, 3) uint8, depth (H, W) float metres, instance ids (H, W) uint16, camera-to-world 4x4 (OpenCV)."""
        mj = self.mujoco
        cam = mj.MjvCamera()
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        vec = np.asarray(target, float) - eye
        cam.lookat[:], cam.distance = target, float(np.linalg.norm(vec))
        cam.azimuth = float(np.degrees(np.arctan2(vec[1], vec[0])))
        cam.elevation = float(np.degrees(np.arcsin(vec[2] / np.linalg.norm(vec))))
        r = self.renderer
        r.update_scene(self.d, camera=cam, scene_option=self.option)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        geom = np.where(seg[..., 1] == mj.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        ids = self.instance_of_geom[geom]  # -1 indexes the appended 0
        gl = r.scene.camera[0]
        forward, up = np.array(gl.forward, float), np.array(gl.up, float)
        pose = np.eye(4)
        pose[:3, :3] = np.stack([np.cross(forward, up), -up, forward], axis=1)
        pose[:3, 3] = gl.pos
        return rgb, depth, ids, pose

    def close(self) -> None:
        self.renderer.close()
