"""The explanation ladder (AFFO-30): the selection rule, the see-through test, and the whole ladder and baselines on
a small synthetic room (ray-cast rectangles) where a door turns on its hinge and an object is taken away."""

from pathlib import Path

import numpy as np
import pytest

from affordance3d.experiment import load_config
from affordance3d.explain import baselines as B
from affordance3d.explain import ladder as L
from affordance3d.explain.evidence import apply, clusters, joint_motion, see_through, status
from affordance3d.explain.hypotheses import kabsch
from affordance3d.explain.residual import MOVED, PART_STATE, REMOVED, UNCHANGED, prepare
from affordance3d.explain.scene import OBJECT, PART, Pair, Unit, build_cloud, make_frames, unit_index
from affordance3d.revisits.manifest import rotation

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/stage2/ladder_gt_v1.yaml"
K = np.array([[60.0, 0.0, 39.5], [0.0, 60.0, 29.5], [0.0, 0.0, 1.0]])
H, W = 60, 80
DOOR_DEG = 40.0


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG, ["input.voxel_m=0.02", "ladder.max_points=600"])


# --- the selection rule ---------------------------------------------------------------------------------------------

def test_choose_prefers_the_axis_when_it_explains_as_well():
    dof = {"L1": 1, "L2": 6, "L3": 12}
    assert L.choose({"L1": 0.05, "L2": 0.04}, 0.05, dof) == "L1"


def test_choose_takes_six_dof_only_when_it_explains_clearly_more():
    dof = {"L1": 1, "L2": 6, "L3": 12}
    assert L.choose({"L1": 0.40, "L2": 0.05}, 0.05, dof) == "L2"


def test_choose_falls_back_to_addition_or_removal():
    dof = {"L1": 1, "L2": 6, "L3": 12}
    assert L.choose({"L1": 0.60, "L2": 0.31}, 0.05, dof) == "L3"
    assert L.choose({"L1": None, "L2": None}, 0.05, dof) == "L3"


def test_choose_breaks_ties_towards_fewer_degrees_of_freedom():
    dof = {"L1": 1, "L2": 6, "L3": 12}
    assert L.choose({"L1": 0.30, "L2": 0.05}, 0.05, dof) == "L1"  # both cost 0.35


# --- geometry helpers -----------------------------------------------------------------------------------------------

def test_joint_motion_follows_the_stage1_conventions():
    axis, pivot = np.array([0.0, 0.0, 1.0]), np.array([1.0, 2.0, 0.0])
    T = joint_motion("revolute", axis, pivot, np.pi / 2)
    assert np.allclose(apply(T, np.array([[2.0, 2.0, 0.5]])), [[1.0, 3.0, 0.5]])
    assert np.allclose(T[:3, :3], rotation(axis, np.pi / 2))
    T = joint_motion("prismatic", np.array([0.0, 2.0, 0.0]), pivot, 0.3)
    assert np.allclose(apply(T, np.zeros((1, 3))), [[0.0, 0.3, 0.0]])


def test_kabsch_recovers_a_rigid_motion():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 3))
    T = joint_motion("revolute", np.array([0.3, 0.2, 1.0]), np.array([0.5, 0.0, 0.0]), 0.7)
    assert np.allclose(kabsch(a, apply(T, a)), T, atol=1e-9)


def test_clusters_split_by_distance():
    xyz = np.array([[0, 0, 0], [0.02, 0, 0], [1, 0, 0], [1.02, 0, 0], [1.04, 0, 0]], float)
    labels = clusters(xyz, 0.025)
    assert labels[0] == labels[1] and labels[2] == labels[3] == labels[4] and labels[0] != labels[2]


# --- a synthetic room -----------------------------------------------------------------------------------------------

def _rect(corner, e1, e2, colour, ident):
    return np.asarray(corner, float), np.asarray(e1, float), np.asarray(e2, float), colour, ident


def _door(deg: float):
    R = rotation(np.array([0.0, 1.0, 0.0]), np.deg2rad(deg))
    hinge = np.array([0.0, -0.4, 2.0])
    return _rect(hinge, R @ [0.6, 0.0, 0.0], [0.0, 0.8, 0.0], (200, 40, 40), 1)


def _scene(visit: int):
    rects = [_rect([-3, -3, 3.0], [6, 0, 0], [0, 6, 0], (120, 120, 120), 0), _door(0.0 if visit == 0 else DOOR_DEG)]
    if visit == 0:
        rects.append(_rect([-0.9, -0.1, 2.6], [0.3, 0, 0], [0, 0.3, 0], (40, 60, 220), 2))  # the object
    return rects


def _render(rects, cam_to_world):
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1).reshape(-1, 3)
    origin = cam_to_world[:3, 3]
    dirs = rays @ cam_to_world[:3, :3].T
    depth = np.full(len(rays), np.inf)
    rgb = np.zeros((len(rays), 3), np.uint8)
    mask = np.zeros(len(rays), np.int32)
    for corner, e1, e2, colour, ident in rects:
        n = np.cross(e1, e2)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((corner - origin) @ n) / (dirs @ n)
        hit = origin + t[:, None] * dirs - corner
        a, b = hit @ e1 / (e1 @ e1), hit @ e2 / (e2 @ e2)
        ok = np.isfinite(t) & (t > 0) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)
        z = t * (rays[:, 2])  # planar depth: ray z component is 1 in camera axes
        closer = ok & (z < depth)
        depth[closer], rgb[closer], mask[closer] = z[closer], colour, ident
    return depth.reshape(H, W), rgb.reshape(H, W, 3), mask.reshape(H, W)


def _visit(visit: int, cfg):
    poses = []
    for x in np.linspace(-0.8, 1.0, 7):
        T = np.eye(4)
        T[:3, 3] = [x + 0.03 * visit, 0.0, 0.0]
        poses.append(T)
    rendered = [_render(_scene(visit), T) for T in poses]
    depth = np.stack([r[0] for r in rendered]).astype(np.float32)
    frames = make_frames(K, np.stack(poses), depth, np.stack([r[1] for r in rendered]), cfg["evidence"]["window_px"])
    return frames, build_cloud(frames, depth, np.stack([r[2] for r in rendered]), cfg["input"]["voxel_m"])


@pytest.fixture(scope="module")
def room(cfg):
    (f0, c0), (f1, c1) = _visit(0, cfg), _visit(1, cfg)
    units = (Unit(uid=0, kind=PART, name="door", ids=(1,), parent=None, joint_type="revolute",
                  axis=np.array([0.0, 1.0, 0.0]), pivot=np.array([0.0, 0.0, 2.0]), range=(0.0, 1.57), theta0=0.0,
                  gt=PART_STATE, gt_delta=np.deg2rad(DOOR_DEG)),
             Unit(uid=1, kind=OBJECT, name="box", ids=(2,), parent=None, gt="removal",
                  pose=(np.eye(4), None)))
    pair = Pair(name="synthetic", meta={}, visits=(f0, f1), memory=c0, observed=c1, units=units,
                unit_of_id={1: 0, 2: 1})
    return pair, prepare(pair, cfg)


def test_see_through_tells_free_space_from_surface_and_occlusion(cfg, room):
    pair, _ = room
    frames = pair.visits[0]
    points = np.array([[0.3, 0.0, 1.0],    # in front of the closed door: visit 1 sees through it
                       [0.3, 0.0, 2.0],    # on the door
                       [0.3, 0.0, 2.6]])   # behind the door, in front of the wall: hidden
    s = status(see_through(points, np.array([[200, 40, 40]] * 3, float), frames, cfg["evidence"]), cfg["evidence"])
    assert s.contradicted.tolist() == [True, False, False]
    assert s.confirmed.tolist() == [False, True, False]
    assert not s.informative[2]


def test_residual_marks_the_door_and_the_box(room):
    pair, res = room
    assert res.stats[0].vanished > 0.02 and res.stats[1].vanished > 0.02
    assert res.appeared.sum() > 0
    appeared_units = unit_index(pair.observed.label[res.appeared], pair.unit_of_id)
    assert np.mean(appeared_units == 0) > 0.9  # what appeared is the swung door


def test_ladder_turns_the_door_and_removes_the_box(cfg, room):
    pair, res = room
    result = L.explain(pair, res, cfg)
    door = result.units[0]
    assert door["label"] == PART_STATE and door["via"] == "L1"
    assert abs(np.rad2deg(door["delta"]) - DOOR_DEG) < 2.0
    assert result.units[1]["label"] == REMOVED
    assert result.added == []  # the swung door's appeared points are claimed by the door


def test_upper_bound_row_agrees_on_the_simple_room(cfg, room):
    pair, res = room
    result = L.explain(pair, res, cfg, oracle=True)
    assert result.units[0]["label"] == PART_STATE and result.units[1]["label"] == REMOVED


def test_baselines_see_removal_and_addition_instead_of_a_turn(cfg, room):
    pair, res = room
    for run in (B.latest, B.triad):
        result = run(pair, res, cfg)
        assert result.units[0]["label"] != PART_STATE
        assert result.units[1]["label"] == REMOVED
        assert len(result.added) >= 1  # the swung door comes back as an addition
    sd = B.scenediff(pair, res, cfg)
    assert sd.units[0]["label"] in (MOVED, REMOVED)  # it may pair the door before and after, never "part state"
    assert sd.units[1]["label"] != UNCHANGED
