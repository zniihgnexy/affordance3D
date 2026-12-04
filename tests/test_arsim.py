"""The Mac AR demo's pure parts (issue AFFO-38): marks and their values from meta.json, the camera math and route,
and the asset bookkeeping of the setup scripts. MuJoCo, RoboCasa and the window are not needed here."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from affordance3d.arsim import camera as C
from affordance3d.arsim.marks import arc, marks
from affordance3d.experiment import load_config

REPO = Path(__file__).resolve().parents[1]
CONFIG = load_config(REPO / "configs/report/ar_sim.yaml")


def _visit(theta, axis, pivot, box, closed=0.0):
    return {"theta": theta, "open_fraction": 0.0 if theta == closed else 0.5, "axis_world": axis, "pivot_world": pivot,
            "aabb_world": box}


def _part(name, fixture_type, joint, unit, visits, static_open=False):
    return {"id": 1, "name": name, "fixture": name, "fixture_type": fixture_type, "joint_type": joint, "unit": unit,
            "range": [-0.6, 0.0] if joint == "prismatic" else [0.0, 1.6], "theta_closed": 0.0,
            "static_open": static_open, "visits": visits}


def _object(name, category, places):
    return {"id": 9, "name": name, "category": category, "asset": f"objects/objaverse/{category}/{category}_1/model.xml",
            "visits": [{"present": p is not None, "pos": None if p is None else list(p),
                        "aabb_world": None if p is None else [list(np.subtract(p, 0.05)), list(np.add(p, 0.05))]}
                       for p in places]}


def _meta():
    """A drawer pulled out 0.29 m, a door opened 90 degrees, a shaker moved 4 m, a cucumber removed, a cup added, and a
    dishwasher door open in both visits."""
    drawer_box0 = [[1.5, -4.7, 0.05], [2.1, -4.1, 0.34]]
    drawer_box1 = [[1.79, -4.7, 0.05], [2.39, -4.1, 0.34]]
    drawer = _part("drawer_slidejoint", "Drawer", "prismatic", "m",
                   [_visit(0.0, [-1, 0, 0], [2.1, -4.4, 0.2], drawer_box0),
                    _visit(-0.29, [-1, 0, 0], [2.1, -4.4, 0.2], drawer_box1)])
    door_box = [[3.0, -1.0, 0.1], [3.5, -0.98, 0.9]]  # closed: hinge at x = 3.0, free edge at x = 3.5
    door = _part("cab_doorhinge", "HingeCabinet", "revolute", "rad",
                 [_visit(0.0, [0, 0, 1], [3.0, -0.99, 0.5], door_box),
                  _visit(np.pi / 2, [0, 0, 1], [3.0, -0.99, 0.5], [[2.98, -1.0, 0.1], [3.0, -0.5, 0.9]])])
    dish = _part("dishwasher_door_joint", "Dishwasher", "revolute", "rad",
                 [_visit(0.5, [1, 0, 0], [2.3, -0.6, 0.1], [[2.0, -0.9, 0.1], [2.6, -0.6, 0.7]])] * 2, static_open=True)
    shaker = _object("obj_00", "shaker", [(2.4, -0.5, 0.97), (1.35, -4.33, 0.97)])
    cucumber = _object("obj_01", "cucumber", [(4.0, -1.0, 0.94), None])
    cup = _object("obj_02", "coffee_cup", [None, (3.0, -2.0, 0.95)])
    changes = [
        {"category": "articulation", "target": "drawer_slidejoint", "before": {"theta": 0.0}, "after": {"theta": -0.29}},
        {"category": "articulation", "target": "cab_doorhinge", "before": {"theta": 0.0}, "after": {"theta": np.pi / 2}},
        {"category": "rigid_move", "target": "obj_00", "distance_m": 4.0005},
        {"category": "removal", "target": "obj_01"},
        {"category": "addition", "target": "obj_02"},
    ]
    return {"parts": [drawer, door, dish], "objects": [shaker, cucumber, cup], "changes": changes}


@pytest.fixture(scope="module")
def found():
    return {m.key: m for m in marks(_meta(), CONFIG["overlay"])}


def test_labels_carry_the_truth_values(found):
    assert found["drawer_slidejoint"].label == "Drawer: closed -> opened 29 cm"
    assert found["drawer_slidejoint"].value == pytest.approx(29.0)
    assert found["cab_doorhinge"].label == "Cabinet door: closed -> opened 90 deg"
    assert found["obj_00"].label == "Shaker: moved 4.0 m"
    assert found["obj_01"].label == "Cucumber: removed (was here)"
    assert found["obj_02"].label == "Coffee cup: new since last visit"
    assert found["dishwasher_door_joint"].label == "Dishwasher door: open, unchanged"
    assert [m.kind for m in found.values()] == ["articulation", "articulation", "rigid_move", "removal", "addition",
                                               "static_open"]


def test_drawer_arrow_runs_from_the_closed_front_to_the_open_front_above_the_drawer(found):
    arrow = found["drawer_slidejoint"].arrow
    assert arrow[0] == pytest.approx([2.1, -4.4, 0.34 + CONFIG["overlay"]["arrow_lift_m"]])
    assert arrow[-1] - arrow[0] == pytest.approx([0.29, 0.0, 0.0])


def test_door_arrow_sweeps_the_free_edge_about_the_hinge(found):
    arrow = found["cab_doorhinge"].arrow
    pivot = np.array([3.0, -0.99])
    radius = np.linalg.norm(arrow[:, :2] - pivot, axis=1)
    assert radius == pytest.approx(np.full(len(arrow), radius[0]), abs=1e-9)
    assert radius[0] == pytest.approx(0.5, abs=0.02)  # the free edge, not the hinge side
    start, end = arrow[0, :2] - pivot, arrow[-1, :2] - pivot
    assert np.degrees(np.arctan2(end[1], end[0]) - np.arctan2(start[1], start[0])) == pytest.approx(90.0, abs=1.0)


def test_object_marks_show_where_it_is_in_each_visit(found):
    move, removed, added = found["obj_00"], found["obj_01"], found["obj_02"]
    assert move.boxes[0].centre == pytest.approx([2.4, -0.5, 0.97])
    assert move.boxes[1].centre == pytest.approx([1.35, -4.33, 0.97])
    assert move.ghosts[1].centre == pytest.approx(move.boxes[0].centre)  # "now": a faint box at the old place
    assert move.arrow[0][:2] == pytest.approx([2.4, -0.5]) and move.arrow[-1][:2] == pytest.approx([1.35, -4.33])
    assert move.note[1] == "Shaker: was here"
    assert removed.boxes == (removed.boxes[0], None) and removed.ghosts[1] is not None
    assert added.boxes[0] is None and added.boxes[1] is not None and added.ghosts[0] is not None


def test_arc_ends_at_its_points_and_rises_by_the_height():
    path = arc(np.zeros(3), np.array([4.0, 0.0, 0.0]), 0.6, 25)
    assert path[0] == pytest.approx([0, 0, 0]) and path[-1] == pytest.approx([4, 0, 0])
    assert path[12, 2] == pytest.approx(0.6)


def test_projection_puts_the_target_in_the_middle_and_keeps_sides():
    view = C.look_at(np.array([0.0, 0.0, 1.5]), np.array([3.0, 1.0, 0.5]), 60.0)
    forward, up, right = view.axes()
    assert view.project(np.array([3.0, 1.0, 0.5]), 1280, 720) == pytest.approx((640.0, 360.0))
    x, y = view.project(view.eye + forward + 0.2 * right + 0.1 * up, 1280, 720)
    assert x > 640 and y > 360
    assert view.project(view.eye - forward, 1280, 720) is None  # behind the camera
    assert np.dot(forward, up) == pytest.approx(0.0) and right[2] == pytest.approx(0.0)


def test_view_of_pose_inverts_the_stage1a_camera_frame():
    view = C.look_at(np.array([1.0, 2.0, 1.45]), np.array([2.0, 0.5, 0.6]), 60.0)
    forward, up, right = view.axes()
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, -up, forward], axis=1)  # OpenCV axes, as robocasa_scene.Camera.render
    pose[:3, 3] = view.eye
    back = C.view_of_pose(pose, 60.0)
    assert (back.yaw, back.pitch) == pytest.approx((view.yaw, view.pitch))


def test_route_eases_between_keyframes_and_switches_visits_at_them():
    route, end = C.route_of(CONFIG["record"]["route"]["pair_0085"], 60.0)
    keys = CONFIG["record"]["route"]["pair_0085"]
    assert end == keys[-1]["t"]
    for key in keys:
        view, visit = route(key["t"])
        assert view.eye == pytest.approx(key["eye"]) and visit == key["visit"]
    switches = [k["visit"] for k in keys]
    assert 0 in switches and 1 in switches  # the recording shows at least one V switch
    with pytest.raises(SystemExit):
        C.route_of([{"t": 1.0, "eye": [0, 0, 0], "target": [1, 0, 0], "visit": 1},
                    {"t": 0.0, "eye": [0, 0, 0], "target": [1, 0, 0], "visit": 1}], 60.0)


def test_labels_move_clear_of_the_fixed_panels():
    panels = [(8, 600, 300, 112), (8, 8, 600, 24)]  # a list at the top left, the key hints at the bottom
    assert C.clear_of((500, 650, 100, 24), panels, 720) == (500, 650, 100, 24)  # no overlap: unchanged
    assert C.clear_of((200, 650, 100, 24), panels, 720) == (200, 574, 100, 24)  # under the list
    assert C.clear_of((200, 10, 100, 24), panels, 720) == (200, 34, 100, 24)  # above the key hints


def test_psnr():
    a = np.zeros((4, 4, 3), np.uint8)
    assert C.psnr(a, a) == float("inf")
    assert C.psnr(a, a + 1) == pytest.approx(20 * np.log10(255.0))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "local" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_texture_fetch_maps_assets_to_archives(tmp_path):
    fetch = _script("fetch_ar_sim_textures")
    wanted = {}
    fetch.add_path(wanted, "objects/objaverse/shaker/shaker_3/model.xml")
    fetch.add_path(wanted, "objects/lightwheel/stool/Stool019")
    fetch.add_path(wanted, "generative_textures/cabinet/tex047.png")
    assert wanted == {"objaverse": {"objaverse/shaker/shaker_3/"}, "objects_lightwheel": {"lightwheel/stool/Stool019/"},
                      "generative_textures": {"generative_textures/cabinet/tex047.png"}}
    links = {"objaverse": "https://utexas.box.com/s/abc123"}
    assert fetch.box_url(links, "objaverse") == "https://utexas.box.com/shared/static/abc123.zip"
    assert fetch.leaves({"a": ["x", {"b": "y"}], "c": 3}) == ["x", "y"]


def test_config_survives_the_json_run_record():
    import json

    assert json.loads(json.dumps(CONFIG)) == CONFIG  # run_folder compares the config with its JSON copy


def test_pair_fetch_lists_the_small_files_only():
    files = _script("fetch_ar_sim_pairs").wanted_files(CONFIG)
    assert files[:3] == ["meta.json", "visit_0/cameras.json", "visit_1/cameras.json"]
    assert all(f.endswith(".json") or "/rgb/" in f for f in files)
    assert len(files) == 3 + sum(len(v) for v in CONFIG["check"]["frames"])
