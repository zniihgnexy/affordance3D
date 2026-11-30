"""Stage 1a manifest: entry format, theta units and signs against recorded poses, change records, files on disk,
category statistics and the reproducibility comparison. Pairs are synthetic, written to tmp_path."""

import copy
import json

import numpy as np
import pytest
from PIL import Image

from affordance3d.revisits import manifest as M
from affordance3d.revisits.plan import allocate_pairs

W, H, FRAMES = 8, 6, 2
CFG = {"pairs": 1, "seed": 0,
       "changes": {"p_unchanged_pair": 0.0, "per_pair": [2, 2], "category_weights": {"articulation": 1.0, "removal": 1.0},
                   "min_delta": {"revolute_rad": 0.35, "prismatic_m": 0.08}},
       "scenes": {"move_min_distance_m": 0.3},
       "camera": {"width": W, "height": H, "frames_per_visit": FRAMES},
       "visibility": {"min_frames": 1},
       "check": {"pose_m": 1e-4, "pose_rad": 1e-3, "pose_check_max_m": 0.01}}


def quat_z(angle):
    return [np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]


def part_visit(theta, pos, quat, axis=(0.0, 0.0, 1.0), pivot=(1.0, 0.0, 0.5)):
    return {"theta": theta, "open_fraction": abs(theta) / 1.57, "axis_world": list(axis), "pivot_world": list(pivot),
            "body_pos": list(pos), "body_quat_wxyz": list(quat), "aabb_world": [[0, 0, 0], [1, 1, 1]]}


def door(theta0=0.0, theta1=1.2):
    """A door hinged about +z through (1, 0, 0.5); its body origin sits 0.4 m along +x from the hinge at theta 0."""
    def at(theta):
        c, s = np.cos(theta), np.sin(theta)
        return part_visit(theta, [1.0 + 0.4 * c, 0.4 * s, 0.5], quat_z(theta))

    return {"id": 1, "name": "cab_rightdoorhinge", "fixture": "cab", "fixture_type": "HingeCabinet",
            "joint_type": "revolute", "unit": "rad", "range": [0.0, 1.57], "theta_closed": 0.0, "eligible": True,
            "static_open": False, "visits": [at(theta0), at(theta1)]}


def drawer(theta=-0.2):
    """A drawer sliding along +y; opening is negative theta, so the body moves towards -y."""
    visit = part_visit(theta, [2.0, theta, 0.3], [1, 0, 0, 0], axis=(0.0, 1.0, 0.0), pivot=(2.0, 0.0, 0.3))
    return {"id": 2, "name": "stack_1_slidejoint", "fixture": "stack_1", "fixture_type": "Drawer",
            "joint_type": "prismatic", "unit": "m", "range": [-0.6, 0.0], "theta_closed": 0.0, "eligible": True,
            "static_open": True, "visits": [visit, copy.deepcopy(visit)]}


def cup(present1=False):
    pose = {"present": True, "pos": [0.5, 0.5, 0.9], "quat_wxyz": [1, 0, 0, 0], "aabb_world": [[0, 0, 0], [1, 1, 1]]}
    gone = {"present": False, "pos": None, "quat_wxyz": None, "aabb_world": None}
    return {"id": 3, "name": "obj_00", "category": "cup", "asset": "objects/x/cup/model.xml",
            "visits": [pose, copy.deepcopy(pose) if present1 else gone]}


def make_meta():
    parts, objects = [door(), drawer()], [cup()]
    changes = [{"category": "articulation", "target": "cab_rightdoorhinge", "instance": 1, "before": {"theta": 0.0},
                "after": {"theta": 1.2}, "delta": 1.2, "unit": "rad", "seen_frames": [2, 2]},
               {"category": "removal", "target": "obj_00", "instance": 3,
                "before": {"pos": [0.5, 0.5, 0.9], "quat_wxyz": [1, 0, 0, 0]}, "after": None, "seen_frames": [1, 0]}]
    visits = [{"dir": f"visit_{v}", "frames": FRAMES, "pose_check_max_m": 0.001, "pose_vs_plan_max": 0.0}
              for v in (0, 1)]
    return {"schema": M.SCHEMA, "pair": "pair_0000", "index": 0, "attempt": 0,
            "scene": {"layout": 3, "style": 7, "env_seed": 1, "object_slots": []},
            "planned_categories": ["articulation", "removal"], "conventions": M.CONVENTIONS, "parts": parts,
            "objects": objects, "changes": changes, "visits": visits, "walk": {"free_cells": 1, "viewpoints": []},
            "failed_attempts": []}


def write_pair(folder, meta):
    pair = folder / "pairs" / meta["pair"]
    for visit in meta["visits"]:
        v = pair / visit["dir"]
        for sub in M.FRAME_DIRS:
            (v / sub).mkdir(parents=True)
        for i in range(FRAMES):
            Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(v / "rgb" / f"{i:06d}.png")
            Image.fromarray(np.full((H, W), 1500, np.uint16)).save(v / "depth" / f"{i:06d}.png")
            Image.fromarray(np.zeros((H, W), np.uint16)).save(v / "mask" / f"{i:06d}.png")
        np.save(v / "instance_pixels.npy", np.zeros((FRAMES, 1 + len(meta["parts"]) + len(meta["objects"])), np.int32))
        (v / "cameras.json").write_text(json.dumps({"K": np.eye(3).tolist(), "cam_to_world": [np.eye(4).tolist()] * FRAMES}))
    (pair / "meta.json").write_text(json.dumps(meta))
    (pair / "timing.json").write_text(json.dumps({"total_s": 1.0}))
    return pair


@pytest.fixture
def run(tmp_path):
    meta = make_meta()
    write_pair(tmp_path, meta)
    (tmp_path / "manifest.json").write_text(json.dumps([M.manifest_entry(meta)]))
    return tmp_path


def test_manifest_entry_holds_scene_changes_and_every_theta():
    entry = M.manifest_entry(make_meta())
    assert entry["pair"] == "pair_0000" and (entry["layout"], entry["style"]) == (3, 7)
    assert entry["categories"] == ["articulation", "removal"]
    assert entry["thetas"] == {"cab_rightdoorhinge": [0.0, 1.2], "stack_1_slidejoint": [-0.2, -0.2]}
    assert entry["present"] == {"obj_00": [True, False]}
    assert entry["changes"][0]["unit"] == "rad" and entry["frames"] == [FRAMES, FRAMES]
    assert json.loads(json.dumps(entry)) == entry


def test_rotation_helpers_agree():
    assert np.allclose(M.rotation([0, 0, 1], np.pi / 2) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(M.quat_matrix(quat_z(0.7)), M.rotation([0, 0, 1], 0.7))
    assert M.angle_between(np.eye(3), M.rotation([1, 0, 0], 0.3)) == pytest.approx(0.3)


def test_consistent_revolute_and_prismatic_parts_pass():
    assert M.part_motion_errors(door(), 1e-4, 1e-3) == []
    moving = drawer()
    moving["visits"][1] = part_visit(-0.5, [2.0, -0.5, 0.3], [1, 0, 0, 0], axis=(0, 1, 0), pivot=(2, 0, 0.3))
    assert M.part_motion_errors(moving, 1e-4, 1e-3) == []


def test_wrong_sign_of_theta_is_caught():
    part = door()
    part["visits"][1]["theta"] = -1.2
    part["range"] = [-1.57, 1.57]
    assert M.part_motion_errors(part, 1e-4, 1e-3)


def test_degrees_instead_of_radians_are_caught():
    part = door(0.0, 1.2)
    part["visits"][1]["theta"] = float(np.degrees(1.2))
    part["range"] = [0.0, 90.0]
    assert M.part_motion_errors(part, 1e-4, 1e-3)


def test_centimetres_instead_of_metres_are_caught():
    moving = drawer()
    moving["visits"][1] = part_visit(-50.0, [2.0, -0.5, 0.3], [1, 0, 0, 0], axis=(0, 1, 0), pivot=(2, 0, 0.3))
    moving["range"] = [-60.0, 0.0]
    assert M.part_motion_errors(moving, 1e-4, 1e-3)


def test_unit_label_must_match_joint_type():
    part = door()
    part["unit"] = "deg"
    assert M.part_motion_errors(part, 1e-4, 1e-3)


def test_change_records_match_the_visits():
    assert M.change_errors(make_meta(), CFG) == []
    meta = make_meta()
    meta["parts"][1]["visits"][1]["theta"] = -0.3  # a drawer moved with no recorded change
    assert any("without a recorded change" in e for e in M.change_errors(meta, CFG))
    meta = make_meta()
    meta["objects"][0]["visits"][1] = meta["objects"][0]["visits"][0]  # a removal that left the object there
    assert any("present" in e for e in M.change_errors(meta, CFG))
    meta = make_meta()
    meta["changes"][1]["seen_frames"] = [0, 0]
    assert any("seen in 0 frames" in e for e in M.change_errors(meta, CFG))


def test_change_below_the_minimum_is_caught():
    meta = make_meta()
    meta["parts"][0] = door(0.0, 0.2)
    meta["changes"][0].update(after={"theta": 0.2}, delta=0.2)
    assert any("below the minimum" in e for e in M.change_errors(meta, CFG))


def test_check_run_passes_on_a_consistent_pair(run):
    cfg = dict(CFG, changes=dict(CFG["changes"]))
    plans = allocate_pairs(1, 0.0, (2, 2), cfg["changes"]["category_weights"], 0)
    assert sorted(plans[0].categories) == ["articulation", "removal"]
    report = M.check_run(run, cfg)
    assert report["errors"] == []
    assert report["stats"]["per_category"]["articulation"] == 1 and report["disk_bytes"] > 0
    assert json.loads((run / "check.json").read_text())["pairs_checked"] == 1


def test_check_run_reports_missing_frames_and_manifest_drift(run):
    (run / "pairs" / "pair_0000" / "visit_1" / "depth" / "000001.png").unlink()
    entries = json.loads((run / "manifest.json").read_text())
    entries[0]["thetas"]["cab_rightdoorhinge"] = [0.0, 1.0]
    (run / "manifest.json").write_text(json.dumps(entries))
    errors = M.check_run(run, CFG)["errors"]
    assert any("depth/000001.png missing" in e for e in errors)
    assert any("manifest entry differs" in e for e in errors)


def test_category_stats_counts_and_shares():
    entries = [{"categories": []}, {"categories": ["articulation", "addition"]}, {"categories": ["articulation"]}]
    stats = M.category_stats(entries)
    assert stats["pairs"] == 3 and stats["unchanged_pairs"] == 1 and stats["changes"] == 3
    assert stats["per_category"] == {"articulation": 2, "rigid_move": 0, "addition": 1, "removal": 0}
    assert stats["share"]["articulation"] == pytest.approx(2 / 3, abs=1e-4)
    assert stats["pairs_by_number_of_changes"] == {"0": 1, "1": 1, "2": 1}


def test_compare_pairs_ignores_timing_and_finds_changed_files(tmp_path):
    a, b = write_pair(tmp_path / "a", make_meta()), write_pair(tmp_path / "b", make_meta())
    (b / "timing.json").write_text(json.dumps({"total_s": 99.0}))
    assert M.compare_pairs(a.parent, b.parent, ["pair_0000"])["differences"] == {}
    Image.fromarray(np.ones((H, W, 3), np.uint8)).save(b / "visit_0" / "rgb" / "000000.png")
    assert M.compare_pairs(a.parent, b.parent, ["pair_0000"])["differences"] == {"pair_0000": ["visit_0/rgb/000000.png"]}


def rider():
    """A button fixed on the door 0.3 m from the hinge: its own theta stays 0, its pose follows the door."""
    def at(theta_door):
        c, s = np.cos(theta_door), np.sin(theta_door)
        tip = [1.0 + 0.3 * c, 0.3 * s, 0.6]
        return part_visit(0.0, tip, quat_z(theta_door), axis=(c, s, 0.0), pivot=tip)

    return {"id": 4, "name": "cab_button_joint", "fixture": "cab", "fixture_type": "HingeCabinet",
            "joint_type": "prismatic", "unit": "m", "range": [0.0, 0.002], "theta_closed": 0.0, "eligible": False,
            "static_open": False, "parent": "cab_rightdoorhinge", "visits": [at(0.0), at(1.2)]}


def test_parts_carried_by_a_changed_part_move_with_it(tmp_path):
    meta = make_meta()
    meta["parts"].append(rider())
    meta["changes"][0]["carries"] = ["cab_button_joint"]
    assert M.carried(meta) == {"cab_button_joint"}
    assert M.part_motion_errors(meta["parts"][-1], 1e-4, 1e-3)  # judged alone it would look wrong
    write_pair(tmp_path, meta)
    (tmp_path / "manifest.json").write_text(json.dumps([M.manifest_entry(meta)]))
    assert M.check_run(tmp_path, CFG)["errors"] == []


def test_a_carried_part_that_changes_its_own_theta_is_caught(tmp_path):
    meta = make_meta()
    meta["parts"].append(rider())
    meta["parts"][-1]["visits"][1]["theta"] = 0.001
    write_pair(tmp_path, meta)
    (tmp_path / "manifest.json").write_text(json.dumps([M.manifest_entry(meta)]))
    errors = M.check_run(tmp_path, CFG)["errors"]
    assert any("theta changed on a carried part" in e for e in errors)
