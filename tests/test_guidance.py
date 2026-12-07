"""AR action guidance: restore tasks, contact regions and scoring on synthetic stage-1a pairs with known geometry
(a drawer sliding along +x and a door hinged about +z), and the JSON form of the primitives."""

import dataclasses
import json

import numpy as np
import pytest

from affordance3d.guidance import primitives as G
from affordance3d.guidance import score as S
from affordance3d.guidance import tasks as T
from affordance3d.revisits.manifest import rotation

CONTACT = T.ContactConfig(hinge_min_fraction=0.5, closed_tol_rad=0.05, closed_tol_m=0.01, box_alignment_deg=5.0,
                          eps_m=1e-6)
SCORE = S.ScoreConfig(margin_in_plane_m=0.02, margin_off_plane_m=0.03, degenerate_radius_m=1e-6)
BOOT = S.BootstrapConfig(samples=200, seed=3, level=0.95)
PIVOT = np.array([1.0, 0.0, 0.5])
DOOR_BOX = np.array([[1.0, -0.02, 0.0], [1.4, 0.0, 1.0]])  # closed panel: 0.4 m wide along +x, 2 cm thick along y


def drawer(theta0=0.0, theta1=0.3):
    """Slides along +x (opening direction, range [0, 0.5]); closed box x in [-0.5, 0], y in [-0.2, 0.2], z in [0.1, 0.3]."""
    def at(theta):
        box = [[-0.5 + theta, -0.2, 0.1], [theta, 0.2, 0.3]]
        return {"theta": theta, "axis_world": [1.0, 0.0, 0.0], "pivot_world": [0.0, 0.0, 0.2],
                "body_pos": [theta - 0.25, 0.0, 0.2], "body_quat_wxyz": [1, 0, 0, 0], "aabb_world": box}

    return {"id": 1, "name": "cab_slidejoint", "fixture_type": "Drawer", "joint_type": "prismatic", "unit": "m",
            "range": [0.0, 0.5], "theta_closed": 0.0, "parent": None, "visits": [at(theta0), at(theta1)]}


def door(theta0=0.0, theta1=1.2):
    """Hinged about +z through PIVOT (range [0, 1.57]); the world-aligned box is the panel only when closed."""
    def at(theta):
        corners = np.array([[x, y, z] for x in DOOR_BOX[:, 0] for y in DOOR_BOX[:, 1] for z in DOOR_BOX[:, 2]])
        turned = (corners - PIVOT) @ rotation(np.array([0, 0, 1.0]), theta).T + PIVOT
        return {"theta": theta, "axis_world": [0.0, 0.0, 1.0], "pivot_world": PIVOT.tolist(), "body_pos": [1.2, 0, 0.5],
                "body_quat_wxyz": [1, 0, 0, 0], "aabb_world": [turned.min(0).tolist(), turned.max(0).tolist()]}

    return {"id": 2, "name": "cab_leftdoorhinge", "fixture_type": "HingeCabinet", "joint_type": "revolute", "unit": "rad",
            "range": [0.0, 1.57], "theta_closed": 0.0, "parent": None, "visits": [at(theta0), at(theta1)]}


def obj(oid, name, pos0, pos1):
    visit = lambda p: {"present": p is not None, "pos": p, "quat_wxyz": None if p is None else [1, 0, 0, 0]}
    return {"id": oid, "name": name, "category": "cup", "visits": [visit(pos0), visit(pos1)]}


def articulation(part):
    v0, v1 = part["visits"]
    return {"category": "articulation", "target": part["name"], "instance": part["id"], "before": {"theta": v0["theta"]},
            "after": {"theta": v1["theta"]}, "delta": v1["theta"] - v0["theta"], "carries": []}


def make_meta(parts=None, changes_objects=True):
    parts = [drawer(), door()] if parts is None else parts
    objects = [obj(3, "obj_00", [2.0, 1.0, 0.9], [3.0, 1.5, 0.9]), obj(4, "obj_01", None, [2.5, 0.5, 0.9]),
               obj(5, "obj_02", [4.0, 0.0, 0.9], None)]
    changes = [articulation(p) for p in parts]
    if changes_objects:
        changes += [{"category": c, "target": o["name"], "instance": o["id"]}
                    for c, o in zip(("rigid_move", "addition", "removal"), objects)]
    return {"pair": "pair_0001", "parts": parts, "objects": objects, "changes": changes}


@pytest.fixture
def meta():
    return make_meta()


def truth_and_oracle(meta):
    truth = T.pair_tasks(meta, CONTACT)
    return truth, T.oracle_tasks(truth)


def single(truth, target):
    return next(t for t in truth if t.group == "single" and t.steps[0].target == target)


def with_step(task, **changes):
    return G.Task(task.id, task.pair, task.kind, (dataclasses.replace(task.steps[0], **changes),))


def door_point(s, n=-0.01, z=0.5, theta=1.2):
    """World point on the door at visit 2: s along the panel width from the hinge, n across it, height z."""
    return tuple((rotation(np.array([0, 0, 1.0]), theta) @ np.array([s, n, 0.0]) + PIVOT + [0, 0, z - 0.5]).tolist())


def test_drawer_front_face_from_visit_two(meta):
    step = single(T.pair_tasks(meta, CONTACT), "cab_slidejoint").steps[0]
    assert step.region_status == G.REGION_OK and step.region.shape == "face"
    assert np.allclose(step.region.centre, [0.3, 0.0, 0.2])
    assert np.allclose(step.region.axes[2], [1, 0, 0]) and np.allclose(step.region.half, [0.2, 0.1, 0.0])
    assert step.delta == pytest.approx(-0.3) and step.theta_target == 0.0
    assert step.now_closed is False and step.target_closed is True


def test_door_slab_from_closed_visit_turned_to_visit_two(meta):
    step = single(T.pair_tasks(meta, CONTACT), "cab_leftdoorhinge").steps[0]
    assert step.region.shape == "slab"
    assert np.allclose(step.region.centre, door_point(0.3))  # middle of the outer half, mid-thickness, mid-height
    assert np.allclose(step.region.half, [0.5, 0.1, 0.01])
    assert step.delta == pytest.approx(-1.2)


def test_door_closed_at_visit_two_uses_visit_two_box():
    step = single(T.pair_tasks(make_meta([door(1.2, 0.0)], False), CONTACT), "cab_leftdoorhinge").steps[0]
    assert np.allclose(step.region.centre, [1.3, -0.01, 0.5])
    assert step.delta == pytest.approx(1.2) and step.now_closed is True


def test_task_layout(meta):
    truth = T.pair_tasks(meta, CONTACT)
    assert [t.id for t in truth] == ["pair_0001/all"] + [f"pair_0001/c{i}" for i in range(5)]
    kinds = [s.kind for s in truth[0].steps]
    assert kinds == [G.ARTICULATE, G.ARTICULATE, G.MOVE_OBJECT, G.TAKE_AWAY, G.MISSING]
    move, take, gone = truth[0].steps[2:]
    assert move.from_pos == (3.0, 1.5, 0.9) and move.to_pos == (2.0, 1.0, 0.9)
    assert take.position == (2.5, 0.5, 0.9) and gone.last_seen == (4.0, 0.0, 0.9)
    empty = T.pair_tasks({"pair": "pair_0002", "parts": [], "objects": [], "changes": []}, CONTACT)
    assert len(empty) == 1 and empty[0].steps == ()


def test_oracle_scores_perfect(meta):
    truth, oracle = truth_and_oracle(meta)
    rows, coverage = S.score_tasks(truth, oracle, SCORE)
    assert coverage == {"tasks_without_prediction": 0, "predictions_for_unknown_tasks": 0}
    for row in rows:
        assert row["missed"] == 0 and row["spurious"] == 0 and row["first_step_correct"] is True
        for s in row["steps"]:
            if s["kind"] == G.ARTICULATE:
                assert s["contact_valid"] is True and s["part_correct"] is True
                assert s["direction_error_deg"] == pytest.approx(0.0, abs=1e-4)
                assert s["magnitude_error"] == 0 and s["travel_error_m"] == 0
            else:
                assert all(s[k] == 0 for k in S.OBJECT_KEYS[s["kind"]])
    summary = S.summarise(rows, BOOT)
    assert summary["single"]["steps"]["articulate"]["contact_valid"]["mean"] == 1.0
    assert summary["pair"]["task"]["all_found"]["mean_ci"] == [1.0, 1.0]


def test_hinge_side_contact_is_invalid(meta):
    truth, _ = truth_and_oracle(meta)
    task = single(truth, "cab_leftdoorhinge")
    near_hinge = S.score_tasks([task], [with_step(task, region=None, contact=door_point(0.05))], SCORE)[0][0]
    assert near_hinge["steps"][0]["contact_valid"] is False
    inside_margin = S.score_tasks([task], [with_step(task, region=None, contact=door_point(0.19))], SCORE)[0][0]
    assert inside_margin["steps"][0]["contact_valid"] is True
    off_plane = S.score_tasks([task], [with_step(task, region=None, contact=door_point(0.3, n=0.05))], SCORE)[0][0]
    assert off_plane["steps"][0]["contact_valid"] is False


def test_reversed_direction_is_180_degrees(meta):
    truth, oracle = truth_and_oracle(meta)
    for target in ("cab_slidejoint", "cab_leftdoorhinge"):
        gt = single(truth, target)
        task = T.oracle_tasks([gt])[0]
        flipped = with_step(task, delta=-task.steps[0].delta)
        row = S.score_tasks([gt], [flipped], SCORE)[0][0]["steps"][0]
        assert row["direction_error_deg"] == pytest.approx(180.0, abs=1e-4)
        assert row["magnitude_error"] == pytest.approx(2 * abs(task.steps[0].delta))


def test_ten_percent_magnitude_error(meta):
    truth, _ = truth_and_oracle(meta)
    gt = single(truth, "cab_leftdoorhinge")
    pred = with_step(T.oracle_tasks([gt])[0], delta=1.1 * gt.steps[0].delta)
    row = S.score_tasks([gt], [pred], SCORE)[0][0]["steps"][0]
    assert row["magnitude_error_rel"] == pytest.approx(0.1)
    assert row["magnitude_error"] == pytest.approx(0.12)
    assert row["travel_error_m"] == pytest.approx(0.12 * np.hypot(0.3, 0.01))
    assert row["direction_error_deg"] == pytest.approx(0.0, abs=1e-4)


def test_rigid_move_position_error(meta):
    truth, _ = truth_and_oracle(meta)
    gt = single(truth, "obj_00")
    step = gt.steps[0]
    pred = G.Task(gt.id, gt.pair, gt.kind, (G.MoveObject(step.target, step.instance, step.from_pos, (2.1, 1.0, 0.9)),))
    row = S.score_tasks([gt], [pred], SCORE)[0][0]["steps"][0]
    assert row["from_error_m"] == 0 and row["to_error_m"] == pytest.approx(0.1)


def test_missed_spurious_and_order(meta):
    truth, oracle = truth_and_oracle(meta)
    gt, pred = truth[0], oracle[0]
    extra = G.TakeAway("obj_99", 99, (0.0, 0.0, 0.0))
    reordered = G.Task(pred.id, pred.pair, pred.kind, tuple(reversed(pred.steps[1:])) + (extra,))
    row = S.score_tasks([gt], [reordered], SCORE)[0][0]
    assert row["missed"] == 1 and row["spurious"] == 1 and row["first_step_correct"] is False
    assert row["steps"][0]["matched"] is False and row["steps"][0]["part_correct"] is False
    moved = single(truth, "obj_00")
    wrong_kind = G.Task(moved.id, moved.pair, moved.kind, (G.Missing("obj_00", 3, (2.0, 1.0, 0.9)),))
    row = S.score_tasks([moved], [wrong_kind], SCORE)[0][0]["steps"][0]
    assert row["kind_correct"] is False and row["to_error_m"] is None
    rows, coverage = S.score_tasks(truth, [], SCORE)
    assert coverage["tasks_without_prediction"] == len(truth) and all(r["missed"] == r["n_true"] for r in rows)


def test_contact_on_hinge_axis_has_no_direction(meta):
    truth, _ = truth_and_oracle(meta)
    gt = single(truth, "cab_leftdoorhinge")
    row = S.score_tasks([gt], [with_step(gt, region=None, contact=tuple(PIVOT.tolist()))], SCORE)[0][0]["steps"][0]
    assert row["direction_error_deg"] is None and row["contact_valid"] is False


def test_unavailable_region_when_neither_visit_closed():
    meta = make_meta([door(0.6, 1.2)], False)
    truth, oracle = truth_and_oracle(meta)
    step = truth[0].steps[0]
    assert step.region is None and step.contact is None and "no visit within 0.05 rad" in step.region_status
    counts = T.task_counts([meta], truth)
    assert counts["articulate"]["revolute"]["region_unavailable"] == 1
    row = S.score_tasks(truth, oracle, SCORE)[0][1]["steps"][0]
    assert row["contact_valid"] is None and row["direction_error_deg"] is None and row["travel_error_m"] is None
    assert row["magnitude_error"] == 0
    summary = S.summarise(S.score_tasks(truth, oracle, SCORE)[0], BOOT)
    assert summary["single"]["steps"]["articulate"]["contact_valid"]["n_na"] == 1


def test_carried_part_region_unavailable():
    parent, child = door(), drawer(0.1, 0.1)
    child["parent"] = parent["name"]
    meta = make_meta([parent], False)
    meta["parts"].append(child)
    meta["changes"].append(articulation(child))
    step = single(T.pair_tasks(meta, CONTACT), "cab_slidejoint").steps[0]
    assert step.region is None and "carried" in step.region_status


def test_json_round_trip(meta, tmp_path):
    truth, _ = truth_and_oracle(meta)
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(G.tasks_document(truth, "guidance_tasks", {"counts": {}})))
    header, loaded = G.load_tasks(path)
    assert header["kind"] == "guidance_tasks"
    assert [t.to_dict() for t in loaded] == [t.to_dict() for t in truth]
    simple = G.MoveObject("obj_00", 3, (1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
    assert G.step_from_dict(json.loads(json.dumps(simple.to_dict()))) == simple
    with pytest.raises(ValueError):
        G.step_from_dict({"kind": "teleport"})
    with pytest.raises(ValueError):
        G.MoveObject.from_dict({"target": "x", "instance": 1, "from": [0, 0], "to": [0, 0, 0]})


def test_bootstrap_is_seeded(meta):
    truth, oracle = truth_and_oracle(meta)
    rows = S.score_tasks(truth, [with_step(t, delta=1.1 * t.steps[0].delta) if t.steps and t.steps[0].kind == G.ARTICULATE
                                 else t for t in oracle], SCORE)[0]
    assert S.summarise(rows, BOOT) == S.summarise(rows, BOOT)
