import numpy as np
import pytest

from affordance3d.explain import multiscan_noise as N
from affordance3d.explain import multiscan_report as MR
from affordance3d.explain.multiscan_pair import OBJECT_BASE, build_truth, face_labels, owners
from affordance3d.explain.multiscan_run import front_shift
from affordance3d.explain.scene import OBJECT, PART, PART_STATE, UNCHANGED
from affordance3d.multiscan.mesh import Mesh
from affordance3d.multiscan.pairset import changed_pairs, misaligned_pairs


def _art(kind: str, axis=(0, 0, 1), state=0.0) -> list[dict]:
    return [{"type": kind, "axis": list(axis), "origin": [1.0, 0.0, 0.0], "rangeMin": 0.0, "rangeMax": 1.5,
             "state": state}]


def _annotation() -> dict:
    parts = [
        {"partId": 1, "label": "cabinet.body", "parentId": None},
        {"partId": 2, "label": "door", "parentId": 1, "articulations": _art("rotation", (0, 0, 2), 0.2)},
        {"partId": 3, "label": "knob", "parentId": 2},
        {"partId": 4, "label": "drawer", "parentId": 1, "articulations": _art("translation", (1, 0, 0), 0.0)},
        {"partId": 5, "label": "lid", "parentId": 4, "articulations": _art("rotation")},   # articulated child
        {"partId": 6, "label": "window", "parentId": None, "articulations": _art("rotation")},
        {"partId": 7, "label": "chair.seat", "parentId": None},
    ]
    objects = [{"objectId": 1, "label": "cabinet", "mobilityType": "fixed", "partIds": [1, 2, 3, 4, 5]},
               {"objectId": 2, "label": "chair", "mobilityType": "movable", "partIds": [7]},
               {"objectId": 3, "label": "window", "mobilityType": "arch", "partIds": [6]}]
    return {"parts": parts, "objects": objects}


def _row(part_a: int, part_b: int, changed: bool, delta: float, ambiguous: bool = False) -> dict:
    return {"part_a": part_a, "part_b": part_b, "changed": changed, "delta": delta, "ambiguous": ambiguous}


def test_owners_map_each_part_to_its_nearest_articulated_ancestor() -> None:
    own = owners(_annotation())

    assert own == {2: 2, 3: 2, 4: 4, 5: 5, 6: 6}  # body and chair seat have none


def test_build_truth_units_joint_types_and_truth() -> None:
    rows = [_row(2, 12, True, 0.5), _row(4, 14, False, 0.01), _row(6, 16, True, 0.4, ambiguous=True)]

    truth = build_truth(_annotation(), _annotation(), rows)

    parts = {u.name: u for u in truth.units if u.kind == PART}
    door, drawer, lid, window = parts["door#2"], parts["drawer#4"], parts["lid#5"], parts["window#6"]
    assert door.joint_type == "revolute" and drawer.joint_type == "prismatic"      # rotation, translation
    np.testing.assert_allclose(door.axis, [0, 0, 1])                               # normalised
    assert door.ids == (2, 3)                                                     # the knob moves with the door
    assert door.theta0 == pytest.approx(0.2) and door.range == (0.0, 1.5)
    assert door.gt == PART_STATE and door.gt_delta == pytest.approx(0.5)          # radians
    assert drawer.gt == UNCHANGED and drawer.gt_delta is None
    assert lid.parent == drawer.uid and door.parent is None
    assert truth.scored == frozenset({door.uid, drawer.uid})                      # ambiguous and unpaired: no truth
    assert window.uid not in truth.scored and lid.uid not in truth.scored
    assert set(truth.rows) == {door.uid, drawer.uid, window.uid}


def test_build_truth_objects_and_scan_b_labels() -> None:
    rows = [_row(2, 12, True, 0.5)]
    b = _annotation()
    for p in b["parts"]:  # scan b numbers its parts differently
        p["partId"] += 10
        p["parentId"] = None if p["parentId"] is None else p["parentId"] + 10

    truth = build_truth(_annotation(), b, rows)

    objects = [u for u in truth.units if u.kind == OBJECT]
    assert [u.name for u in objects] == ["chair#2"]                               # movable, has its own parts
    assert objects[0].ids == (OBJECT_BASE + 2,) and objects[0].pose[1] is None
    assert truth.labels_a[("object", 2)] == OBJECT_BASE + 2
    assert truth.labels_b == {12: 2, 13: 2}                                       # scan b door and knob -> door
    assert truth.unit_of_id[3] == truth.unit_of_id[2]


def test_face_labels_prefer_parts_over_objects() -> None:
    mesh = Mesh(vertices=np.zeros((3, 3)), colours=np.zeros((3, 3), np.uint8), faces=np.zeros((4, 3), np.int64),
                face_part=np.array([2, 3, 7, 0]), face_object=np.array([1, 1, 2, 0]))
    labels = {2: 2, 3: 3, ("object", 2): OBJECT_BASE + 2}

    np.testing.assert_array_equal(face_labels(mesh, labels), [2, 3, OBJECT_BASE + 2, 0])


def test_front_shift_measures_the_front_face_along_the_axis() -> None:
    box = np.array([[x, y, 0.0] for x in np.linspace(0, 0.4, 41) for y in (0.0, 0.3)])
    moved = box + [0.12, 0.0, 0.0]

    assert front_shift(np.array([2.0, 0, 0]), box, moved, 0.98) == pytest.approx(0.12)
    assert front_shift(np.array([1.0, 0, 0]), box, np.zeros((0, 3)), 0.98) is None


def test_changed_and_misaligned_pairs() -> None:
    summary = [{"pair": "s1", "changed": 2, "joints_a": 5, "joints_b": 5, "unmatched_a": 1, "unmatched_b": 1},
               {"pair": "s2", "changed": 0, "joints_a": 1, "joints_b": 1, "unmatched_a": 1, "unmatched_b": 0},
               {"pair": "s3", "changed": 1, "joints_a": 10, "joints_b": 0, "unmatched_a": 5, "unmatched_b": 0}]

    assert changed_pairs(summary) == ["s1", "s3"]
    assert misaligned_pairs(summary, 0.4) == ["s2", "s3"]   # 1/2 and 5/10 unmatched; s1 2/10


def _unit(uid: int, gt: str, joint: str = "revolute", m: str | None = "unchanged", delta=None, gt_delta=None,
          kind: str = "part") -> dict:
    return {"uid": uid, "kind": kind, "joint_type": joint, "gt": gt, "gt_delta": gt_delta, "m": m, "delta": delta,
            "generous": PART_STATE if m == PART_STATE else UNCHANGED}


def _pair(name: str, scored: list[int], units: list[dict], mesh_delta: dict, misaligned: bool = False) -> dict:
    return {"pair": name, "scored": scored, "misaligned": misaligned, "mesh_delta": mesh_delta,
            "methods": {"ladder": {"units": units, "added": [{"area": 0.01, "truth": -1}]}}}


def test_report_scores_only_units_with_truth_and_counts_the_rest() -> None:
    units = [_unit(0, PART_STATE, gt_delta=0.5, m=PART_STATE, delta=0.45),
             _unit(1, UNCHANGED, joint="prismatic"),
             _unit(2, UNCHANGED),                                   # unpaired part: no truth
             _unit(3, UNCHANGED, kind=OBJECT, m="removed")]         # object: no truth
    pair = _pair("scene_00001_00__01", [0, 1], units, {"0": 0.4})

    kept = MR.scored([pair])[0]["methods"]["ladder"]["units"]
    counts = MR.counts([pair])
    other = MR.unscored([pair], ["ladder"])["ladder"]

    assert [u["uid"] for u in kept] == [0, 1]
    assert counts == {"pairs": 1, "scenes": 1, "pairs_with_changed_part": 1, "changed_parts": 1,
                      "changed_revolute": 1, "changed_prismatic": 0, "unchanged_parts": 1, "parts_without_truth": 1,
                      "objects_without_truth": 1}
    assert other == {"objects_in_memory_checked": 1, "objects_deleted": 1, "additions_reported": 1,
                     "additions_per_pair": 1.0}


def test_mesh_truth_replaces_the_annotated_change_and_drops_unmeasured_parts() -> None:
    units = [_unit(0, PART_STATE, gt_delta=0.5, m=PART_STATE, delta=0.45),
             _unit(1, PART_STATE, gt_delta=0.3, m=PART_STATE, delta=0.3)]
    pair = _pair("scene_00001_00__01", [0, 1], units, {"0": 0.4, "1": None})

    out = MR.mesh_truth([pair])[0]["methods"]["ladder"]["units"]

    assert [(u["uid"], u["gt_delta"]) for u in out] == [(0, 0.4)]


def test_choose_tolerance_takes_the_smallest_tolerance_with_no_unit_over_the_line() -> None:
    cfg = {"noise_check": {"tolerance_grid_m": [0.02, 0.03, 0.04]},
           "noise_line": {"area_m2": 0.002, "fraction": 0.2}}
    over = {"uid": 0, "observed": 0.01, "vanished": 0.005, "recoloured": 0.0}       # 50 cm^2 and 50%: over
    big = {"uid": 1, "observed": 2.0, "vanished": 0.2, "recoloured": 0.0}           # 10%: under the share
    grid = lambda units: {"units": units, "appeared_clusters_m2": [0.5]}           # noqa: E731
    sensor = [{"pair": "scan", "grid": [grid([over, big]), grid([big]), grid([])]}]

    rule = N.choose_tolerance(sensor, cfg)

    assert rule["tol_abs_m"] == 0.03 and rule["found"]
    assert [r["units_over_noise_line"] for r in rule["grid"]] == [1, 0, 0]


def test_choose_tolerance_reports_when_no_grid_value_is_quiet() -> None:
    cfg = {"noise_check": {"tolerance_grid_m": [0.02]}, "noise_line": {"area_m2": 0.002, "fraction": 0.2}}
    over = {"uid": 0, "observed": 0.01, "vanished": 0.005, "recoloured": 0.0}

    rule = N.choose_tolerance([{"pair": "scan", "grid": [{"units": [over], "appeared_clusters_m2": []}]}], cfg)

    assert rule == {**rule, "tol_abs_m": None, "found": False}


def test_bin_quantiles_drop_plainly_occluded_projections() -> None:
    rows = np.array([[0.7, 0.01], [0.8, 0.03], [0.9, -0.5], [1.7, 0.02]])

    bins = N.bin_quantiles(rows, [0.5, 1.0, 2.0], 1.0, 0.1)

    assert bins[0] == {"from_m": 0.5, "to_m": 1.0, "n": 2, "q": pytest.approx(0.03)}
    assert bins[1]["n"] == 1 and bins[1]["q"] == pytest.approx(0.02)


def test_a_pixel_without_a_surface_is_unknown_not_free_space() -> None:
    from affordance3d.explain.evidence import see_through
    from affordance3d.explain.multiscan_pair import unknown_as_unseen
    from affordance3d.explain.scene import make_frames

    K = np.array([[10.0, 0.0, 4.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]])
    depth = np.full((2, 9, 9), np.inf, np.float32)          # nothing measured anywhere
    depth[:, :, 7:] = 1.0                                   # except a wall on the right
    rgb = np.zeros((2, 9, 9, 3), np.uint8)
    poses = np.stack([np.eye(4), np.eye(4)])
    ev = {"tol_abs_m": 0.02, "tol_rel": 0.01}
    points = np.array([[0.0, 0.0, 2.0],                     # in front of the camera, where nothing was measured
                       [0.3, 0.0, 2.0]])                    # behind the wall (pixel 5.5 -> 6; window reaches it)

    free = see_through(points, None, make_frames(K, poses, depth, rgb, 3), ev)
    unknown = see_through(points, None, unknown_as_unseen(K, poses, depth, rgb, 3), ev)

    assert free.contra.tolist() == [2, 0]                   # stage 2a's reading: seen through in both frames
    assert unknown.contra.tolist() == [0, 0] and unknown.conf_ok.tolist() == [0, 0]
