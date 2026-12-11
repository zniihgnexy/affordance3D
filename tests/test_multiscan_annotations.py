import math

import numpy as np
import pytest

from affordance3d.multiscan import annotations as A


def _rz(degrees: float, translation: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    a = math.radians(degrees)
    transform = np.eye(4)
    transform[:3, :3] = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    transform[:3, 3] = translation
    return transform


def _flat(transform: np.ndarray) -> list[float]:
    return transform.flatten(order="F").tolist()  # how MultiScan stores it


def annotation(scan: str = "scene_00007_01") -> dict:
    return {
        "scanId": scan,
        "objects": [{"objectId": 1, "label": "wall_cabinet.1", "partIds": [1, 2, 3],
                     "obb": {"front": [0.0, -2.0, 0.0]}}],
        "parts": [
            {"partId": 1, "label": "door.1", "parentId": 3, "articulations": [
                {"type": "rotation", "origin": [1.0, 2.0, 0.5], "state": 1.2, "axis": [0.0, 0.0, -2.0],
                 "rangeMin": 0, "rangeMax": 1.57, "isClosed": False}]},
            {"partId": 2, "label": "drawer.4", "parentId": 3, "articulations": [
                {"type": "translation", "origin": [0.0, 0.0, 0.0], "state": 0.0, "axis": [0.0, 1.0, 0.0],
                 "rangeMin": 0, "rangeMax": 0.4, "isClosed": True}]},
            {"partId": 3, "label": "wall_cabinet.1"},
        ],
    }


def test_column_major_reads_the_translation_from_the_last_four_numbers() -> None:
    values = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3, 4, 5, 1]  # the layout of align.json

    matrix = A.column_major(values)

    assert matrix[:3, 3].tolist() == [3, 4, 5] and matrix[3].tolist() == [0, 0, 0, 1]
    with pytest.raises(ValueError):
        A.column_major(values[:-1])


def test_joints_reads_every_articulation_with_unit_axis_parent_and_owner() -> None:
    door, drawer = A.joints(annotation())

    assert (door.part_id, door.label, door.category, door.joint_type) == (1, "door.1", "door", "rotation")
    assert door.axis == (0.0, 0.0, -1.0) and door.parent_label == "wall_cabinet.1"
    assert door.object_label == "wall_cabinet.1" and not door.is_closed and door.state == 1.2
    assert drawer.category == "drawer" and drawer.joint_type == "translation" and drawer.is_closed


def test_joints_refuses_unknown_types_and_zero_axes() -> None:
    bad = annotation()
    bad["parts"][0]["articulations"][0]["type"] = "screw"
    with pytest.raises(ValueError):
        A.joints(bad)
    bad = annotation()
    bad["parts"][0]["articulations"][0]["axis"] = [0, 0, 0]
    with pytest.raises(ValueError):
        A.joints(bad)


def test_units_are_radians_and_metres_and_read_as_degrees_and_centimetres() -> None:
    assert A.STATE_UNIT == {"rotation": "rad", "translation": "m"}
    assert A.readable("rotation", math.pi / 2) == pytest.approx(90.0)
    assert A.readable("translation", 0.25) == pytest.approx(25.0)
    assert A.from_readable("rotation", 10.0) == pytest.approx(0.174533, abs=1e-6)
    assert A.from_readable("translation", 3.0) == pytest.approx(0.03)


def test_moved_carries_origin_and_axis_and_leaves_the_original_alone() -> None:
    door = A.joints(annotation())[0]

    turned = A.moved(door, _rz(90, (10.0, 0.0, 0.0)))

    assert turned.origin == pytest.approx((8.0, 1.0, 0.5)) and turned.axis == pytest.approx((0.0, 0.0, -1.0))
    assert door.origin == (1.0, 2.0, 0.5)  # frozen record, a new one is returned
    assert turned.state == door.state and turned.part_id == door.part_id


def test_root_transforms_compose_a_chain_of_reference_scans() -> None:
    to_00, to_01 = _rz(30, (1, 0, 0)), _rz(-10, (0, 2, 0))
    links = {"scene_00001_00": (None, np.eye(4)), "scene_00001_01": ("scene_00001_00", to_00),
             "scene_00001_02": ("scene_00001_01", to_01)}

    roots = A.root_transforms(links)
    b_to_a = A.pair_transform(roots, "scene_00001_01", "scene_00001_02")

    assert roots["scene_00001_02"][0] == "scene_00001_00"
    assert np.allclose(roots["scene_00001_02"][1], to_00 @ to_01)
    assert np.allclose(b_to_a, to_01)


def test_root_transforms_stop_on_missing_foreign_or_cyclic_references() -> None:
    with pytest.raises(ValueError, match="not in the dataset"):
        A.root_transforms({"scene_00001_01": ("scene_00001_00", np.eye(4))})
    with pytest.raises(ValueError, match="another scene"):
        A.root_transforms({"scene_00001_01": ("scene_00002_00", np.eye(4)), "scene_00002_00": (None, np.eye(4))})
    with pytest.raises(ValueError, match="cycle"):
        A.root_transforms({"scene_00001_00": ("scene_00001_01", np.eye(4)),
                           "scene_00001_01": ("scene_00001_00", np.eye(4))})


def test_reference_link_reads_align_json() -> None:
    target, transform = A.reference_link({"reference_scan_alignment": {"target_id": "scene_00000_00",
                                                                        "transformation": _flat(_rz(5, (1, 2, 3)))}})

    assert target == "scene_00000_00" and np.allclose(transform, _rz(5, (1, 2, 3)))
    assert A.reference_link({"coordinate_transform": _flat(np.eye(4))})[0] is None


def test_scan_names_and_object_front() -> None:
    assert A.scene_of("scene_00012_03") == "scene_00012" and A.scan_index("scene_00012_03") == 3
    assert A.object_front(annotation(), 2).tolist() == [0.0, -1.0, 0.0]
    assert A.object_front(annotation(), 9) is None
