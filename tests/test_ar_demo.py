"""AR change-highlight demo (issue AFFO-37): the values it writes, the joint geometry of its arrows, the view choice
and the carried-over ghost."""

from pathlib import Path

import numpy as np
import pytest

from affordance3d.experiment import load_config
from affordance3d.frames import Frame
from report import ar_demo_draw as D
from report import ar_demo_scene as S
from report import ar_demo_xray as X
from tests.conftest import TEST_HW, TEST_K, pose

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs/report/ar_demo.yaml")


def part(joint: str, closed: float = 0.0, thetas=(0.0, 0.0), axis=(0.0, 0.0, 1.0), pivot=(0.0, 0.0, 0.0),
         fixture: str = "HingeCabinet", name: str = "p", static: bool = False, pid: int = 1) -> dict:
    visit = {"axis_world": list(axis), "pivot_world": list(pivot)}
    return {"id": pid, "name": name, "fixture_type": fixture, "joint_type": joint, "theta_closed": closed,
            "unit": "rad" if joint == "revolute" else "m", "static_open": static,
            "visits": [{**visit, "theta": thetas[0], "open_fraction": 0.0 if thetas[0] == closed else 0.5},
                       {**visit, "theta": thetas[1], "open_fraction": 0.0 if thetas[1] == closed else 0.5}]}


def test_amount_is_centimetres_for_drawers_and_degrees_for_doors():
    assert S.amount(part("prismatic"), 0.0, -0.290933) == pytest.approx(29.0933)
    assert S.amount(part("revolute"), 0.0, -0.611602) == pytest.approx(35.0422, abs=1e-3)


def test_articulation_text_matches_meta_within_rounding():
    drawer = part("prismatic", thetas=(0.0, -0.290933))
    text, value = S.articulation_text(drawer, {"before": {"theta": 0.0}, "after": {"theta": -0.290933}}, CONFIG["text"])
    assert text == "上次：关着 → 现在：拉开 29 cm" and value == pytest.approx(29.0933)
    door = part("revolute", thetas=(0.0, -1.016742))
    text, value = S.articulation_text(door, {"before": {"theta": 0.0}, "after": {"theta": -1.016742}}, CONFIG["text"])
    assert text == "上次：关着 → 现在：打开 58 度" and round(value) == 58
    closing = S.articulation_text(door, {"before": {"theta": -0.5}, "after": {"theta": 0.0}}, CONFIG["text"])[0]
    assert "关上了" in closing


def test_names_fall_back_to_defaults():
    names = CONFIG["names"]
    assert S.part_name(part("prismatic", fixture="Drawer"), names["parts"]) == "抽屉"
    assert S.part_name(part("revolute", fixture="UnknownThing"), names["parts"]) == "柜门"
    assert S.object_name("mayonnaise", names["objects"]) == "蛋黄酱"
    assert S.object_name("cheese_grater", names["objects"]) == "cheese grater"


def test_move_points_turns_about_the_pivot_and_slides_along_the_axis():
    door = part("revolute", axis=(0.0, 0.0, 1.0), pivot=(1.0, 0.0, 0.0))
    moved = S.move_points(np.array([[2.0, 0.0, 0.5]]), door, 1, np.pi / 2)
    np.testing.assert_allclose(moved, [[1.0, 1.0, 0.5]], atol=1e-9)
    drawer = part("prismatic", axis=(0.0, 2.0, 0.0))
    np.testing.assert_allclose(S.move_points(np.zeros((1, 3)), drawer, 1, -0.3), [[0.0, -0.3, 0.0]])


def test_motion_path_runs_from_the_old_place_to_the_current_one():
    drawer = part("prismatic", axis=(1.0, 0.0, 0.0), thetas=(0.0, -0.3))
    path = S.motion_path(np.array([5.0, 0.0, 0.0]), drawer, 0.0, -0.3, 4)
    np.testing.assert_allclose(path[0], [5.3, 0.0, 0.0])
    np.testing.assert_allclose(path[-1], [5.0, 0.0, 0.0])
    assert len(path) == 4


def test_nearest_pose_weighs_rotation():
    poses = np.stack([pose(0.0, (0.3, 0, 0)), pose(90.0, (0.05, 0, 0)), pose(0.0, (0.1, 0, 0))])
    assert S.nearest_pose(poses, pose(0.0), 0.5) == 2
    assert S.nearest_pose(poses, pose(90.0), 0.5) == 1


def test_walk_frames_go_backwards_when_the_view_is_early():
    assert S.walk_frames(10, 3, 120) == [7, 8, 9]
    assert S.walk_frames(1, 3, 120) == [4, 3, 2]
    assert S.walk_frames(118, 3, 120) == [115, 116, 117]


def test_safe_counts_ignore_the_border():
    mask = np.zeros((10, 10), int)
    mask[0, :] = 1
    mask[4:6, 4:6] = 2
    assert S.safe_counts(mask, 2, 3).tolist() == [32, 0, 4]


def fake_pair(now_pixels: np.ndarray, last_pixels: np.ndarray, frames: int) -> S.Pair:
    meta = {"pair": "pair_x", "changes": [{"category": "articulation", "target": "door", "before": {"theta": 0.0},
                                           "after": {"theta": -0.6}},
                                          {"category": "removal", "target": "obj", "distance_m": None}],
            "parts": [part("revolute", thetas=(0.0, -0.6), name="door", pid=1),
                      part("prismatic", thetas=(-0.2, -0.2), name="drawer", static=True, fixture="Drawer", pid=2)],
            "objects": [{"id": 3, "name": "obj", "category": "mug"}]}
    poses = np.stack([pose(0.0, (0.1 * k, 0, 0)) for k in range(frames)])
    visits = (S.Visit(Path("."), TEST_K, poses, last_pixels), S.Visit(Path("."), TEST_K, poses, now_pixels))
    return S.Pair("pair_x", meta, visits)


def test_choose_view_takes_the_frame_where_the_weakest_mark_is_best_seen():
    # columns: background, door, drawer, removed object; the removed object counts in the first visit
    now = np.array([[0, 900, 900, 0], [0, 400, 500, 0], [0, 900, 100, 0]])
    last = np.array([[0, 0, 0, 50], [0, 0, 0, 450], [0, 0, 0, 900]])
    pair = fake_pair(now, last, 3)
    found = S.marks(pair, CONFIG)
    assert [m.kind for m in found] == ["articulation", "removal", "static_open"]
    assert found[1].title == "不见了：马克杯"
    frame, triple, score = S.choose_view(pair, found, 0.5)
    assert frame == 1 and score == 400 and {m.kind for m in triple} == {"articulation", "removal", "static_open"}


def test_choose_view_needs_all_three_kinds():
    pair = fake_pair(np.zeros((2, 4), int), np.zeros((2, 4), int), 2)
    found = [m for m in S.marks(pair, CONFIG) if m.kind != "static_open"]
    with pytest.raises(ValueError):
        S.choose_view(pair, found, 0.5)


def test_carry_over_into_the_same_view_returns_the_same_pixels():
    h, w = TEST_HW
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[10:20, 10:30] = (200, 50, 10)
    mask = np.zeros((h, w), int)
    mask[10:20, 10:30] = 7
    frame = Frame(0, rgb, np.full((h, w), 2.0, np.float32), TEST_K, pose())
    image, seen = D.carry_over(frame, mask, 7, frame, 0.03, 0)
    assert (seen == (mask == 7)).all()
    assert (image[seen] == (200, 50, 10)).all()


def test_carry_over_hides_points_behind_a_nearer_surface():
    h, w = TEST_HW
    mask = np.zeros((h, w), int)
    mask[10:20, 10:30] = 7
    last = Frame(0, np.zeros((h, w, 3), np.uint8), np.full((h, w), 2.0, np.float32), TEST_K, pose())
    now = Frame(1, np.zeros((h, w, 3), np.uint8), np.full((h, w), 1.0, np.float32), TEST_K, pose())
    assert not D.carry_over(last, mask, 7, now, 0.03, 0)[1].any()


def test_ramp():
    assert D.ramp(-1.0, 0.0, 0.4) == 0.0
    assert D.ramp(0.2, 0.0, 0.4) == pytest.approx(0.5)
    assert D.ramp(9.0, 0.0, 0.4) == 1.0


def test_behind_keeps_what_was_seen_behind_the_closed_door():
    h, w = TEST_HW
    door_now = np.zeros((h, w), int)
    door_now[10:30, 10:40] = 5  # the closed door, 1 m away
    wall = np.zeros((h, w, 3), np.uint8)
    wall[...] = (10, 200, 30)
    last_mask = np.zeros((h, w), int)
    last_mask[20:25, 20:25] = 9  # an object in there last time
    last = Frame(0, wall, np.full((h, w), 2.0, np.float32), TEST_K, pose())
    now = Frame(1, np.zeros((h, w, 3), np.uint8), np.where(door_now == 5, 1.0, 2.0).astype(np.float32), TEST_K, pose())
    image, seen, ids = X.behind(last, last_mask, now, door_now, 5, 0.03, 0)
    assert (seen == (door_now == 5)).all()
    assert (image[seen] == (10, 200, 30)).all()
    assert (ids[20:25, 20:25] == 9).all() and (ids[~seen] == 0).all()


def test_contents_names_the_objects_seen_inside():
    pair = fake_pair(np.zeros((1, 4), int), np.zeros((1, 4), int), 1)
    ids = np.zeros((20, 20), int)
    ids[:10, :16] = 3  # 160 pixels of the mug (id 3; two parts come first)
    assert X.contents(pair, ids, 150, CONFIG["names"]["objects"]) == ["马克杯"]
    assert X.contents(pair, ids, 200, CONFIG["names"]["objects"]) == []
