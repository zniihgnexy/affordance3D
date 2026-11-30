"""Stage 1a camera walk: free floor space, viewpoints, routes and camera poses on a synthetic room."""

import numpy as np
import pytest

from affordance3d.revisits import tour as T

ROOM = np.array([[0.0, 0.0, 6.0, 4.0]])
WALLS = np.array([[0.0, 0.0, 6.0, 0.6], [0.0, 0.0, 0.6, 4.0]])  # counters along two walls
ISLAND = np.array([[2.5, 1.8, 3.5, 2.6]])
CFG = {"grid_m": 0.1, "clearance_m": 0.4, "look_bands_m": [1.2], "cluster_radius_m": 1.2, "height_m": 1.45,
       "standoff_m": [0.9, 1.8], "dwell_m": 0.8, "pan_deg": 15, "frames_per_visit": 60}


def always(eye, target):
    return True


def test_free_space_keeps_clearance_and_one_piece():
    grid, free = T.free_space(ROOM, np.concatenate([WALLS, ISLAND]), 0.1, 0.4)
    xy = grid.centre(np.argwhere(free))
    assert free.any()
    assert (xy[:, 1] >= 1.0 - 1e-9).all() and (xy[:, 0] >= 1.0 - 1e-9).all()
    inside_island = (xy[:, 0] > 2.1) & (xy[:, 0] < 3.9) & (xy[:, 1] > 1.4) & (xy[:, 1] < 3.0)
    assert not inside_island.any()


def test_clusters_split_by_height_band_and_distance():
    points = np.array([[1.0, 0.3, 0.5], [1.2, 0.3, 0.8], [1.1, 0.3, 1.9], [5.0, 0.3, 0.5]])
    clusters = T.cluster_targets(points, [1.2], 1.2)
    sizes = sorted(len(c) for c in clusters)
    assert sizes == [1, 1, 2]


def test_viewpoint_respects_standoff_and_line_of_sight():
    grid, free = T.free_space(ROOM, WALLS, 0.1, 0.4)
    target = np.array([3.0, 0.3, 0.9])
    v = T.choose_viewpoint(grid, free, target, 1.45, (0.9, 1.8), always)
    assert 0.9 <= np.linalg.norm(v.eye[:2] - target[:2]) <= 1.8 and v.eye[2] == 1.45 and free[v.cell]
    assert T.choose_viewpoint(grid, free, target, 1.45, (0.9, 1.8), lambda e, t: False) is None


def test_route_stays_on_free_cells_and_goes_round_the_island():
    grid, free = T.free_space(ROOM, np.concatenate([WALLS, ISLAND]), 0.1, 0.4)
    start, goal = tuple(grid.index([3.0, 1.2])), tuple(grid.index([3.0, 3.4]))
    path = T.route(free, start, goal)
    assert path[0] == start and path[-1] == goal
    assert all(free[c] for c in path)
    steps = np.abs(np.diff(np.array(path), axis=0))
    assert steps.max() <= 1


def test_route_between_disconnected_cells_is_empty():
    free = np.zeros((5, 5), bool)
    free[0, 0] = free[4, 4] = True
    assert T.route(free, (0, 0), (4, 4)) == []


def test_walk_has_the_frame_count_and_stays_free():
    points = np.array([[1.5, 0.3, 0.9], [4.5, 0.3, 0.9], [0.3, 3.0, 0.9], [3.0, 0.3, 1.9]])
    walk = T.plan_walk(ROOM, np.concatenate([WALLS, ISLAND]), points, CFG, always)
    eyes, targets = walk["eyes"], walk["targets"]
    assert eyes.shape == targets.shape == (60, 3) and len(walk["viewpoints"]) >= 3
    grid, free = T.free_space(ROOM, np.concatenate([WALLS, ISLAND]), 0.1, 0.4)
    cells = grid.index(eyes[:, :2])
    assert all(free[i, j] for i, j in cells)
    assert np.allclose(eyes[:, 2], 1.45)
    assert (np.linalg.norm(targets - eyes, axis=1) > 0.5).all()


def test_no_free_space_is_a_tour_error():
    with pytest.raises(T.TourError):
        T.plan_walk(ROOM, np.array([[-1.0, -1.0, 7.0, 5.0]]), np.array([[1.0, 1.0, 1.0]]), CFG, always)


def test_camera_pose_is_opencv_and_looks_at_the_target():
    eye, target = np.array([1.0, 2.0, 1.45]), np.array([3.0, 0.5, 0.8])
    pose = T.camera_poses(eye[None], target[None])[0]
    rot = pose[:3, :3]
    assert np.allclose(rot.T @ rot, np.eye(3)) and np.isclose(np.linalg.det(rot), 1.0)
    assert np.allclose(rot[:, 2], (target - eye) / np.linalg.norm(target - eye))
    assert rot[2, 1] < 0  # image down (camera y) points down in the world
    assert np.isclose(rot[2, 0], 0.0)  # no roll: camera x stays horizontal


def test_intrinsics_follow_the_vertical_field_of_view():
    K = T.intrinsics(640, 480, 60.0)
    assert np.isclose(K[1, 1], 240 / np.tan(np.deg2rad(30))) and K[0, 0] == K[1, 1]
    assert (K[0, 2], K[1, 2]) == (319.5, 239.5)


def test_second_visit_offsets_are_small_and_smooth():
    offsets = T.smooth_offsets(np.random.default_rng(0), 120, 0.08)
    assert offsets.shape == (120, 3) and np.abs(offsets).max() <= 0.08 + 1e-12
    assert np.abs(np.diff(offsets, axis=0)).max() < 0.02
