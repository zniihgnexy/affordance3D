import numpy as np
import pytest

from affordance3d.multiscan.mesh import Mesh
from affordance3d.multiscan.render import pixel_rays, render

pytest.importorskip("open3d")

K = np.array([[10.0, 0.0, 1.5], [0.0, 10.0, 1.5], [0.0, 0.0, 1.0]])


def _plane(z: float) -> Mesh:
    vertices = np.array([[-5, -5, z], [5, -5, z], [5, 5, z], [-5, 5, z]], float)
    colours = np.array([[100, 150, 200], [100, 150, 200], [100, 150, 200], [100, 150, 200]], np.uint8)
    return Mesh(vertices=vertices, colours=colours, faces=np.array([[0, 1, 2], [0, 2, 3]]),
                face_part=np.array([7, 7]), face_object=np.array([1, 1]))


def test_pixel_rays_go_through_pixel_centres_with_unit_depth() -> None:
    rays = pixel_rays(K, (4, 4))

    assert rays.shape == (16, 3) and np.all(rays[:, 2] == 1)
    np.testing.assert_allclose(rays[0], [-0.15, -0.15, 1.0])


def test_render_gives_depth_along_the_camera_axis_colour_and_face() -> None:
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[1, :3, 3] = [0.0, 0.0, -1.0]  # one metre further back

    shot = render(_plane(2.0), K, poses, (4, 4))

    np.testing.assert_allclose(shot.depth[0], 2.0, rtol=1e-6)   # z depth, not ray length
    np.testing.assert_allclose(shot.depth[1], 3.0, rtol=1e-6)
    assert np.all(shot.rgb == [100, 150, 200]) and set(np.unique(shot.face)) <= {0, 1}


def test_render_marks_misses() -> None:
    away = np.eye(4)
    away[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking along -z, away from the plane

    shot = render(_plane(2.0), K, away[None], (4, 4))

    assert np.all(np.isinf(shot.depth)) and np.all(shot.face == -1) and np.all(shot.rgb == 0)
