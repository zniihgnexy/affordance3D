"""Depth, colour and face id of a MultiScan mesh seen from recorded camera poses (stage 2b, AFFO-74).

Stage 2b renders each scan's depth from the scan's own mesh at the scan's own recorded camera poses, at the LiDAR
depth image's geometry (192 x 256, the colour intrinsics scaled by 2/15), because the sensor depth streams cannot be
downloaded in reasonable time from the server (about 0.5 MB/s in total; 105 GB for the scans needed). Rendered depth
keeps the real geometry, the holes of the reconstruction, the real camera paths and occlusions, and the dataset's
cross-scan alignment; it drops the per-frame sensor noise, which the mesh has fused away.

Rays go through pixel centres at integer pixel coordinates with camera axes x right, y down, z ahead, so that
`explain.scene.build_cloud` back-projects every pixel exactly onto the mesh. Colour is the vertex colour interpolated
at the hit; the face id gives the part and object of the pixel. CPU only (open3d's ray casting).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance3d.multiscan.mesh import Mesh

INVALID = np.iinfo(np.uint32).max  # open3d's id of "no primitive hit"


@dataclass(frozen=True)
class Render:
    depth: np.ndarray  # (F, h, w) float32 metres along the camera's z; inf where no face is hit
    rgb: np.ndarray    # (F, h, w, 3) uint8
    face: np.ndarray   # (F, h, w) int64 face index; -1 where no face is hit


def pixel_rays(K: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(h * w, 3) camera-frame ray directions through the pixel centres, each with z = 1."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w]
    return np.stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1], np.ones(h * w)], axis=1)


def render(mesh: Mesh, K: np.ndarray, cam_to_world: np.ndarray, shape: tuple[int, int], threads: int = 1) -> Render:
    """Ray-cast the mesh from every pose; depth is the hit's distance along the camera's z axis."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
    scene.add_triangles(o3d.core.Tensor(mesh.vertices.astype(np.float32)), o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    dirs = pixel_rays(K, shape)
    F, (h, w) = len(cam_to_world), shape
    depth, rgb = np.full((F, h, w), np.inf, np.float32), np.zeros((F, h, w, 3), np.uint8)
    face = np.full((F, h, w), -1, np.int64)
    colours = mesh.colours.astype(np.float32)
    for f, pose in enumerate(cam_to_world):
        world = dirs @ pose[:3, :3].T  # z = 1 in the camera, so the hit parameter t is the depth
        rays = np.concatenate([np.broadcast_to(pose[:3, 3], world.shape), world], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        t = hit["t_hit"].numpy()
        ids = hit["primitive_ids"].numpy()
        ok = np.isfinite(t) & (ids != INVALID)
        corner = mesh.faces[ids[ok].astype(np.int64)]
        uv = hit["primitive_uvs"].numpy()[ok]
        weights = np.column_stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]])
        colour = np.einsum("nk,nkc->nc", weights, colours[corner])
        depth[f].reshape(-1)[ok] = t[ok]
        rgb[f].reshape(-1, 3)[ok] = np.clip(np.rint(colour), 0, 255).astype(np.uint8)
        face[f].reshape(-1)[ok] = ids[ok].astype(np.int64)
    return Render(depth=depth, rgb=rgb, face=face)
