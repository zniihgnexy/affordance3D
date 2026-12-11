"""A MultiScan scan mesh (`<scan>.ply`): vertices with colours, triangles, and the object and part id of every face.

The dataset documentation: "The per face(triangle) semantic object ID and part ID are stored in the scanId.ply with
two face properties objectId and partId"; the mesh is in the same frame as the scan's annotations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray  # (N, 3) float
    colours: np.ndarray  # (N, 3) uint8
    faces: np.ndarray  # (F, 3) int
    face_part: np.ndarray  # (F,) part id of every face, 0 = none
    face_object: np.ndarray  # (F,) object id of every face, 0 = none


def read_mesh(path: Path) -> Mesh:
    from plyfile import PlyData

    with path.open("rb") as stream:
        ply = PlyData.read(stream, known_list_len={"face": {"vertex_indices": 3}})
    vertex, face = ply["vertex"], ply["face"]
    indices = face["vertex_indices"]
    faces = np.stack(indices) if indices.dtype == object else np.asarray(indices)
    return Mesh(vertices=np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(float),
                colours=np.column_stack([vertex["red"], vertex["green"], vertex["blue"]]).astype(np.uint8),
                faces=faces.astype(np.int64), face_part=np.asarray(face["partId"]).astype(np.int64),
                face_object=np.asarray(face["objectId"]).astype(np.int64))


def part_vertex_ids(mesh: Mesh, part_id: int) -> np.ndarray:
    """Ids of the vertices of the faces labelled with the part."""
    return np.unique(mesh.faces[mesh.face_part == part_id])


def part_points(mesh: Mesh, part_id: int) -> np.ndarray:
    """(K, 3) vertices of the faces labelled with the part (empty when the part has no face)."""
    return mesh.vertices[part_vertex_ids(mesh, part_id)]
