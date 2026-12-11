"""The sensor streams of one MultiScan scan: per-frame camera records, LiDAR depth and its confidence (stage 2b, AFFO-74).

Formats, from the scan's metadata (`<scan>.json`) and checked on the data on 2026-12-11:
- `<scan>.jsonl`: one line per frame; `transform` is the ARKit camera-to-world pose (16 numbers, column-major; camera
  axes x right, y up, z backwards), `intrinsics` the colour camera's 3 x 3 matrix (9 numbers, column-major) for the
  1920 x 1440 colour image.
- `<scan>.depth.zlib`: every frame, one raw deflate stream (no zlib header) of float16 metres, 192 x 256 per frame
  (the depth image covers the colour image at 2/15 of its resolution). 0 means no return.
- `<scan>.confidence.zlib`: the same layout, uint8 ARKit confidence 0 (low), 1 (medium), 2 (high).
- `<scan>.align.json`: `coordinate_transform` (column-major) takes the scan's own frame (mesh and annotations, z up)
  to the ARKit world frame (y up). Its inverse carries the cameras into the scan's frame.
Check on scene_00010_00: depth pixels back-projected with these conventions lie on the scan's mesh, median 8 mm,
90th percentile 11 mm; the other readings (no transform, the transform itself, OpenCV camera axes) miss it by
0.1 to 6.5 m.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from affordance3d.multiscan.annotations import column_major

FRAME_SHAPE = (192, 256)  # rows, columns of a depth or confidence frame
COLOUR_WIDTH = 1920
OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])  # ARKit camera axes (y up, z backwards) to x right, y down, z ahead
READ_BYTES = 1 << 22


def read_cameras(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3, 3) colour intrinsics and (N, 4, 4) ARKit camera-to-world poses, one per line of `<scan>.jsonl`."""
    K, poses = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            K.append(np.reshape(np.asarray(record["intrinsics"], float), (3, 3), order="F"))
            poses.append(column_major(record["transform"]))
    return np.stack(K), np.stack(poses)


def scan_from_arkit(align: dict) -> np.ndarray:
    """The 4 x 4 transform from the ARKit world frame to the scan's own frame (inverse of `coordinate_transform`)."""
    return np.linalg.inv(column_major(align["coordinate_transform"]))


def cameras_in_scan(arkit_cam_to_world: np.ndarray, align: dict) -> np.ndarray:
    """Camera-to-world poses in the scan's own frame, camera axes x right, y down, z ahead (what the explanation
    ladder's see-through test expects)."""
    return scan_from_arkit(align) @ arkit_cam_to_world @ OPENGL_TO_OPENCV


def depth_intrinsics(K_colour: np.ndarray, depth_width: int = FRAME_SHAPE[1], colour_width: int = COLOUR_WIDTH,
                     stride: int = 1) -> np.ndarray:
    """The colour intrinsics scaled to the depth image (and to every `stride`-th depth pixel)."""
    s = depth_width / colour_width / stride
    return np.diag([s, s, 1.0]) @ K_colour


def frame_indices(n_frames: int, step: int, offset: int = 0) -> list[int]:
    """Every `step`-th frame from `offset`."""
    if step < 1 or offset < 0:
        raise ValueError(f"step {step} and offset {offset}: step must be >= 1 and offset >= 0")
    return list(range(offset, n_frames, step))


def stream_frames(path: Path, dtype: np.dtype, indices: list[int], shape: tuple[int, int] = FRAME_SHAPE) -> np.ndarray:
    """The frames `indices` (ascending, no repeats) of a raw deflate stream of equally sized frames, inflated in
    pieces so that only the wanted frames are kept."""
    if list(indices) != sorted(set(indices)):
        raise ValueError("frame indices must be ascending without repeats")
    dtype = np.dtype(dtype)
    frame_bytes = shape[0] * shape[1] * dtype.itemsize
    out = np.empty((len(indices), *shape), dtype)
    inflate, pending, frame, k = zlib.decompressobj(-15), bytearray(), 0, 0
    with path.open("rb") as stream:
        while k < len(indices):
            chunk = stream.read(READ_BYTES)
            pending += inflate.decompress(chunk) if chunk else inflate.flush()
            whole = len(pending) // frame_bytes
            for j in range(whole):
                if k < len(indices) and frame == indices[k]:
                    out[k] = np.frombuffer(pending, dtype, shape[0] * shape[1], j * frame_bytes).reshape(shape)
                    k += 1
                frame += 1
            del pending[:whole * frame_bytes]
            if not chunk:
                break
    if k < len(indices):
        raise ValueError(f"{path.name}: {frame} frames in the stream, frame {indices[k]} asked for")
    return out


def depth_frames(path: Path, indices: list[int]) -> np.ndarray:
    """(F, 192, 256) float32 depth in metres of the given frames; 0 where the sensor gave no return."""
    return stream_frames(path, np.float16, indices).astype(np.float32)


def confidence_frames(path: Path, indices: list[int]) -> np.ndarray:
    """(F, 192, 256) uint8 ARKit confidence of the given frames."""
    return stream_frames(path, np.uint8, indices)
