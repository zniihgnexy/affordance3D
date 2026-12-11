import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from affordance3d.multiscan import streams as S


def _raw_deflate(data: bytes) -> bytes:
    packer = zlib.compressobj(6, zlib.DEFLATED, -15)
    return packer.compress(data) + packer.flush()


def _depth_stream(tmp_path: Path, n: int, shape: tuple[int, int]) -> tuple[Path, np.ndarray]:
    frames = np.stack([np.full(shape, 0.5 + k, np.float16) for k in range(n)])
    frames[:, 0, 0] = 0  # no return
    path = tmp_path / "scan.depth.zlib"
    path.write_bytes(_raw_deflate(frames.tobytes()))
    return path, frames


def test_stream_frames_keeps_only_the_wanted_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(S, "READ_BYTES", 97)  # many small reads: frames straddle the read boundaries
    path, frames = _depth_stream(tmp_path, 7, (4, 6))

    out = S.stream_frames(path, np.float16, [0, 3, 6], (4, 6))

    assert out.shape == (3, 4, 6)
    np.testing.assert_array_equal(out, frames[[0, 3, 6]])


def test_depth_frames_are_float32_metres(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(S, "FRAME_SHAPE", (4, 6))
    path, _ = _depth_stream(tmp_path, 3, (4, 6))

    out = S.stream_frames(path, np.float16, [2], (4, 6)).astype(np.float32)

    assert out.dtype == np.float32 and out[0, 1, 1] == pytest.approx(2.5) and out[0, 0, 0] == 0


def test_stream_frames_raises_when_the_stream_is_short(tmp_path: Path) -> None:
    path, _ = _depth_stream(tmp_path, 3, (4, 6))

    with pytest.raises(ValueError, match="3 frames in the stream, frame 5"):
        S.stream_frames(path, np.float16, [1, 5], (4, 6))


def test_stream_frames_rejects_unsorted_indices(tmp_path: Path) -> None:
    path, _ = _depth_stream(tmp_path, 3, (4, 6))

    with pytest.raises(ValueError, match="ascending"):
        S.stream_frames(path, np.float16, [2, 1], (4, 6))


def test_frame_indices_step_and_offset() -> None:
    assert S.frame_indices(100, 30) == [0, 30, 60, 90]
    assert S.frame_indices(100, 30, 15) == [15, 45, 75]
    with pytest.raises(ValueError):
        S.frame_indices(10, 0)


def test_read_cameras_reads_column_major_matrices(tmp_path: Path) -> None:
    pose = np.eye(4)
    pose[:3, 3] = [1.0, 2.0, 3.0]
    K = np.array([[1594.7, 0.0, 944.4], [0.0, 1594.7, 726.0], [0.0, 0.0, 1.0]])
    line = {"transform": pose.flatten(order="F").tolist(), "intrinsics": K.flatten(order="F").tolist()}
    path = tmp_path / "scan.jsonl"
    path.write_text(json.dumps(line) + "\n" + json.dumps(line) + "\n")

    Ks, poses = S.read_cameras(path)

    assert Ks.shape == (2, 3, 3) and poses.shape == (2, 4, 4)
    np.testing.assert_allclose(Ks[0], K)
    np.testing.assert_allclose(poses[1][:3, 3], [1.0, 2.0, 3.0])


def test_depth_intrinsics_scale_the_colour_camera_to_the_lidar_image() -> None:
    K = np.array([[1594.7, 0.0, 944.4], [0.0, 1594.7, 726.0], [0.0, 0.0, 1.0]])

    Kd = S.depth_intrinsics(K)
    Kd2 = S.depth_intrinsics(K, stride=2)

    s = 256 / 1920
    np.testing.assert_allclose(Kd, [[1594.7 * s, 0, 944.4 * s], [0, 1594.7 * s, 726.0 * s], [0, 0, 1]])
    np.testing.assert_allclose(Kd2[:2], Kd[:2] / 2)
    assert Kd[0, 2] == pytest.approx(125.92, abs=0.01) and Kd[1, 2] == pytest.approx(96.8, abs=0.01)


def test_cameras_in_scan_turn_arkit_cameras_into_the_scans_z_up_frame() -> None:
    # coordinate_transform takes the scan frame (z up) to ARKit (y up): x -> x, y -> -z, z -> y
    to_arkit = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
    align = {"coordinate_transform": to_arkit.flatten(order="F").tolist()}
    arkit = np.eye(4)
    arkit[:3, 3] = [0.0, 1.5, 0.0]  # 1.5 m up in ARKit, looking along -z (ARKit forward)

    cam = S.cameras_in_scan(arkit[None], align)[0]

    np.testing.assert_allclose(cam[:3, 3], [0.0, 0.0, 1.5], atol=1e-12)        # 1.5 m up in the scan frame
    np.testing.assert_allclose(cam[:3, 2], [0.0, 1.0, 0.0], atol=1e-12)        # camera z (ahead) = ARKit -z
    np.testing.assert_allclose(cam[:3, 1], [0.0, 0.0, -1.0], atol=1e-12)       # camera y (down) = scan -z
    point_ahead = cam @ np.array([0.0, 0.0, 2.0, 1.0])                        # 2 m ahead of the camera
    np.testing.assert_allclose(point_ahead[:3], [0.0, 2.0, 1.5], atol=1e-12)


def test_scan_from_arkit_inverts_the_coordinate_transform() -> None:
    T = np.eye(4)
    T[:3, 3] = [0.3, -0.2, 1.0]
    align = {"coordinate_transform": T.flatten(order="F").tolist()}

    np.testing.assert_allclose(S.scan_from_arkit(align) @ T, np.eye(4), atol=1e-12)
