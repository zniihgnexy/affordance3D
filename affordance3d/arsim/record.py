"""The AR demo's fixed route, its offscreen recording, and the reconstruction check (issue AFFO-38).

    record(stage, route, ...)   renders the route offscreen to an MP4 (marks and panels as in the window)
    psnr_check(stage, folder)   renders the server's stage-1a camera poses, no marks, and compares with its frames
"""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from affordance3d.arsim import overlay as O
from affordance3d.arsim.camera import psnr, view_of_pose
from affordance3d.arsim.viewer import Stage


def record(stage: Stage, route, seconds: float, fps: int, crf: int, path: Path, title: str) -> dict:
    """The route rendered offscreen, frame by frame, into an H.264 MP4 (constant quality `crf`); returns what was
    written."""
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=None, pixelformat="yuv420p", macro_block_size=8,
                                ffmpeg_params=["-crf", str(crf), "-preset", "medium", "-movflags", "+faststart"])
    visit, switches = None, []
    frames = round(seconds * fps)
    try:
        for i in range(frames):
            view, wanted = route(i / fps)
            if wanted != visit:
                visit = wanted
                stage.kitchen.set_visit(visit)
                switches.append({"t": round(i / fps, 3), "visit": visit})
            stage.draw(view, O.FrameState(stage.width, stage.height, visit, True, None, title))
            writer.append_data(stage.read())
    finally:
        writer.close()
    return {"video": str(path), "frames": frames, "seconds": round(frames / fps, 2), "fps": fps,
            "size": [stage.width, stage.height], "visit_switches": switches, "mb": round(path.stat().st_size / 1e6, 2)}


def psnr_check(stage: Stage, folder: Path, frames: list[list[int]], out: Path) -> dict:
    """Per reference frame: PSNR of our render at the same pose against the server's frame; side-by-side images."""
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for visit, indices in enumerate(frames):
        cameras = json.loads((folder / f"visit_{visit}" / "cameras.json").read_text())
        stage.kitchen.set_visit(visit)
        for index in indices:
            truth = np.asarray(Image.open(folder / f"visit_{visit}" / "rgb" / f"{index:06d}.png").convert("RGB"))
            stage.draw(view_of_pose(np.asarray(cameras["cam_to_world"][index]), stage.kitchen.model.vis.global_.fovy), None)
            mine = stage.read()
            rows.append({"visit": visit, "frame": index, "psnr_db": round(psnr(mine, truth), 2),
                         "mean_abs_diff": round(float(np.abs(mine.astype(float) - truth).mean()), 2)})
            Image.fromarray(np.concatenate([truth, mine], axis=1)).save(out / f"v{visit}_{index:06d}_server_vs_mac.jpg",
                                                                        quality=85)
    values = [r["psnr_db"] for r in rows]
    return {"frames": rows, "psnr_db_mean": round(float(np.mean(values)), 2), "psnr_db_min": round(min(values), 2)}
