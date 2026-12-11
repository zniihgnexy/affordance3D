"""Figures of typical successes and failures of the ladder on MultiScan (stage 2b). Picks as in stage 2a
(`examples.pick`, scored parts of the main version). Each tile: the part in scan a and in scan b, each scan's mesh
rendered at its own recorded camera (the frame where the part shows most), its memory points that vanished in red,
its scan-b points that appeared in green, and what every method said. MultiScan is CC BY-NC 4.0: the pages go to the
issue, never into the repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from affordance3d.explain.evidence import see_through, status
from affordance3d.explain.examples import SHOW, _describe, _said, pick
from affordance3d.explain.multiscan_pair import Scan, load_ms_pair
from affordance3d.explain.multiscan_report import scored
from affordance3d.explain.multiscan_run import pair_jobs
from affordance3d.explain.scene import Frames, unit_index
from affordance3d.explain.tables import NAMES
from affordance3d.multiscan.mesh import read_mesh
from affordance3d.multiscan.render import render
from affordance3d.revisits.figure import _font

VANISHED, APPEARED = (230, 40, 40), (40, 220, 60)


def _project(frames: Frames, f: int, xyz: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    cam = xyz @ frames.world_to_cam[f, :3, :3].T + frames.world_to_cam[f, :3, 3]
    front = cam[:, 2] > 0.05
    uv = (frames.K @ cam[front].T).T
    return uv[:, :2] / uv[:, 2:] * scale, cam[front, 2]


def best_frame(frames: Frames, xyz: np.ndarray, tol: float) -> int:
    """The frame where most of these points are in view and not hidden."""
    _, h, w = frames.near.shape
    seen = []
    for f in range(len(frames.world_to_cam)):
        uv, z = _project(frames, f, xyz, 1.0)
        u, v = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        seen.append(int(np.sum(frames.near[f, v[ok], u[ok]] >= z[ok] - tol)))
    return int(np.argmax(seen))


def _view(scan: Scan, frames: Frames, f: int, to_pair: np.ndarray, xyz: np.ndarray, colour: tuple, cfg: dict
          ) -> Image.Image:
    ex = cfg["examples"]
    scale = ex["render_scale"]
    _, h, w = frames.near.shape
    cam_in_scan = np.linalg.inv(to_pair) @ np.linalg.inv(frames.world_to_cam[f])
    K = np.diag([scale, scale, 1.0]) @ frames.K
    shot = render(read_mesh(scan.path(".ply")), K, cam_in_scan[None], (h * scale, w * scale))
    image = Image.fromarray(shot.rgb[0])
    draw = ImageDraw.Draw(image)
    if len(xyz):
        uv, _ = _project(frames, f, xyz, scale)
        for x, y in uv:
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=colour)
    return image.resize((int(image.width * ex["panel_height"] / image.height), ex["panel_height"]))


def tile(entry: dict, rows: list[dict], unit_rec: dict, by_method: dict, tag: str, cfg: dict, root: Path
         ) -> Image.Image:
    pair, _ = load_ms_pair(entry, rows, cfg, root)
    unit, ev = pair.units[unit_rec["uid"]], cfg["evidence"]
    own_m = unit_index(pair.memory.label, pair.unit_of_id) == unit.uid
    own_o = unit_index(pair.observed.label, pair.unit_of_id) == unit.uid
    van = status(see_through(pair.memory.xyz[own_m], pair.memory.rgb[own_m], pair.visits[1], ev), ev).contradicted
    app = status(see_through(pair.observed.xyz[own_o], pair.observed.rgb[own_o], pair.visits[0], ev),
                 ev).contradicted
    data = root / cfg["data"]["scans_dir"]
    to_pair = (np.eye(4), np.asarray(entry["transform_b_to_a"], float))
    panels = []
    for k, (scan, xyz, mark, colour) in enumerate(((entry["scan_a"], pair.memory.xyz[own_m], van, VANISHED),
                                                   (entry["scan_b"], pair.observed.xyz[own_o], app, APPEARED))):
        look = xyz if len(xyz) else pair.memory.xyz[own_m]
        f = best_frame(pair.visits[k], look, ev["tol_abs_m"]) if len(look) else 0
        panels.append(_view(Scan(data, scan), pair.visits[k], f, to_pair[k], xyz[mark], colour, cfg))
    font = _font(14)
    lines = [f"{tag.upper()}  {pair.name}  {unit.name[-40:]}  truth: {_describe(unit_rec)}"] + \
            [f"{NAMES[m]}: {_said(by_method[m])}" for m in SHOW if m in by_method]
    h = cfg["examples"]["panel_height"]
    out = Image.new("RGB", (panels[0].width + panels[1].width + 6, h + 18 * len(lines) + 8), (255, 255, 255))
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (panels[0].width + 6, 0))
    draw = ImageDraw.Draw(out)
    for k, line in enumerate(lines):
        draw.text((6, h + 4 + 18 * k), line, fill=(0, 0, 0), font=font)
    return out


def make_examples(cfg: dict, folder: Path, root: Path) -> list[Path]:
    jobs = {e["pair"]: (e, rows) for e, rows in pair_jobs(cfg, root)}
    pairs = [json.loads((folder / "pairs" / f"{name}.json").read_text()) for name in jobs]
    main = scored([p for p in pairs if not p["misaligned"]])
    picks = pick(main, cfg["examples"]["successes"], cfg["examples"]["failures"])
    by_pair = {p["pair"]: p for p in main}
    paths = []
    for tag in ("success", "failure"):
        tiles = []
        for name, u, t in picks:
            if t == tag:
                by_method = {m: next(x for x in by_pair[name]["methods"][m]["units"] if x["uid"] == u["uid"])
                             for m in cfg["methods"]}
                tiles.append(tile(*jobs[name], u, by_method, tag, cfg, root))
        if not tiles:
            continue
        page = Image.new("RGB", (max(t.width for t in tiles), sum(t.height + 10 for t in tiles)), (255, 255, 255))
        y = 0
        for t in tiles:
            page.paste(t, (0, y))
            y += t.height + 10
        path = folder / f"examples_{tag}.jpg"
        page.save(path, quality=cfg["examples"]["jpeg_quality"])
        paths.append(path)
    return paths
