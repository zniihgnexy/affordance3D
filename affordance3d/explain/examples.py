"""Figures of typical successes and failures of the ladder (stage 2a). Each tile: the unit in visit 1 and in visit 2
(the frames where it shows most), its memory points that vanished in red, its visit-2 points that appeared in green,
and what every method said. The renders are RoboCasa's (third party): the pages go to the issue, not the repository.

Picks are made in a fixed order from the per-pair results: successes are changed units the ladder got right and the
three-way split got wrong; failures are changed units the ladder got wrong, then unchanged parts it deleted. One of
each kind (door, drawer, moved, added, removed) first, then the rest in pair order.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from affordance3d.explain.evidence import see_through, status
from affordance3d.explain.scene import load_pair, unit_index
from affordance3d.explain.tables import NAMES
from affordance3d.revisits.figure import _font

SHOW = ("ladder", "triad", "scenediff", "latest", "oracle")


def _kind(u: dict) -> str:
    return f"{u['gt']}:{u['joint_type']}" if u["kind"] == "part" else u["gt"]


def pick(pairs: list[dict], successes: int, failures: int) -> list[tuple[str, dict, str]]:
    good, bad = [], []
    for p in pairs:
        triad = {u["uid"]: u for u in p["methods"]["triad"]["units"]}
        for u in p["methods"]["ladder"]["units"]:
            right = u["generous"] == u["gt"]
            if u["gt"] != "unchanged" and right and triad[u["uid"]]["generous"] != u["gt"]:
                good.append((p["pair"], u))
            elif (u["gt"] != "unchanged" and not right) or (u["gt"] == "unchanged" and u["m"] == "removed"):
                bad.append((p["pair"], u))

    def diverse(items: list, n: int) -> list:
        first, seen = [], set()
        for item in items:
            if _kind(item[1]) not in seen:
                seen.add(_kind(item[1]))
                first.append(item)
        rest = [i for i in items if i not in first]
        return (first + rest)[:n]

    return [(pair, u, "success") for pair, u in diverse(good, successes)] + \
           [(pair, u, "failure") for pair, u in diverse(bad, failures)]


def _describe(u: dict) -> str:
    if u["gt"] == "part_state":
        unit, scale = ("deg", 180 / np.pi) if u["joint_type"] == "revolute" else ("cm", 100.0)
        return f"part state {u['gt_delta'] * scale:+.1f} {unit}"
    return u["gt"]


def _said(u: dict) -> str:
    text = u["pred"].replace("_", " ")
    if u["m"] == "part_state" and u["delta"] is not None:
        unit, scale = ("deg", 180 / np.pi) if u["joint_type"] == "revolute" else ("cm", 100.0)
        text += f" {u['delta'] * scale:+.1f} {unit}"
    if u["generous"] != u["pred"]:
        text += f" (generous: {u['generous'].replace('_', ' ')})"
    return text + ("  OK" if u["generous"] == u["gt"] else "  wrong")


def _best_frame(pair_dir: Path, visit: int, ids: tuple) -> int | None:
    counts = np.load(pair_dir / f"visit_{visit}" / "instance_pixels.npy")[:, list(ids)].sum(axis=1)
    return int(np.argmax(counts)) if counts.max() > 0 else None


def _view(pair, pair_dir: Path, visit: int, frame: int, xyz: np.ndarray, colour: tuple, height: int) -> Image.Image:
    cams = json.loads((pair_dir / f"visit_{visit}" / "cameras.json").read_text())
    image = Image.open(pair_dir / f"visit_{visit}" / "rgb" / f"{frame:06d}.png").convert("RGB")
    draw = ImageDraw.Draw(image)
    if len(xyz):
        w2c = np.linalg.inv(np.asarray(cams["cam_to_world"][frame]))
        cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        front = cam[:, 2] > 0.05
        uv = (np.asarray(cams["K"]) @ cam[front].T).T
        for x, y in uv[:, :2] / uv[:, 2:]:
            draw.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=colour)
    return image.resize((int(image.width * height / image.height), height))


def tile(pair_dir: Path, unit_rec: dict, by_method: dict, tag: str, cfg: dict) -> Image.Image:
    pair = load_pair(pair_dir, cfg)
    unit = pair.units[unit_rec["uid"]]
    ev = cfg["evidence"]
    mem = pair.memory.label
    own_m = unit_index(mem, pair.unit_of_id) == unit.uid
    own_o = unit_index(pair.observed.label, pair.unit_of_id) == unit.uid
    van = status(see_through(pair.memory.xyz[own_m], pair.memory.rgb[own_m], pair.visits[1], ev), ev).contradicted
    app = status(see_through(pair.observed.xyz[own_o], pair.observed.rgb[own_o], pair.visits[0], ev),
                 ev).contradicted
    f1, f2 = _best_frame(pair_dir, 0, unit.ids), _best_frame(pair_dir, 1, unit.ids)
    f1, f2 = (f1 if f1 is not None else f2), (f2 if f2 is not None else f1)
    h = cfg["examples"]["panel_height"]
    left = _view(pair, pair_dir, 0, f1, pair.memory.xyz[own_m][van], (230, 40, 40), h)
    right = _view(pair, pair_dir, 1, f2, pair.observed.xyz[own_o][app], (40, 220, 60), h)
    font = _font(14)
    lines = [f"{tag.upper()}  {pair.name}  {unit.name[-40:]}  truth: {_describe(unit_rec)}"] + \
            [f"{NAMES[m]}: {_said(by_method[m])}" for m in SHOW if m in by_method]
    text_h = 18 * len(lines) + 8
    out = Image.new("RGB", (left.width + right.width + 6, h + text_h), (255, 255, 255))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + 6, 0))
    draw = ImageDraw.Draw(out)
    for k, line in enumerate(lines):
        draw.text((6, h + 4 + 18 * k), line, fill=(0, 0, 0), font=font)
    return out


def make_examples(cfg: dict, folder: Path, repo: Path) -> list[Path]:
    pairs = [json.loads(f.read_text()) for f in sorted((folder / "pairs").glob("pair_*.json"))]
    picks = pick(pairs, cfg["examples"]["successes"], cfg["examples"]["failures"])
    root = repo / cfg["data"]["pairs_dir"]
    by_pair = {p["pair"]: p for p in pairs}
    paths = []
    for tag in ("success", "failure"):
        tiles = []
        for pair_name, u, t in picks:
            if t != tag:
                continue
            by_method = {m: next(x for x in by_pair[pair_name]["methods"][m]["units"] if x["uid"] == u["uid"])
                         for m in cfg["methods"]}
            tiles.append(tile(root / pair_name, u, by_method, tag, cfg))
        if not tiles:
            continue
        width = max(t.width for t in tiles)
        page = Image.new("RGB", (width, sum(t.height + 10 for t in tiles)), (255, 255, 255))
        y = 0
        for t in tiles:
            page.paste(t, (0, y))
            y += t.height + 10
        path = folder / f"examples_{tag}.jpg"
        page.save(path, quality=cfg["examples"]["jpeg_quality"])
        paths.append(path)
    return paths
