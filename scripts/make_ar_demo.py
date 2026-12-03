"""AR demo (issue AFFO-37) on stage-1a RoboCasa pairs, for a proposal meeting: clip 1 change highlight, clip 2
see-through memory (configs/report/ar_demo_xray.yaml, `clip: xray`; report/ar_demo_xray.py).

Illustration only: every mark is drawn from the simulator's truth, and every frame says so in its corner. Per pair, the
"last time" view (first visit) and the "now" view (second visit, the frame whose camera pose is nearest) side by side;
on "now": a door or drawer opened since last time (outline, arrow from where it was, how far), an object added, removed
or moved, and a door or drawer that is open in both visits and unchanged (grey). What is drawn and how:
report/ar_demo_scene.py, report/ar_demo_draw.py. CPU only; reads a finished stage-1a run, downloads nothing.

    python scripts/make_ar_demo.py --config configs/report/ar_demo.yaml [--list-candidates]
    python scripts/make_ar_demo.py --config configs/report/ar_demo_xray.yaml

Writes into the config's `out_dir` (tracked in git): the MP4, one PNG still per pair in `stills`, and values.json (pairs,
frames, every drawn value next to meta.json's thetas); in <outputs>/<name>/ the resolved config and the stages log.
--list-candidates prints every pair of the run that has the three kinds of marks, best view first, and writes nothing.
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    import open3d  # noqa: F401,E402  (its banner would end up in the log)

from affordance3d.experiment import git_commit, load_config, log_stage, run_folder  # noqa: E402
from report import ar_demo_draw as D  # noqa: E402
from report import ar_demo_scene as S  # noqa: E402
from report import ar_demo_xray as X  # noqa: E402
from report.week2_media import video_writer  # noqa: E402


def list_candidates(pairs_dir: Path, config: dict) -> None:
    rows = []
    for folder in sorted(pairs_dir.iterdir()):
        pair = S.load_pair(folder)
        try:
            frame, triple, score = S.choose_view(pair, S.marks(pair, config), config["view"]["metres_per_rad"])
        except ValueError:
            continue
        rows.append((score, pair.name, frame, [f"{m.kind}:{m.key}" for m in triple]))
    for row in sorted(rows, reverse=True):
        print(*row, sep="\t")


def shown_marks(found: list[S.Mark], triple: list[S.Mark], max_ajar: int) -> list[S.Mark]:
    """Every change of the pair, and of the parts ajar in both visits the chosen one plus up to max_ajar - 1 others."""
    ajar = [m for m in triple if m.kind == "static_open"]
    ajar += [m for m in found if m.kind == "static_open" and m not in ajar][: max(0, max_ajar - len(ajar))]
    return [m for m in found if m.kind != "static_open"] + ajar


def compose(pair: S.Pair, shown: list[S.Mark], frame_1: int, painter: D.Painter, reveal: float,
            metres_per_rad: float) -> tuple[np.ndarray, list[str], int]:
    """One slide: (image, keys of the tagged marks, the "last time" frame used)."""
    v0, v1 = pair.visits
    frame_0 = S.nearest_pose(v0.poses, v1.poses[frame_1], metres_per_rad)
    views = (v0.frame(frame_0), v1.frame(frame_1))
    now, tagged = D.now_panel(pair, shown, views, painter, reveal)
    before = D.before_panel(shown, views[0], painter, reveal)
    text = painter.config["text"]
    sub = text["sub"].format(pair=pair.name, frame=frame_1, frame0=frame_0)
    order = ("articulation", "addition", "removal", "rigid_move", "static_open")
    entries = [(m.kind, text["summary"][m.kind].format(title=m.title, detail=m.detail))
               for m in sorted(shown, key=lambda m: order.index(m.kind)) if m.key in tagged]
    return D.slide(before, now, text["header"], sub, painter, entries), tagged, frame_0


def value_rows(pair: S.Pair, shown: list[S.Mark], tagged: list[str], config: dict) -> list[dict]:
    """The values table: every tagged door, drawer or moved object, its truth from meta.json and the text drawn."""
    rows = []
    for mark in shown:
        if mark.key not in tagged or mark.value is None:
            continue
        row = {"pair": pair.name, "kind": mark.kind, "target": mark.key, "title": mark.title, "drawn": mark.detail,
               "value_unrounded": round(mark.value, 4)}
        if mark.kind in ("articulation", "static_open"):
            part = pair.part(mark.key)
            row.update(joint=part["joint_type"], unit=part["unit"], theta_closed=part["theta_closed"],
                       theta_before=part["visits"][0]["theta"], theta_after=part["visits"][1]["theta"])
        else:
            change = next(c for c in pair.meta["changes"] if c["target"] == mark.key)
            row.update(unit="m", distance_m=change["distance_m"])
        rows.append(row)
    return rows


def write_sequence(writer, slide_at, frame_1: int, walk: list[int], full: np.ndarray, timing: dict) -> None:
    """Walk up to the view through `walk` (no marks; short cross-fades), then the marks appear and stay.
    slide_at(frame, reveal) -> slide image; `full` is the complete slide of the view."""
    fps, steps = timing["fps"], max(1, int(round(timing["walk_step_s"] * timing["fps"])))
    images = [slide_at(f, -1.0).astype(np.float32) for f in walk + [frame_1]]
    for _ in range(steps):
        writer.send(images[0].astype(np.uint8))
    fade = max(1, int(round(timing["walk_fade"] * steps)))
    for a_image, b_image in zip(images, images[1:]):  # short cross-fade, then hold: the frames are 0.1 to 0.4 m apart
        for k in range(steps):
            a = min(1.0, (k + 1) / fade)
            writer.send(((1 - a) * a_image + a * b_image).astype(np.uint8))
    for k in range(int(round(timing["hold_s"] * fps))):
        t = k / fps
        writer.send(full if t >= timing["reveal_done_s"] else slide_at(frame_1, t))


def render_pair(pair: S.Pair, config: dict, writer, out_dir: Path, still: str | None) -> dict:
    """Clip 1: change highlight on one pair."""
    view, timing = config["view"], config["timing"]
    found = S.marks(pair, config)
    frame_1, triple, score = S.choose_view(pair, found, view["metres_per_rad"], view["margin_px"])
    shown = shown_marks(found, triple, view["max_ajar"])
    painter = D.Painter(config)
    full, tagged, frame_0 = compose(pair, shown, frame_1, painter, 1e3, view["metres_per_rad"])  # fixes the tag places
    if still:
        Image.fromarray(full).save(out_dir / still)
    walk = S.walk_frames(frame_1, timing["walk_frames"], len(pair.visits[1].poses))
    write_sequence(writer, lambda f, t: compose(pair, shown, f, painter, t, view["metres_per_rad"])[0], frame_1, walk,
                   full, timing)
    return {"pair": pair.name, "layout": pair.meta["scene"]["layout"], "style": pair.meta["scene"]["style"],
            "frame_now": frame_1, "frame_last_time": frame_0, "walk_frames_now": walk, "view_score_pixels": score,
            "marks_drawn": tagged, "still": still, "values": value_rows(pair, shown, tagged, config)}


def render_xray(pair: S.Pair, config: dict, writer, out_dir: Path, still: str | None) -> dict:
    """Clip 2: see-through memory on one pair (its first door open last time and closed now)."""
    view, timing, text, st = config["view"], config["timing"], config["text"], config["style"]
    door = X.doors(pair, config["xray"]["min_open"])[0]
    frame_1, coverage = X.choose_xray_view(pair, door, config)
    v0, v1 = pair.visits
    frame_0 = S.nearest_pose(v0.poses, v1.poses[frame_1], view["metres_per_rad"])
    views = (v0.frame(frame_0), v1.frame(frame_1))
    ids = X.behind(*views[0], *views[1], door["id"], st["depth_tol_m"], st["close_px"])[2]
    mark = X.xray_mark(pair, door, X.contents(pair, ids, st["min_pixels"], config["names"]["objects"]), config)
    painter = D.Painter(config)

    def slide_at(f: int, reveal: float) -> np.ndarray:
        f0 = S.nearest_pose(v0.poses, v1.poses[f], view["metres_per_rad"])
        pair_views = (v0.frame(f0), v1.frame(f))
        now, tagged = X.xray_panel(pair, mark, pair_views, painter, reveal)
        before = D.before_panel([mark], pair_views[0], painter, reveal)
        entries = [("xray", text["summary"]["xray"].format(title=mark.title, detail=mark.detail))] if tagged else []
        sub = text["sub"].format(pair=pair.name, frame=f, frame0=f0)
        return D.slide(before, now, text["header"], sub, painter, entries)

    full = slide_at(frame_1, 1e3)
    if still:
        Image.fromarray(full).save(out_dir / still)
    walk = S.walk_frames(frame_1, timing["walk_frames"], len(v1.poses))
    write_sequence(writer, slide_at, frame_1, walk, full, timing)
    part = door["visits"]
    return {"pair": pair.name, "frame_now": frame_1, "frame_last_time": frame_0, "walk_frames_now": walk,
            "carried_over_pixels": coverage, "door": door["name"], "open_fraction_before": part[0]["open_fraction"],
            "theta_before": part[0]["theta"], "theta_after": part[1]["theta"], "title": mark.title,
            "drawn": mark.detail, "still": still}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--list-candidates", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="key.sub=value override")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    pairs_dir = REPO_ROOT / config["data"] / "pairs"
    if args.list_candidates:
        list_candidates(pairs_dir, config)
        return
    folder = run_folder(config, REPO_ROOT)
    log_stage(folder, "render", REPO_ROOT)
    out_dir = REPO_ROOT / config["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    lay, timing = config["layout"], config["timing"]
    painter = D.Painter(config)
    writer = video_writer(out_dir / config["video"], (lay["height"], lay["width"]), timing["fps"])
    card = D.title_card(painter)
    for _ in range(int(round(timing["card_s"] * timing["fps"]))):
        writer.send(card)
    render = render_xray if config.get("clip") == "xray" else render_pair
    pairs = [render(S.load_pair(pairs_dir / name), config, writer, out_dir, config["stills"].get(name))
             for name in config["pairs"]]
    writer.close()
    record = {"illustration": config["text"]["badge"], "data": config["data"], "config": config["_source"],
              "commit": git_commit(REPO_ROOT), "video": config["video"], "pairs": pairs}
    values = "values_xray.json" if config.get("clip") == "xray" else "values.json"
    for path in (out_dir / values, folder / values):
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    for row in (r for p in pairs for r in p.get("values", [p])):
        print(row["pair"], row.get("target", row.get("door")), row.get("theta_before", ""), row.get("theta_after", ""),
              row["drawn"], sep="\t")
    print("video", out_dir / config["video"], round((out_dir / config["video"]).stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
