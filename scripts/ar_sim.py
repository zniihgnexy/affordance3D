"""Interactive simulated AR demo on the Mac (issue AFFO-38): a stage-1a RoboCasa kitchen rebuilt from its meta.json,
walked through in a window, with "last visit" / "now" switching and the changes marked. ILLUSTRATION ONLY: every mark
is the simulator's truth, not a method's output, and the window and every recorded frame say so.

Run through scripts/local/ar_sim.sh (it picks the Mac env "affordance3d-arsim"); guide: docs/local_ar_sim.md.

    --mode view     the window (default): W/A/S/D/Q/E walk, Shift faster, drag to look, V switch, H overlay, R, Esc
    --mode check    reconstruction check: part boxes against meta.json, PSNR against the server's frames (check.json)
    --mode record   the config's fixed route, rendered offscreen to an MP4 with one or more V switches (record.json)
    --mode fps      the same route in the window, frame rate measured (fps.json)

check, record and fps write into <outputs>/<name>/<pair>/ (not in git), with the resolved config and the commit.
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from affordance3d.arsim import camera as C  # noqa: E402
from affordance3d.arsim import kitchen as K  # noqa: E402
from affordance3d.arsim import paths  # noqa: E402
from affordance3d.arsim import record as R  # noqa: E402
from affordance3d.arsim import viewer as V  # noqa: E402
from affordance3d.arsim.marks import marks as find_marks  # noqa: E402
from affordance3d.experiment import load_config, log_stage, run_folder  # noqa: E402

CHECK_RENDER = {"shadows": True, "reflection": True, "skybox": True, "multisample": None}  # mujoco.Renderer's defaults


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/report/ar_sim.yaml")
    parser.add_argument("--pair", default=None, help="a pair of the config's `pairs` (default: the first)")
    parser.add_argument("--mode", choices=("view", "check", "record", "fps"), default="view")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="key.sub=value override")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    pair = args.pair or cfg["pairs"][0]
    if pair not in cfg["pairs"]:
        raise SystemExit(f"{pair} is not among the config's pairs {cfg['pairs']} (its files are fetched per config)")
    home = paths.arsim_home(cfg)
    folder = paths.pair_folder(home, pair)
    if not (folder / "meta.json").exists():
        raise SystemExit(f"{folder}/meta.json missing: run envs/local/setup_ar_sim_env.sh pairs")
    meta = json.loads((folder / "meta.json").read_text())
    gen = load_config(REPO_ROOT / cfg["generator_config"])

    began = time.perf_counter()
    K.prepare_runtime(home / "scratch")
    kitchen = K.build(meta, gen)
    build_s = round(time.perf_counter() - began, 1)
    marks = find_marks(meta, cfg["overlay"])
    title = f"{pair} (RoboCasa layout {meta['scene']['layout']}, style {meta['scene']['style']})"
    print(f"kitchen rebuilt in {build_s} s; {len(marks)} marks:", *[m.label for m in marks], sep="\n  ")
    fovy = cfg["render"]["fovy_deg"]
    viewpoint = meta["walk"]["viewpoints"][cfg["controls"]["start_viewpoint"]]
    start = C.look_at(viewpoint["eye"], viewpoint["target"], fovy)

    if args.mode == "view":
        stats = V.run_window(kitchen, marks, cfg, start, title)
        print(f"window closed; {stats}")
        return
    out = run_folder(cfg, REPO_ROOT) / pair
    out.mkdir(parents=True, exist_ok=True)
    log_stage(out.parent, f"{args.mode} {pair}", REPO_ROOT)
    labels = [{"kind": m.kind, "target": m.key, "label": m.label, "value_unrounded": m.value} for m in marks]
    if args.mode == "check":
        c = cfg["check"]
        V.gl_context(c["width"], c["height"], "check", visible=False)
        stage = V.Stage(kitchen, marks, cfg, c["width"], c["height"], offscreen=True, render_overrides=CHECK_RENDER)
        result = {"pair": pair, "build_s": build_s, "part_box_gap_m": kitchen.box_gap(),
                  **R.psnr_check(stage, folder, c["frames"], out / "check"), "marks": labels}
        name = "check.json"
    elif args.mode == "record":
        r, w, h = cfg["record"], cfg["render"]["width"], cfg["render"]["height"]
        route, seconds = C.route_of(r["route"][pair], fovy)
        V.gl_context(w, h, "record", visible=False)
        stage = V.Stage(kitchen, marks, cfg, w, h, offscreen=True)
        result = {"pair": pair, **R.record(stage, route, seconds, r["fps"], r["crf"], out / r["video"].format(pair=pair), title),
                  "render": cfg["render"], "marks": labels}
        name = "record.json"
    else:
        route, seconds = C.route_of(cfg["record"]["route"][pair], fovy)
        stats = V.run_window(kitchen, marks, cfg, start, title, route=route, seconds=seconds)
        result = {"pair": pair, "size": [cfg["render"]["width"], cfg["render"]["height"]], "render": cfg["render"],
                  "vsync": False, **stats}
        name = "fps.json"
    (out / name).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("marks", "frames")}, indent=1))


if __name__ == "__main__":
    main()
