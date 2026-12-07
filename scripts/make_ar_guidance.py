"""Action-guidance stills for the simulated-AR demo (follows AFFO-37 and AFFO-38; the project lead's AR x affordance
proposal of 2026-12-07). Mac only: CPU, the env "affordance3d-arsim", the RoboCasa install and pairs of docs/local_ar_sim.md.

ILLUSTRATION ONLY: every point and number is the simulator's truth (meta.json and the rebuilt kitchen), not a method's
output; every still says so in its corner. On the "now" view (visit 2) of a stage-1a kitchen, three kinds of guidance
(report/ar_guidance.py, report/ar_guidance_draw.py; views, sizes, colours, texts and tolerances in the config):
restore the island drawer of pair_0085 (push 29 cm), where its shaker is now (moved 4.0 m), close the cabinet door of
pair_0092 (swing 68 deg about the hinge).

    python scripts/make_ar_guidance.py --config configs/report/ar_guidance.yaml                    # stills + checks
    python scripts/make_ar_guidance.py --config configs/report/ar_guidance.yaml --stage check     # checks only
    python scripts/make_ar_guidance.py --config configs/report/ar_guidance.yaml --publish          # + copy to publish_dir

--stage stills   the overlay and plain PNG of each view and guidance.json (every drawn value next to meta.json's)
--stage check    projection self-checks against MuJoCo (box silhouette IoU, mj_ray part masks and hits), check.json, verify/
--stage all      both (default). One RoboCasa kitchen per process: each pair runs in its own subprocess.
--publish        after the stage, copies the stills and values.json (guidance.json + check.json + config + commit) to the config's publish_dir

Writes into <outputs>/<name>/ (not in git) with the resolved config and the stages log.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from affordance3d.experiment import RESOLVED, git_commit, load_config, log_stage, run_folder  # noqa: E402

CONVENTIONS = {
    "pixels": "x from the left, y from the TOP, continuous (pixel i spans [i, i+1]); pinhole of MuJoCo's free camera, "
              "f = (height / 2) / tan(fovy / 2), principal point at the image centre",
    "world": "RoboCasa world, metres, z up",
    "theta": "rad (revolute) or m (prismatic); pose(theta) = pose(0) rotated by theta about axis_world through pivot_world "
             "(right-hand) or translated by theta * axis_world",
    "visits": "meta.json visits[0] = last visit (visit 1 in the demo's words), visits[1] = now (visit 2)",
}


def pairs_of(cfg: dict) -> list[str]:
    return list(dict.fromkeys(v["pair"] for v in cfg["views"]))


class PairRender:
    """One pair's rebuilt kitchen, an offscreen stage, and plain renders of a view in either visit."""

    def __init__(self, cfg: dict, sim: dict, pair: str):
        from affordance3d.arsim import kitchen as K
        from affordance3d.arsim import paths
        from affordance3d.arsim import viewer as V

        self.cfg, self.sim, self.pair = cfg, sim, pair
        self.width, self.height = cfg["size"]["width"], cfg["size"]["height"]
        home = paths.arsim_home(sim)
        self.meta = json.loads((paths.pair_folder(home, pair) / "meta.json").read_text())
        K.prepare_runtime(home / "scratch")
        self.kitchen = K.build(self.meta, load_config(REPO_ROOT / sim["generator_config"]))
        V.gl_context(self.width, self.height, "guidance", visible=False)
        self.stage = V.Stage(self.kitchen, [], sim, self.width, self.height, offscreen=True)
        self.inv = self.kitchen.inv

    def render(self, cam, visit: int):
        from PIL import Image

        self.kitchen.set_visit(visit)
        self.kitchen.model.vis.global_.fovy = cam.fovy
        self.stage.draw(cam.view, None)
        return Image.fromarray(self.stage.read())

    def part_box(self, geoms, visit: int, only: str | None = None, skip: str | None = None):
        """Union box (lo, hi) of a part's visual (group 1) geoms in `visit`, those whose name has `only` / lacks `skip`."""
        import mujoco
        import numpy as np

        from affordance3d.revisits import robocasa_scene as S

        self.kitchen.set_visit(visit)
        model = self.kitchen.model

        def name(g: int) -> str:
            return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ""

        pick = [g for g in geoms if model.geom_group[g] == 1 and (skip is None or skip not in name(g))
                and (only is None or only in name(g))]
        lo, hi = S.union_box(S.geom_boxes(self.kitchen.env, np.array(pick, int)))
        return np.array(lo), np.array(hi)


def guidance_of(pr: PairRender, spec: dict, cam):
    """(guidance, geoms of the subject, its meta.json entry, its meta.json change) of one view."""
    from report import ar_guidance as G

    cfg, geo, text = pr.cfg, pr.cfg["geometry"], pr.cfg["text"]
    before, now = cfg["visit"]["before"], cfg["visit"]["now"]
    kind, subject = spec["kind"], spec["subject"]
    change = next(c for c in pr.meta["changes"] if c["target"] == subject)
    if kind == "retrieve_object":
        obj = next(o for o in pr.meta["objects"] if o["name"] == subject)
        geoms = next(o["geoms"] for o in pr.inv.objects if o["name"] == subject)
        g = G.object_guidance(obj, text, pr.sim["overlay"]["names"]["objects"], geo["object_foot_lift_m"], geo["up"],
                              before, now)
        return g, geoms, obj, change
    part = next(p for p in pr.meta["parts"] if p["name"] == subject)
    geoms = next(p["geoms"] for p in pr.inv.parts if p["name"] == subject)
    if kind == "restore_drawer":
        handle = pr.part_box(geoms, now, only=geo["drawer_handle_geom"])
        return G.drawer_guidance(part, handle, text, before, now), geoms, part, change
    panel = pr.part_box(geoms, before, skip=geo["door_panel_skip_geom"])
    steps = geo["path_steps"][part["joint_type"]]
    return G.door_guidance(part, panel, cam.eye, text, geo["door_inset_m"], steps, before, now), geoms, part, change


def run_checks(pr: PairRender, spec: dict, g, cam, geoms, out: Path) -> dict:
    """The projection checks of one view (config `check`), each with its verdict; debug images in <out>/verify/."""
    from report import ar_guidance_check as X

    chk, before, now = pr.cfg["check"], pr.cfg["visit"]["before"], pr.cfg["visit"]["now"]
    style, files = pr.cfg["style"], pr.cfg["font"]["files"]
    point = (g.now_box[0] + g.now_box[1]) / 2 if g.kind == "retrieve_object" else g.contact
    pr.kitchen.set_visit(now)
    found = {"box_now": X.box_silhouette(pr.stage, cam, g.now_box, chk),
             "box_ghost": X.box_silhouette(pr.stage, cam, g.ghost_box, chk),
             "part_mask_now_vs_aabb_now": X.part_mask(pr.kitchen, cam, geoms, g.now_box, chk),
             "ray_at_contact_now": X.ray_at(pr.kitchen, cam, point, geoms)}
    pr.kitchen.set_visit(before)
    found["part_mask_before_vs_ghost_aabb"] = X.part_mask(pr.kitchen, cam, geoms, g.ghost_box, chk)
    if g.kind != "retrieve_object":
        found["ray_at_path_end_before"] = X.ray_at(pr.kitchen, cam, g.path[-1], geoms)
    folder = out / "verify"
    folder.mkdir(exist_ok=True)
    for visit, box, tag in ((now, g.now_box, "visit2_box"), (before, g.ghost_box, "visit1_ghost_box")):
        X.debug_image(pr.render(cam, visit), cam, box, style, files).save(folder / f"{spec['name']}_{tag}.png")
    pr.kitchen.set_visit(now)
    return {name: {**result, "pass": X.verdict(name, result, chk)} for name, result in found.items()}


def work_pair(cfg: dict, pair: str, stage: str, out: Path) -> None:
    """Rebuild the pair's kitchen and make its views: stills + guidance rows and/or checks (one process per pair)."""
    from report import ar_guidance as G
    from report.ar_guidance_draw import render_still

    sim = load_config(REPO_ROOT / cfg["sim_config"])
    began = time.perf_counter()
    pr = PairRender(cfg, sim, pair)
    before, now = cfg["visit"]["before"], cfg["visit"]["now"]
    rows, checks = [], {}
    for spec in [v for v in cfg["views"] if v["pair"] == pair]:
        cam = G.camera_of(spec, pr.width, pr.height)
        g, geoms, entry, change = guidance_of(pr, spec, cam)
        if stage in ("stills", "all"):
            plain = pr.render(cam, now)
            overlay, bare = render_still(g, cam, plain, cfg["style"], cfg["text"], cfg["font"]["files"],
                                         sim["overlay"]["text"]["badge"])
            overlay.save(out / f"{spec['name']}.png", optimize=True)
            bare.save(out / f"{spec['name']}_plain.png", optimize=True)
            rows.append(G.record_of(g, cam, spec, entry, change, before, now))
        if stage in ("check", "all"):
            checks[spec["name"]] = run_checks(pr, spec, g, cam, geoms, out)
    (out / f".part_{pair}.json").write_text(json.dumps({"rows": rows, "checks": checks}))
    print(f"{pair}: {len(rows)} stills, {len(checks)} checked views in {time.perf_counter() - began:.0f} s")


def drive(cfg: dict, args, out: Path, badge: str) -> None:
    """Run every pair in its own process and merge their results into guidance.json and check.json."""
    rows, checks = [], {}
    for pair in pairs_of(cfg):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--config", str(args.config), "--pair", pair,
               "--stage", args.stage]
        for item in args.overrides:
            cmd += ["--set", item]
        subprocess.run(cmd, check=True)
        part = json.loads((out / f".part_{pair}.json").read_text())
        (out / f".part_{pair}.json").unlink()
        rows += part["rows"]
        checks.update(part["checks"])
    if rows:
        (out / "guidance.json").write_text(json.dumps({"illustration": badge, "conventions": CONVENTIONS, "images": rows},
                                                      indent=1))
    if checks:
        passed = all(r["pass"] for views in checks.values() for r in views.values())
        (out / "check.json").write_text(json.dumps({"tolerances": cfg["check"], "images": checks, "all_passed": passed},
                                                   indent=1))
        print(f"projection checks: {'all passed' if passed else 'SOME FAILED, see check.json'}")


def publish(cfg: dict, out: Path) -> None:
    """Copy the stills and values.json (guidance.json + check.json + config + commit) to the config's publish_dir."""
    needed = [out / "guidance.json", out / "check.json"] + [out / f"{v['name']}{s}.png" for v in cfg["views"]
                                                            for s in ("", "_plain")]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        raise SystemExit(f"cannot publish, missing in {out}: {missing} (run --stage all first)")
    guidance, check = json.loads(needed[0].read_text()), json.loads(needed[1].read_text())
    for row in guidance["images"]:
        row["checks"] = check["images"][row["image"].removesuffix(".png")]
    record = json.loads((out / RESOLVED).read_text())
    values = {"illustration": guidance["illustration"], "config": record["config"]["_source"], "commit": record["commit"],
              "commit_at_publish": git_commit(REPO_ROOT), "conventions": CONVENTIONS, "tolerances": check["tolerances"],
              "all_checks_passed": check["all_passed"], "images": guidance["images"]}
    target = REPO_ROOT / cfg["publish_dir"]
    target.mkdir(parents=True, exist_ok=True)
    for p in needed[2:]:
        shutil.copy2(p, target / p.name)
    (target / "values.json").write_text(json.dumps(values, indent=1, ensure_ascii=False))
    print(f"published {len(needed) - 2} stills and values.json to {target} "
          f"({sum(f.stat().st_size for f in target.iterdir()) / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/report/ar_guidance.yaml")
    parser.add_argument("--stage", choices=("stills", "check", "all"), default="all")
    parser.add_argument("--publish", action="store_true", help="copy the stills and values.json to the config's publish_dir")
    parser.add_argument("--pair", default=None, help="(internal) one pair in this process; default: every pair, one process each")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="key.sub=value override")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    sim = load_config(REPO_ROOT / cfg["sim_config"])
    scratch = Path(os.environ.get("AFFORDANCE3D_ARSIM_HOME") or sim["home_default"]).expanduser() / "scratch" / "numba"
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(scratch))  # RoboCasa imports numba; keep its cache out of site-packages
    out = run_folder(cfg, REPO_ROOT)
    if args.pair:
        work_pair(cfg, args.pair, args.stage, out)
        return
    log_stage(out, f"{args.stage}{' publish' if args.publish else ''}", REPO_ROOT)
    drive(cfg, args, out, sim["overlay"]["text"]["badge"])
    if args.publish:
        publish(cfg, out)


if __name__ == "__main__":
    main()
