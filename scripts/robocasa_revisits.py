"""Stage 1a (issue AFFO-28): two visits of the same RoboCasa kitchen with the scene changed in between.

Everything from scratch, one command (CPU only; the RoboCasa install is used read-only):
    AFFORDANCE3D_ROBOCASA_PYTHON=<python of the RoboCasa install> \
        bash scripts/remote/run_robocasa_revisits.sh configs/stage1/robocasa_revisits.yaml

Stages, in the order the run script calls them (generate and repro need the RoboCasa Python):
    generate  every pair into <run>/pairs/; then manifest.json and generation.json
    repro     the pairs listed in `repro.pairs` again, into <run>/repro/pairs/ with another worker count;
              every file is compared with the first run (repro.json); differences stop the script
    check     manifest against the files on disk, theta units and signs, changes against the plan (check.json)
    figure    spot-check pages: random pairs, the same frame of both visits, changes boxed (spot_check_*.jpg)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from affordance3d.experiment import load_config, log_stage, run_folder  # noqa: E402
from affordance3d.revisits import manifest as M  # noqa: E402

STAGES = ("generate", "repro", "check", "figure")


def generate(cfg: dict, folder: Path) -> None:
    from affordance3d.revisits import generate as G

    started = time.time()
    entries = G.run(cfg, folder, folder / "pairs", None, cfg["workers"])
    (folder / "manifest.json").write_text(json.dumps(entries, indent=1))
    timings = [json.loads((folder / "pairs" / e["pair"] / "timing.json").read_text()) for e in entries]
    (folder / "generation.json").write_text(json.dumps({
        "wall_s": round(time.time() - started, 1), "workers": cfg["workers"],
        "pair_cpu_s_sum": round(sum(t["total_s"] for t in timings), 1),
        "failed_attempts": sum(len(json.loads((folder / "pairs" / e["pair"] / "meta.json").read_text())
                                   ["failed_attempts"]) for e in entries),
        "stats": M.category_stats(entries)}, indent=1))
    print(json.dumps(M.category_stats(entries)))


def repro(cfg: dict, folder: Path) -> bool:
    from affordance3d.revisits import generate as G

    indices = list(cfg["repro"]["pairs"])
    G.run(cfg, folder, folder / "repro" / "pairs", indices, cfg["repro"]["workers"])
    report = M.compare_pairs(folder / "pairs", folder / "repro" / "pairs", [f"pair_{i:04d}" for i in indices])
    (folder / "repro.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report)[:2000])
    return not report["differences"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--set", nargs="*", default=[], help="overrides key.sub=value")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    folder = run_folder(cfg, REPO)
    log_stage(folder, args.stage, REPO)
    if args.stage == "generate":
        generate(cfg, folder)
    elif args.stage == "repro":
        if not repro(cfg, folder):
            raise SystemExit("the same seed gave different files; see repro.json")
    elif args.stage == "check":
        report = M.check_run(folder, cfg)
        print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=1))
        if report["errors"]:
            print("\n".join(report["errors"][:50]))
            raise SystemExit(f"{len(report['errors'])} errors; see check.json")
    else:
        from affordance3d.revisits.figure import spot_check

        print("\n".join(str(p) for p in spot_check(folder, cfg)))


if __name__ == "__main__":
    main()
