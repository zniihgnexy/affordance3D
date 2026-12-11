"""Stage 2a (issue AFFO-30): the explanation ladder with ground-truth parts and axes against three baselines, on the
stage-1a RoboCasa pairs; the three tables and the kill test G1. CPU only.

One command for the whole experiment (stages in order):
    python scripts/explain_changes.py --config configs/stage2/ladder_gt_v1.yaml --stage all

Stages:
    noise      visit 1 against itself (even frames vs odd frames) on `noise_check.pairs`: how much residual the
               see-through test produces with no change at all (noise_check.json). Never compares two visits.
    run        every method on every pair (pairs/pair_NNNN.json; a pair already done is kept, not recomputed)
    aggregate  the three tables, confusion matrices and G1 (summary.json, tables.md)
    figures    typical successes and failures (examples_*.jpg; third-party renders, attached to the issue only)
Outputs go to <outputs>/<name>/ with the resolved config and a log of every stage and its commit.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from affordance3d.experiment import load_config, log_stage, run_folder  # noqa: E402

STAGES = ("noise", "run", "aggregate", "figures")


def _pair_dirs(cfg: dict) -> list[Path]:
    root = REPO / cfg["data"]["pairs_dir"]
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("pair_"))
    if cfg["data"]["pairs"] != "all":
        wanted = {f"pair_{i:04d}" for i in cfg["data"]["pairs"]}
        dirs = [d for d in dirs if d.name in wanted]
    return dirs


def _work(job: tuple[str, Path, dict, Path]) -> str:
    kind, pair_dir, cfg, out = job
    from affordance3d.explain import run as R

    record = R.run_pair(pair_dir, cfg) if kind == "run" else R.self_consistency(pair_dir, cfg)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(out)
    return pair_dir.name


def _pool(jobs: list, workers: int) -> None:
    started = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, name in enumerate(pool.imap_unordered(_work, jobs), 1):
            print(f"{k}/{len(jobs)} {name} {time.time() - started:.0f}s", flush=True)


def noise(cfg: dict, folder: Path) -> None:
    from affordance3d.explain.run import summarise_noise

    out = folder / "noise"
    out.mkdir(exist_ok=True)
    root = REPO / cfg["data"]["pairs_dir"]
    jobs = [("noise", root / f"pair_{i:04d}", cfg, out / f"pair_{i:04d}.json") for i in cfg["noise_check"]["pairs"]]
    _pool([j for j in jobs if not j[3].exists()], cfg["workers"])
    records = [json.loads(j[3].read_text()) for j in jobs]
    summary = summarise_noise(records, cfg)
    (folder / "noise_check.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def run(cfg: dict, folder: Path) -> None:
    out = folder / "pairs"
    out.mkdir(exist_ok=True)
    jobs = [("run", d, cfg, out / f"{d.name}.json") for d in _pair_dirs(cfg)]
    todo = [j for j in jobs if not j[3].exists()]
    print(f"{len(jobs)} pairs, {len(jobs) - len(todo)} already done", flush=True)
    _pool(todo, cfg["workers"])


def aggregate(cfg: dict, folder: Path) -> None:
    from affordance3d.explain.metrics import summarise
    from affordance3d.explain.tables import markdown

    files = sorted((folder / "pairs").glob("pair_*.json"))
    expected = len(_pair_dirs(cfg))
    if len(files) != expected:
        raise SystemExit(f"{len(files)} of {expected} pairs done; run the run stage first")
    pairs = [json.loads(f.read_text()) for f in files]
    summary = summarise(pairs, cfg)
    timing = {k: sum(p["timing"][k] for p in pairs) for k in pairs[0]["timing"]}
    summary["timing_cpu_s"] = timing
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    (folder / "tables.md").write_text(markdown(summary, cfg, len(pairs)))
    print((folder / "tables.md").read_text())


def figures(cfg: dict, folder: Path) -> None:
    from affordance3d.explain.examples import make_examples

    for path in make_examples(cfg, folder, REPO):
        print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES + ("all",), required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    folder = run_folder(cfg, REPO)
    for stage in STAGES if args.stage == "all" else (args.stage,):
        log_stage(folder, stage, REPO)
        globals()[stage](cfg, folder)


if __name__ == "__main__":
    main()
