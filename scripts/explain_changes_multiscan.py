"""Stage 2b (issue AFFO-74): kill test G1 on MultiScan real rescans, with the method of stage 2a (the explanation
ladder with ground-truth parts and axes against three baselines and the upper-bound row). CPU only.

One command for the whole experiment (stages in order):
    source scripts/remote/env.sh   # plus a Hugging Face login on the server that can read MultiScan (fetch only)
    python scripts/explain_changes_multiscan.py --config configs/stage2/ladder_gt_multiscan_v1.yaml --stage all

Stages:
    fetch      the files the run reads that are not on disk yet: camera track (.jsonl) and mesh (.ply) of every scan
               of the pairs, the sensor depth streams of the noise-check scans; each scan logged in the download
               ledger; stops before fetching when the ledger plus the plan would pass `fetch.budget_gb`
    noise      one scan against itself (even vs odd selected frames), on the rendered input and on sensor depth
               (noise_check.json). Never compares two scans.
    run        every method on every scan pair (pairs/<pair>.json; a pair already done is kept)
    aggregate  the three tables (main: misaligned pairs left out; also all pairs), G1 (summary.json, tables.md)
    figures    typical successes and failures (examples_*.jpg; MultiScan is CC BY-NC: attached to the issue only)
Reads runs/stage1/<stage1 name>/ (scan pairs, part pairs) and data/multiscan/scans/; writes <outputs>/<name>/ with
the resolved config and a log of every stage and its commit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from affordance3d.experiment import load_config, log_stage, run_folder  # noqa: E402
from affordance3d.explain import multiscan_stages as stages  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=stages.STAGES + ("all",), required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    folder = run_folder(cfg, REPO)
    for stage in stages.STAGES if args.stage == "all" else (args.stage,):
        log_stage(folder, stage, REPO)
        getattr(stages, stage)(cfg, folder, REPO)


if __name__ == "__main__":
    main()
