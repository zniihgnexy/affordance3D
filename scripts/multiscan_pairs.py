"""Stage 1b (issue AFFO-29): MultiScan scan pairs, the same articulated part in both scans, and what changed.

CPU only. Needs a Hugging Face login on the machine that can read the gated dataset 3dlg-hcvc/MultiScan; the code
lets huggingface_hub find that login and never handles a token. From the repository root on the server:

    source scripts/remote/env.sh
    for stage in fetch pairs match audit stats sample mesh mesh_state figure; do
        python scripts/multiscan_pairs.py --config configs/stage1/multiscan_pairs_v1.yaml --stage $stage || break
    done
    # judge the pages in <run>/check_pages/, write the judgements file named in the config, then
    python scripts/multiscan_pairs.py --config configs/stage1/multiscan_pairs_v1.yaml --stage verdict

Stages (see affordance3d/multiscan/stages.py for the files each writes):
    fetch       list the dataset; read annotations.json, align.json and the scene json of every scan by HTTP ranges
    pairs       the scan-pair list (consecutive scans of each scene) with the transform from scan b to scan a
    match       the part-pair table and the unmatched parts with reasons
    audit       what `state` means: field checks over every scan
    stats       how many parts changed state, by how much, per articulation type
    sample      the part pairs for the hand check (seeded, outside the development scenes)
    mesh        the meshes (per-face part ids) of the scans of the sampled pairs only
    mesh_state  the change measured on the meshes against the annotated change
    figure      the check pages
    verdict     the hand judgements scored against the pass rule
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from affordance3d.experiment import load_config, log_stage, run_folder  # noqa: E402
from affordance3d.multiscan.stages import STAGES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=list(STAGES))
    parser.add_argument("--set", nargs="*", default=[], help="overrides key.sub=value")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    folder = run_folder(cfg, REPO)
    log_stage(folder, args.stage, REPO)
    STAGES[args.stage](cfg, folder, REPO)


if __name__ == "__main__":
    main()
