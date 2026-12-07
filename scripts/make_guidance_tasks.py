"""AR action guidance, stage 2 (RQ2): ground-truth restore tasks from a stage-1a run, and scoring of predictions.

    python scripts/make_guidance_tasks.py --config configs/stage2/guidance_tasks_v1.yaml --stage build
    python scripts/make_guidance_tasks.py --config configs/stage2/guidance_tasks_v1.yaml --stage score \
        --pred runs/stage2/guidance_tasks_v1/predictions_oracle.json

CPU only, no model. `build` reads <input_run>/pairs/pair_*/meta.json and writes, under <outputs>/<name>/:
    tasks.json               ground-truth restore tasks (affordance3d/guidance/tasks.py) and their counts
    predictions_oracle.json  predictions copied from the ground truth (contact at the canonical point)
`score` writes scores_<stem of --pred>.json next to them: one row per task and a bootstrapped summary
(affordance3d/guidance/score.py). An existing output file is never replaced by different content.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from affordance3d.experiment import load_config, log_stage, run_folder  # noqa: E402
from affordance3d.guidance import primitives as G  # noqa: E402
from affordance3d.guidance import score as S  # noqa: E402
from affordance3d.guidance import tasks as T  # noqa: E402

TASKS, ORACLE = "tasks.json", "predictions_oracle.json"


def write_new(path: Path, document: dict) -> None:
    """Write `document` as JSON; stop if the file exists with different content (no silent overwrite)."""
    text = json.dumps(document, indent=1, ensure_ascii=False)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{path} exists with different content; remove it or use another config name")
        print(f"{path} unchanged")
        return
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")


def load_metas(run: Path) -> list[dict]:
    files = sorted((run / "pairs").glob("pair_*/meta.json"))
    if not files:
        raise SystemExit(f"no pairs/pair_*/meta.json under {run}")
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def build(config: dict, folder: Path) -> None:
    run = REPO_ROOT / config["input_run"]
    metas = load_metas(run)
    contact = T.contact_config(config["contact"])
    options = config["tasks"]
    tasks = [t for meta in metas for t in T.pair_tasks(meta, contact, options["pair_tasks"], options["single_tasks"],
                                                        options["empty_pair_tasks"])]
    counts = T.task_counts(metas, tasks)
    source = {"input_run": config["input_run"], "pairs": [m["pair"] for m in metas]}
    write_new(folder / TASKS, G.tasks_document(tasks, "guidance_tasks", {"source": source, "counts": counts}))
    write_new(folder / ORACLE, G.tasks_document(T.oracle_tasks(tasks), "guidance_predictions",
                                                {"method": "oracle", "note": "copied from the ground truth"}))
    print(json.dumps(counts, indent=1))


def score(config: dict, folder: Path, pred_path: Path) -> None:
    _, truth = G.load_tasks(folder / TASKS)
    header, predictions = G.load_tasks(pred_path)
    rows, coverage = S.score_tasks(truth, predictions, S.score_config(config["score"]))
    summary = S.summarise(rows, S.bootstrap_config(config["bootstrap"]))
    document = {"predictions": str(pred_path), "method": header.get("method"), "coverage": coverage,
                "summary": summary, "tasks": rows}
    write_new(folder / f"scores_{pred_path.stem}.json", document)
    for group, block in summary.items():
        line = [f"{group}: {block['tasks']} tasks"]
        for name, stats in block["steps"].items():
            if name.startswith(G.ARTICULATE):
                line.append(f"{name}: contact_valid {stats['contact_valid']['mean']}, direction median "
                            f"{stats['direction_error_deg']['median']} deg, magnitude median {stats['magnitude_error']['median']}")
        print("\n  ".join(line))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("build", "score"), required=True)
    parser.add_argument("--pred", type=Path, help="prediction file (score stage)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override")
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    folder = run_folder(config, REPO_ROOT)
    if args.stage == "build":
        build(config, folder)
    else:
        if args.pred is None:
            raise SystemExit("--stage score needs --pred")
        score(config, folder, args.pred)
    log_stage(folder, args.stage, REPO_ROOT)


if __name__ == "__main__":
    main()
