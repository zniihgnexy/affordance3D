"""Stages of stage 2b (AFFO-74, `scripts/explain_changes_multiscan.py`): the explanation ladder with ground-truth
parts and axes on MultiScan scan pairs. Each stage is `stage(cfg, folder, root)`; folder is the run folder, root the
repository (data paths in the config are relative to it).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

from affordance3d.explain.multiscan_run import misaligned, pair_jobs
from affordance3d.multiscan import hub
from affordance3d.multiscan.pairset import fetch_members, member_table

STAGES = ("fetch", "noise", "run", "aggregate", "figures")


def _read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def _work(job: tuple) -> str:
    kind, key, args, cfg, root, out = job
    from affordance3d.explain import multiscan_noise as N
    from affordance3d.explain import multiscan_run as MR

    if kind == "run":
        record = MR.run_ms_pair(*args, cfg, root)
    elif kind == "rendered":
        record = N.rendered_record(args, cfg, root)
    else:
        record = N.sensor_record(args, cfg, root)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(out)
    return key


def _pool(jobs: list, workers: int) -> None:
    started = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, key in enumerate(pool.imap_unordered(_work, jobs), 1):
            print(f"{k}/{len(jobs)} {key} {time.time() - started:.0f}s", flush=True)


def _scans(cfg: dict, root: Path) -> list[str]:
    return sorted({e[k] for e, _ in pair_jobs(cfg, root) for k in ("scan_a", "scan_b")})


def _noise_scans(cfg: dict, root: Path) -> list[str]:
    return sorted({e["scan_a"] for e, _ in pair_jobs(cfg, root)})


def fetch(cfg: dict, folder: Path, root: Path) -> None:
    """Camera tracks and meshes of every scan of the pairs; sensor streams of the noise-check scans."""
    d, f = cfg["data"], cfg["fetch"]
    stage1 = root / d["stage1_dir"]
    record, zip_bytes = _read(stage1 / "fetch.json"), _read(stage1 / "scans.json")["zip_bytes"]
    dest, ledger = root / d["scans_dir"], root / d["ledger"]
    out = {}
    for name, scans, suffixes in (("rendered", _scans(cfg, root), f["suffixes"]),
                                  ("sensor", cfg["noise_check"]["sensor_scans"], f["sensor_suffixes"])):
        out[name] = fetch_members(scans, member_table(record, suffixes), zip_bytes, dest, ledger, d["revision"], f,
                                  f"{cfg['name']}_{name}")
    out["download"] = hub.ledger_total(ledger)
    _write(folder / "fetch.json", out)
    print(json.dumps(out, indent=1))


def noise(cfg: dict, folder: Path, root: Path) -> None:
    """Each scan against itself (even vs odd selected frames); never two scans."""
    from affordance3d.explain.multiscan_noise import summarise

    out = folder / "noise"
    out.mkdir(exist_ok=True)
    entries = {e["scan_a"]: e for e, _ in reversed(pair_jobs(cfg, root))}
    jobs = [("rendered", s, entries[s], cfg, root, out / f"rendered_{s}.json") for s in _noise_scans(cfg, root)]
    jobs += [("sensor", s, s, cfg, root, out / f"sensor_{s}.json") for s in cfg["noise_check"]["sensor_scans"]]
    _pool([j for j in jobs if not j[5].exists()], cfg["workers"])
    records = {kind: [_read(j[5]) for j in jobs if j[0] == kind] for kind in ("rendered", "sensor")}
    summary = summarise(records["rendered"], records["sensor"], cfg)
    _write(folder / "noise_check.json", summary)
    print(json.dumps(summary, indent=1)[:6000])


def run(cfg: dict, folder: Path, root: Path) -> None:
    out = folder / "pairs"
    out.mkdir(exist_ok=True)
    expected = sorted(cfg["data"]["misaligned"]["pairs"])
    found = [p for p in misaligned(cfg, root) if p in {e["pair"] for e, _ in pair_jobs(cfg, root)}]
    if found != expected:
        raise SystemExit(f"misaligned pairs by the rule {found} differ from the config's list {expected}")
    jobs = [("run", e["pair"], (e, rows), cfg, root, out / f"{e['pair']}.json") for e, rows in pair_jobs(cfg, root)]
    todo = [j for j in jobs if not j[5].exists()]
    print(f"{len(jobs)} pairs, {len(jobs) - len(todo)} already done", flush=True)
    _pool(todo, cfg["workers"])


def aggregate(cfg: dict, folder: Path, root: Path) -> None:
    from affordance3d.explain.multiscan_report import markdown, summarise_runs

    names = [e["pair"] for e, _ in pair_jobs(cfg, root)]
    missing = [n for n in names if not (folder / "pairs" / f"{n}.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(names)} pairs not done; run the run stage first")
    pairs = [_read(folder / "pairs" / f"{n}.json") for n in names]
    summary = summarise_runs(pairs, cfg)
    _write(folder / "summary.json", summary)
    (folder / "tables.md").write_text(markdown(summary, cfg), encoding="utf-8")
    print((folder / "tables.md").read_text(encoding="utf-8"))


def figures(cfg: dict, folder: Path, root: Path) -> None:
    from affordance3d.explain.multiscan_examples import make_examples

    for path in make_examples(cfg, folder, root):
        print(path)
