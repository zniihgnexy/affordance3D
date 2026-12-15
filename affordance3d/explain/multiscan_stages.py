"""Stages of stage 2b (AFFO-74) and its re-judgment 2c (AFFO-77), `scripts/explain_changes_multiscan.py`: the
explanation ladder with ground-truth parts and axes on MultiScan scan pairs. Each stage is `stage(cfg, folder, root)`;
folder is the run folder, root the repository (data paths in the config are relative to it).

A config with a `calibration` section (2c) has two more stages: `calibrate` (the tolerance and noise line from scan
pairs where nothing changed; its own run folder `<name>_calibration`, see `multiscan_calibration`) and `trace` (why
changed parts were deleted; reported only). Until the config holds the calibrated values, only `calibrate` runs.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

from affordance3d.explain import multiscan_calibration as C
from affordance3d.explain.multiscan_run import misaligned, pair_jobs
from affordance3d.multiscan import hub
from affordance3d.multiscan.pairset import fetch_members, member_table

STAGES = ("fetch", "noise", "calibrate", "run", "aggregate", "trace", "figures")
CALIBRATED_ONLY = ("calibrate", "trace")  # stages of a config with a calibration section


def stages_for(cfg: dict) -> tuple[str, ...]:
    return tuple(s for s in STAGES if "calibration" in cfg or s not in CALIBRATED_ONLY)


def config_for(cfg: dict, stage: str) -> dict:
    """The config whose run folder a stage writes to: the calibration's own view for `calibrate`; for every other
    stage the config itself, which must then hold the calibrated values."""
    if stage in CALIBRATED_ONLY and "calibration" not in cfg:
        raise SystemExit(f"stage {stage} needs a calibration section in the config")
    if stage == "calibrate":
        return C.calibration_view(cfg)
    if "calibration" in cfg and not C.is_calibrated(cfg):
        raise SystemExit("the config does not hold the calibrated tolerance and noise line yet: run --stage calibrate, "
                         "write its choice into the config, commit, then run the other stages")
    return cfg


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
    elif kind == "calibrate":
        record = C.pair_record(*args, cfg, root)
    elif kind == "trace":
        from affordance3d.explain.multiscan_trace import trace_pair
        record = trace_pair(*args, cfg, root)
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


def _fetch(cfg: dict, root: Path, scans: list[str], suffixes: list[str], label: str) -> dict:
    d = cfg["data"]
    stage1 = root / d["stage1_dir"]
    record, zip_bytes = _read(stage1 / "fetch.json"), _read(stage1 / "scans.json")["zip_bytes"]
    return fetch_members(scans, member_table(record, suffixes), zip_bytes, root / d["scans_dir"], root / d["ledger"],
                         d["revision"], cfg["fetch"], label)


def fetch(cfg: dict, folder: Path, root: Path) -> None:
    """Camera tracks and meshes of every scan of the pairs; sensor streams of the noise-check scans."""
    f = cfg["fetch"]
    out = {name: _fetch(cfg, root, scans, suffixes, f"{cfg['name']}_{name}")
           for name, scans, suffixes in (("rendered", _scans(cfg, root), f["suffixes"]),
                                         ("sensor", cfg["noise_check"]["sensor_scans"], f["sensor_suffixes"]))}
    out["download"] = hub.ledger_total(root / cfg["data"]["ledger"])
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


def calibrate(cfg: dict, folder: Path, root: Path) -> None:
    """The tolerance and noise line from the calibration pairs (scan pairs where nothing changed; no test pair is
    read). Prints the choice; stops when the config holds other values."""
    pairs = C.check_pairs(cfg, root)
    jobs = C.calibration_jobs(cfg, root)
    scans = sorted({e[k] for e, _ in jobs for k in ("scan_a", "scan_b")})
    fetched = _fetch(cfg, root, scans, cfg["fetch"]["suffixes"], cfg["name"] + C.SUFFIX)
    out = folder / "pairs"
    out.mkdir(exist_ok=True)
    work = [("calibrate", e["pair"], (e, rows), cfg, root, out / f"{e['pair']}.json") for e, rows in jobs]
    _pool([j for j in work if not j[5].exists()], cfg["workers"])
    summary = C.summarise([_read(j[5]) for j in work], cfg, pairs)
    summary["fetch"] = {**fetched, "download": hub.ledger_total(root / cfg["data"]["ledger"])}
    _write(folder / "calibration.json", summary)
    choice, state = summary["choice"], C.config_state(summary, cfg)
    print(json.dumps({k: summary[k] for k in ("pairs", "measured_pairs", "parts")}, indent=1))
    print(f"choice: tol_abs_m={choice['tol_abs_m']} fraction={choice['fraction']} (found: {choice['found']}); "
          f"config: {state}")
    if not choice["found"]:
        raise SystemExit("no tolerance and fraction on the grids meet the pass share: stop, no test pair may run")
    if state == "differs":
        raise SystemExit("the config holds other values than the calibration's choice")


def run(cfg: dict, folder: Path, root: Path) -> None:
    if "calibration" in cfg:
        C.require_calibration(cfg, root)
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
    reference = None
    if "calibration" in cfg:
        summary["calibration"] = C.require_calibration(cfg, root)["choice"]
        reference = _read(root / cfg["outputs"] / cfg["calibration"]["replaces"] / "summary.json")
    _write(folder / "summary.json", summary)
    (folder / "tables.md").write_text(markdown(summary, cfg, reference), encoding="utf-8")
    print((folder / "tables.md").read_text(encoding="utf-8"))


def trace(cfg: dict, folder: Path, root: Path) -> None:
    """Why the ladder deleted changed parts (main version; reported only, not part of any verdict)."""
    from affordance3d.explain.multiscan_trace import deleted_changed, summarise_trace

    by_pair = {e["pair"]: (e, rows) for e, rows in pair_jobs(cfg, root)}
    records = {n: _read(folder / "pairs" / f"{n}.json") for n in by_pair}
    wanted = deleted_changed(records)
    out = folder / "trace"
    out.mkdir(exist_ok=True)
    jobs = [("trace", n, (*by_pair[n], uids, records[n]), cfg, root, out / f"{n}.json") for n, uids in wanted.items()]
    _pool([j for j in jobs if not j[5].exists()], cfg["workers"])
    summary, text = summarise_trace([_read(j[5]) for j in jobs], cfg)
    _write(folder / "trace.json", summary)
    (folder / "trace.md").write_text(text, encoding="utf-8")
    print(text)


def figures(cfg: dict, folder: Path, root: Path) -> None:
    from affordance3d.explain.multiscan_examples import make_examples

    for path in make_examples(cfg, folder, root):
        print(path)
