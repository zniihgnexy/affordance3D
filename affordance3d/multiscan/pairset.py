"""Which MultiScan scan pairs stage 2b (AFFO-74) uses, and fetching the files it reads from their scans.

- Pairs: every scan pair of stage 1b with at least one part that changed state (primary threshold, 10 deg or 3 cm).
- Misaligned pairs, by a rule on stage 1b's pair summary: more than `max_unmatched_share` of the articulations of both
  scans together found no partner (stage 1b: the dataset's alignment of these pairs is off by 0.2 to 0.4 m). They are
  left out of the main result and reported in a second version.
- Files: the members of each scan's zip named by `suffixes`, fetched by HTTP range requests in chunks, each scan
  logged in the download ledger; nothing is fetched when the ledger total plus the plan would pass the budget.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from affordance3d.multiscan import hub
from affordance3d.remote_zip import RangeReader, member_infos, stream_member

GB = 1e9
DIRECTORY_BYTES = 1 << 16  # what reading a zip directory costs, about


def changed_pairs(summary: list[dict]) -> list[str]:
    """Scan pairs with at least one part that changed state."""
    return sorted(p["pair"] for p in summary if p["changed"] > 0)


def misaligned_pairs(summary: list[dict], max_unmatched_share: float) -> list[str]:
    """Scan pairs where more than `max_unmatched_share` of all articulations of both scans found no partner."""
    out = []
    for p in summary:
        total = p["joints_a"] + p["joints_b"]
        if total and (p["unmatched_a"] + p["unmatched_b"]) / total > max_unmatched_share:
            out.append(p["pair"])
    return sorted(out)


def member_table(fetch_record: dict, suffixes: list[str]) -> dict[str, dict[str, tuple[str, int, int]]]:
    """scan -> suffix -> (member name, size, compressed size), from stage 1b's record of every zip directory."""
    table = {}
    for scan in fetch_record["scans"]:
        names = {f"{scan['scan']}/{scan['scan']}{suffix}": suffix for suffix in suffixes}
        table[scan["scan"]] = {names[n]: (n, int(size), int(packed)) for n, size, packed in scan["members"] if n in names}
    return table


def missing_members(scans: list[str], members: dict, dest: Path) -> dict[str, list[tuple[str, int, int]]]:
    """scan -> its wanted members not yet on disk."""
    out = {}
    for scan in sorted(set(scans)):
        absent = [m for m in members[scan].values() if not (dest / m[0]).exists()]
        if absent:
            out[scan] = absent
    return out


def _fetch_scan(revision: str, scan: str, zip_bytes: int, names: list[str], dest: Path, fetch_cfg: dict) -> dict:
    fetch = hub.hub_fetch(revision, f"scans/{scan}.zip", fetch_cfg["attempts"])
    reader = RangeReader(zip_bytes, fetch, fetch_cfg["small_read_bytes"])
    infos = {info.filename: info for info in member_infos(reader)}
    streamed = sum(stream_member(fetch, infos[name], dest / name, int(fetch_cfg["chunk_mb"] * 1e6)) for name in names)
    return {"scan": scan, "wanted": names, "fetched_bytes": reader.fetched_bytes + streamed}


def fetch_members(scans: list[str], members: dict, zip_bytes: dict, dest: Path, ledger: Path, revision: str,
                  fetch_cfg: dict, stage: str) -> dict:
    """Fetch the missing members of these scans (in parallel over scans); each scan is logged in the ledger when done.
    Stops before fetching anything when the ledger total plus the planned bytes would pass the budget."""
    missing = missing_members(scans, members, dest)
    planned = sum(m[2] for absent in missing.values() for m in absent) + DIRECTORY_BYTES * len(missing)
    done = hub.ledger_total(ledger)["total_bytes"]
    if done + planned > fetch_cfg["budget_gb"] * GB:
        raise SystemExit(f"downloaded {done / GB:.2f} GB, this stage plans {planned / GB:.2f} GB: above the approved "
                         f"{fetch_cfg['budget_gb']} GB. Stop and ask the project lead.")
    fetched = 0
    with ThreadPoolExecutor(fetch_cfg["workers"]) as pool:
        futures = [pool.submit(_fetch_scan, revision, scan, zip_bytes[scan], [m[0] for m in absent], dest, fetch_cfg)
                   for scan, absent in missing.items()]
        for k, future in enumerate(as_completed(futures), 1):
            record = future.result()
            fetched += hub.append_ledger(ledger, stage, [record])
            print(f"{k}/{len(futures)} {record['scan']} {record['fetched_bytes'] / 1e6:.1f} MB", flush=True)
    return {"scans": len(set(scans)), "scans_fetched": len(missing), "planned_bytes": planned, "fetched_bytes": fetched,
            "ledger_total_bytes": hub.ledger_total(ledger)["total_bytes"]}
