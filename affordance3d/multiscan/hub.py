"""MultiScan on the Hugging Face hub: list the scans and read single files out of a scan's zip by HTTP range requests,
so that the annotations of all 273 scans cost megabytes instead of the 390 GB of the full dataset.

Access uses the login that huggingface_hub finds by itself. Nothing here reads, prints, logs or stores a token. Every
range that comes back is checked for its exact length; every extracted file is checked by zipfile's CRC and against
the size in the zip directory.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from affordance3d.remote_zip import Fetch, RangeReader, extract_members, member_infos

REPO = "3dlg-hcvc/MultiScan"
SCAN_ID = re.compile(r"scene_\d{5}_\d{2}")
SCAN_ZIP = re.compile(r"scans/(scene_\d{5}_\d{2})\.zip")
RETRY_PAUSE_S = 4.0
TIMEOUT_S = 120
HTTP_PARTIAL_CONTENT = 206


def hub_path(revision: str, path_in_repo: str) -> str:
    """The HfFileSystem path of a file of the dataset at a pinned revision."""
    return f"datasets/{REPO}@{revision}/{path_in_repo}"


def list_scans(revision: str) -> dict[str, int]:
    """Scan id -> size in bytes of its zip, from the repository's file listing."""
    from huggingface_hub import HfApi

    sizes = {}
    for item in HfApi().list_repo_tree(REPO, repo_type="dataset", revision=revision, path_in_repo="scans"):
        match = SCAN_ZIP.fullmatch(item.path)
        if match:
            sizes[match.group(1)] = int(item.size)
    return dict(sorted(sizes.items()))


def read_file(revision: str, path_in_repo: str) -> bytes:
    """A small file of the dataset, whole (for example scans/scans.txt)."""
    from huggingface_hub import HfFileSystem

    return HfFileSystem().cat_file(hub_path(revision, path_in_repo))


def scan_ids_in_text(text: str) -> list[str]:
    """The scan ids written in a text such as scans/scans.txt, in order and without repeats."""
    return list(dict.fromkeys(SCAN_ID.findall(text)))


def hub_fetch(revision: str, path_in_repo: str, attempts: int) -> Fetch:
    """A fetch of byte ranges of one dataset file, retried on network errors and on short answers.

    huggingface_hub resolves the file's download location once (with the login it finds itself); the ranges are then
    asked of that location directly, about ten times faster from the server than one hub round trip per range
    (2026-12-11: about 2 s against 20 to 36 s per range). The location is a short-lived signed URL: it is kept in
    memory only, never printed or logged, and resolved again when it stops working.
    """
    import httpx
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    url = hf_hub_url(REPO, path_in_repo, repo_type="dataset", revision=revision)
    client = httpx.Client(timeout=TIMEOUT_S, follow_redirects=True)
    location: list[str | None] = [None]

    def fetch(first: int, last: int) -> bytes:
        problem = "no attempt"
        for attempt in range(attempts):
            try:
                if location[0] is None:
                    location[0] = get_hf_file_metadata(url).location
                with client.stream("GET", location[0], headers={"Range": f"bytes={first}-{last}"}) as response:
                    # anything but 206 is dropped unread: a server ignoring the range would send the whole zip
                    data = response.read() if response.status_code == HTTP_PARTIAL_CONTENT else b""
                if len(data) == last - first + 1:
                    return data
                problem = f"HTTP {response.status_code}, {len(data)} bytes instead of {last - first + 1}"
                location[0] = None  # an expired or refused location is resolved again
            except (GatedRepoError, RepositoryNotFoundError):
                raise  # no access: retrying cannot help
            except Exception as error:  # noqa: BLE001 - network trouble is retried; only its type is kept (no URL)
                problem = type(error).__name__
                location[0] = None
            time.sleep(RETRY_PAUSE_S * (attempt + 1))
        raise RuntimeError(f"{REPO}/{path_in_repo}: bytes {first}-{last} not fetched in {attempts} attempts ({problem})")

    return fetch


def fetch_scan(fetch: Fetch, zip_bytes: int, scan: str, suffixes: list[str], dest: Path, small_read: int) -> dict:
    """Extract the members of a scan's zip whose names end with one of `suffixes` to dest/<member path>.

    Files already on disk are not fetched again. Returns the zip directory (name, size, compressed size of every
    member), the wanted members, how many were written, and the bytes fetched by this call.
    """
    reader = RangeReader(zip_bytes, fetch, small_read)
    infos = member_infos(reader)
    wanted = [info.filename for info in infos if info.filename.endswith(tuple(suffixes))]
    written = extract_members(reader, wanted, dest)
    for info in infos:
        if info.filename in wanted and (dest / info.filename).stat().st_size != info.file_size:
            raise RuntimeError(f"{scan}: {info.filename} on disk differs in size from the zip directory")
    return {"scan": scan, "zip_bytes": zip_bytes, "wanted": wanted, "written": written,
            "fetched_bytes": reader.fetched_bytes,
            "members": [[info.filename, info.file_size, info.compress_size] for info in infos]}


def append_ledger(path: Path, stage: str, records: list[dict]) -> int:
    """Append one line per fetched scan to the download ledger; returns the bytes this call adds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as ledger:
        for record in records:
            ledger.write(json.dumps({"time": stamp, "stage": stage, "scan": record["scan"],
                                     "bytes": record["fetched_bytes"], "files": record["wanted"]}) + "\n")
    return sum(record["fetched_bytes"] for record in records)


def ledger_total(path: Path) -> dict:
    """Bytes downloaded so far, in total and per stage, from the ledger."""
    per_stage: dict[str, int] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            per_stage[entry["stage"]] = per_stage.get(entry["stage"], 0) + entry["bytes"]
    return {"total_bytes": sum(per_stage.values()), "per_stage_bytes": per_stage}
