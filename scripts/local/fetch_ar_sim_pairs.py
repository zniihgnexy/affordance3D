"""Mac only (issue AFFO-38): copy the small files of the demo's pairs from the server's stage-1a run.

Per pair: meta.json, both visits' cameras.json, and the RGB frames the reconstruction check compares against (the
config's `check.frames`, about 0.4 MB each). Nothing else: the line from the server is slow, and the kitchen itself is
rebuilt on the Mac from meta.json.

    python scripts/local/fetch_ar_sim_pairs.py --config configs/report/ar_sim.yaml --host <ssh alias of the server>
"""

import argparse
import io
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from affordance3d.arsim import paths  # noqa: E402
from affordance3d.experiment import load_config  # noqa: E402

SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "-o", "ServerAliveInterval=10",
               "-o", "ServerAliveCountMax=6"]


def wanted_files(config: dict) -> list[str]:
    files = ["meta.json"] + [f"visit_{v}/cameras.json" for v in (0, 1)]
    for visit, frames in enumerate(config["check"]["frames"]):
        files += [f"visit_{visit}/rgb/{f:06d}.png" for f in frames]
    return files


def fetch(host: str, remote_folder: str, files: list[str], dest: Path) -> None:
    """One tar stream over ssh; written only after it arrived whole (tar would leave half files on a dropped line)."""
    command = f"cd {shlex.quote(remote_folder)} && tar cf - {' '.join(shlex.quote(f) for f in files)}"
    result = subprocess.run(["ssh", *SSH_OPTIONS, "--", host, command], check=False, capture_output=True,
                            timeout=1800)
    if result.returncode != 0:
        raise SystemExit(f"ssh {host}: {result.stderr.decode(errors='replace').strip()}")
    with tarfile.open(fileobj=io.BytesIO(result.stdout)) as archive:
        archive.extractall(dest, filter="data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--host", required=True, help="ssh alias of the server (from the local ssh config)")
    args = parser.parse_args()
    config = load_config(args.config)
    home = paths.arsim_home(config)
    files = wanted_files(config)
    for pair in config["pairs"]:
        dest = paths.pair_folder(home, pair)
        missing = [f for f in files if not (dest / f).exists()]
        if missing:
            dest.mkdir(parents=True, exist_ok=True)
            fetch(args.host, f"{config['server']['repo']}/{config['server']['run']}/pairs/{pair}", missing, dest)
        size = sum((dest / f).stat().st_size for f in files)
        print(f"{pair}: {len(files)} files ({len(missing)} fetched), {size / 1e6:.2f} MB in {dest}")


if __name__ == "__main__":
    main()
