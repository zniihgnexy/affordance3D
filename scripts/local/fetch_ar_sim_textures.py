"""Mac only (issue AFFO-38): the AI-generated textures the demo's kitchens use, and a check that every object model
they need is in the local RoboCasa install.

What is needed, per pair (its meta.json, fetched by `setup_ar_sim_env.sh pairs`):
  - the pair's objects (their asset paths in meta.json);
  - what its kitchen style and layout name in RoboCasa's fixture registry and that lives in the object or texture
    archives: accessories such as stools and knife blocks are object models, and some styles use generated textures
    for cabinets, counters, floor and walls. The registry's `default` entries are included too.
Object models come with the full objaverse and lightwheel registries (`setup_ar_sim_env.sh assets`); a missing one stops
here. The generated textures (a few per style) are read out of their 1.2 GB archive (the official Box link of the
installed RoboCasa commit) by HTTP range requests, file by file and CRC-checked.

    python scripts/local/fetch_ar_sim_textures.py --config configs/report/ar_sim.yaml
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from affordance3d import remote_zip  # noqa: E402
from affordance3d.arsim import paths  # noqa: E402
from affordance3d.experiment import load_config  # noqa: E402

ARCHIVE_OF_REGISTRY = {"objaverse": "objaverse", "lightwheel": "objects_lightwheel"}  # the registries stage 1a used
TEXTURES = "generative_textures"  # box key and folder under assets/


def box_url(links: dict, key: str) -> str:
    shared = links[key].rstrip("/")
    return f"{shared.split('/s/')[0]}/shared/static/{shared.split('/')[-1]}.zip"


def open_archive(url: str) -> remote_zip.RangeReader:
    """A range reader of the archive behind a Box link (the redirect is resolved once; its target serves ranges)."""
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=remote_zip.TIMEOUT_S) as response:
        size, final = int(response.headers["Content-Range"].split("/")[-1]), response.geturl()
    return remote_zip.RangeReader(size, lambda first, last: remote_zip.http_range(final, first, last))


def leaves(node) -> list[str]:
    if isinstance(node, dict):
        return [s for v in node.values() for s in leaves(v)]
    if isinstance(node, list):
        return [s for v in node for s in leaves(v)]
    return [node] if isinstance(node, str) else []


def add_path(wanted: dict[str, set[str]], path: str) -> None:
    """Record an asset path ('objects/<registry>/<category>/<model>[/model.xml]' or 'generative_textures/...')."""
    parts = Path(path).parts
    if parts[0] == "objects":
        if len(parts) < 4 or parts[1] not in ARCHIVE_OF_REGISTRY:
            raise SystemExit(f"object asset {path} is outside the objaverse and lightwheel registries that "
                             "setup_ar_sim_env.sh downloads")
        wanted.setdefault(ARCHIVE_OF_REGISTRY[parts[1]], set()).add("/".join(parts[1:4]) + "/")
    elif parts[0] == TEXTURES:
        wanted.setdefault(TEXTURES, set()).add(path)


def kitchen_needs(assets: Path, layout: int, style: int, wanted: dict[str, set[str]]) -> None:
    """Object models and generated textures that a kitchen's style and layout name through the fixture registry."""
    scenes = assets / "scenes"
    names = set()
    for pattern in (f"kitchen_styles/*/style{style:03d}.yaml", f"kitchen_layouts/*/layout{layout:03d}.yaml"):
        files = sorted(scenes.glob(pattern))
        if len(files) != 1:
            raise SystemExit(f"expected one {pattern} in {scenes}, found {len(files)}")
        names.update(leaves(yaml.safe_load(files[0].read_text())))
    for registry in sorted((assets / "fixtures" / "fixture_registry").glob("*.yaml")):
        entries = yaml.safe_load(registry.read_text()) or {}
        for name, entry in entries.items():
            if name in names or name == "default":
                for value in leaves(entry):
                    if value.startswith(("objects/", TEXTURES + "/")):
                        add_path(wanted, value)


def fetch(reader: remote_zip.RangeReader, key: str, wanted: set[str], dest: Path) -> tuple[int, int]:
    """Extract the wanted files, or folders (ending in '/'; their model.xml is written last: it marks them done)."""
    names = remote_zip.member_names(reader)
    hits = [n for n in names if n in wanted or any(n.startswith(w) for w in wanted if w.endswith("/"))]
    missed = sorted(w for w in wanted if not any(n == w or (w.endswith("/") and n.startswith(w)) for n in hits))
    if missed:
        raise SystemExit(f"{key}: not in the archive: {missed}")
    last = sorted(n for n in hits if n.endswith("/model.xml"))
    return len(wanted), remote_zip.extract_members(reader, [n for n in hits if n not in last] + last, dest, workers=4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    home = paths.arsim_home(config)
    assets = paths.robocasa_assets(home)
    wanted: dict[str, set[str]] = {}
    for name in config["pairs"]:
        meta = json.loads((paths.pair_folder(home, name) / "meta.json").read_text())
        for obj in meta["objects"]:
            add_path(wanted, obj["asset"])
        kitchen_needs(assets, meta["scene"]["layout"], meta["scene"]["style"], wanted)
    links = json.loads((assets / "box_links" / "box_links_assets.json").read_text())
    for key, items in sorted(wanted.items()):
        dest = assets if key == TEXTURES else assets / "objects"
        missing = {w for w in items if not (dest / w / "model.xml" if w.endswith("/") else dest / w).exists()}
        if not missing:
            print(f"{key}: all {len(items)} present")
            continue
        if key != TEXTURES:
            raise SystemExit(f"{key}: {len(missing)} object models missing, for example {min(missing)}; the full "
                             "registries are needed: run envs/local/setup_ar_sim_env.sh assets")
        reader = open_archive(box_url(links, key))
        count, written = fetch(reader, key, missing, dest)
        print(f"{key}: {count} fetched ({len(items) - count} present), {written} files, "
              f"{reader.fetched_bytes / 1e6:.1f} MB read")


if __name__ == "__main__":
    main()
