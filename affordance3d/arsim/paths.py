"""Where the Mac keeps what the AR demo needs, all outside the repository (issue AFFO-38).

    <home>/robosuite, <home>/robocasa    source checkouts at the server's commits (envs/local/setup_ar_sim_env.sh)
    <home>/robocasa/robocasa/models/assets   RoboCasa's textures, fixtures and the few object models used
    <home>/pairs/<pair>/                  meta.json, visit_*/cameras.json and the reference frames of the PSNR check

<home> is AFFORDANCE3D_ARSIM_HOME, else the config's `home_default` (~ expanded).
"""

from __future__ import annotations

import os
from pathlib import Path

HOME_ENV = "AFFORDANCE3D_ARSIM_HOME"


def arsim_home(config: dict) -> Path:
    return Path(os.environ.get(HOME_ENV) or config["home_default"]).expanduser()


def robocasa_assets(home: Path) -> Path:
    return home / "robocasa" / "robocasa" / "models" / "assets"


def pair_folder(home: Path, pair: str) -> Path:
    return home / "pairs" / pair
