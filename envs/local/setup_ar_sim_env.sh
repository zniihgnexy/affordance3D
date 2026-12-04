#!/usr/bin/env bash
# Mac only (issue AFFO-38): environment and data of the interactive simulated AR demo (scripts/local/ar_sim.sh).
#
#   AFFORDANCE3D_SSH_HOST=<ssh alias of the server> bash envs/local/setup_ar_sim_env.sh [step ...]
#   (no step: env sources assets pairs objects, in this order)
#
#   env      conda env "affordance3d-arsim" (Python 3.11, envs/local/requirements-arsim.txt); never touches other envs
#   sources  robosuite and RoboCasa at the commits the stage-1a pairs were generated with, installed editable, no deps
#   assets   RoboCasa's kitchen textures, fixtures and the objaverse and lightwheel object registries (official Box
#            links of that RoboCasa commit; about 3.9 GB of archives, 9.4 GB unpacked). The full registries are needed:
#            RoboCasa draws the objects from them, and the draws decide where some appliances stand
#   pairs    meta.json, cameras.json and the reference frames of the PSNR check, copied from the server's stage-1a run
#            (small files only; needs AFFORDANCE3D_SSH_HOST, the ssh alias of the server)
#   objects  the few AI-generated textures the pairs' kitchen styles use, read out of that 1.2 GB archive by HTTP
#            range requests (and a check that every object model the pairs and styles name is present)
#
# Everything lands outside the repository, in AFFORDANCE3D_ARSIM_HOME (default ~/affordance3d_arsim). The steps can be
# rerun: finished parts are skipped and interrupted downloads resume.
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV_NAME="${AFFORDANCE3D_ARSIM_ENV:-affordance3d-arsim}"
ARSIM_HOME="${AFFORDANCE3D_ARSIM_HOME:-$HOME/affordance3d_arsim}"
CONDA="${CONDA_EXE:-$(command -v conda || echo /opt/anaconda3/bin/conda)}"
ROBOSUITE_URL=https://github.com/ARISE-Initiative/robosuite.git
ROBOSUITE_SHA=5ce6643f3092639d08f7b0f90ed1c6a84f50552c   # robosuite 1.5.2, as on the server
ROBOCASA_URL=https://github.com/robocasa/robocasa.git
ROBOCASA_SHA=7bfc60c9d26c02506d4265cbe0e86b35e6e25d42    # robocasa 1.0.1 (RoboCasa365), as on the server
CONFIG=configs/report/ar_sim.yaml
ASSETS="$ARSIM_HOME/robocasa/robocasa/models/assets"
[ "$(uname -s)" = Darwin ] || { echo "this setup is for the Mac; the server never runs the viewer" >&2; exit 2; }
mkdir -p "$ARSIM_HOME/downloads"

in_env() { "$CONDA" run --no-capture-output -n "$ENV_NAME" "$@"; }

step_env() {
  local envs; envs="$("$CONDA" env list | awk '{print $1}')"
  if ! grep -qx "$ENV_NAME" <<<"$envs"; then
    "$CONDA" create -y -n "$ENV_NAME" -c conda-forge --override-channels "python>=3.11.4,<3.12"  # tarfile filters
  fi
  in_env python -m pip install -r envs/local/requirements-arsim.txt
}

clone_at() {  # folder url sha
  if [ ! -d "$1/.git" ]; then git init -q "$1"; git -C "$1" remote add origin "$2"; fi
  if [ "$(git -C "$1" rev-parse -q --verify HEAD || true)" != "$3" ]; then
    git -C "$1" fetch -q --depth 1 origin "$3"
    git -C "$1" -c advice.detachedHead=false checkout -q FETCH_HEAD
  fi
  echo "$(basename "$1") at $(git -C "$1" rev-parse HEAD)"
}

step_sources() {
  clone_at "$ARSIM_HOME/robosuite" "$ROBOSUITE_URL" "$ROBOSUITE_SHA"
  clone_at "$ARSIM_HOME/robocasa" "$ROBOCASA_URL" "$ROBOCASA_SHA"
  in_env python -m pip install --no-deps -e "$ARSIM_HOME/robosuite" -e "$ARSIM_HOME/robocasa"
  in_env python -c "import robocasa, robosuite, mujoco; print('robocasa', robocasa.__version__, 'robosuite', robosuite.__version__, 'mujoco', mujoco.__version__)"
}

box_url() {  # key of RoboCasa's box_links_assets.json -> direct download URL (as in its download_kitchen_assets.py)
  python3 -c "import json,sys; u=json.load(open(sys.argv[1]))[sys.argv[2]].rstrip('/'); print(u.split('/s/')[0] + '/shared/static/' + u.split('/')[-1] + '.zip')" \
    "$ASSETS/box_links/box_links_assets.json" "$1"
}

fetch_pack() {  # box key, folder under assets/ that the archive unpacks into
  local zip="$ARSIM_HOME/downloads/$1.zip" done="$ASSETS/$2/.affordance3d_complete"
  [ -f "$done" ] && { echo "$2 present"; return; }
  local url; url="$(box_url "$1")"
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    { [ -f "$zip" ] && unzip -tq "$zip" >/dev/null 2>&1; } && break  # complete from an earlier run
    curl -sSL --http2 --fail -C - --retry 5 --retry-delay 5 -o "$zip" "$url" && break
    echo "download of $1 interrupted (attempt $attempt), resuming" >&2; sleep 5
  done
  unzip -tq "$zip" >/dev/null 2>&1 || { rm -f "$zip"; echo "$1: archive damaged, removed; rerun this step" >&2; exit 1; }
  mkdir -p "$(dirname "$ASSETS/$2")"
  unzip -oq "$zip" -d "$(dirname "$ASSETS/$2")"
  rm "$zip"
  touch "$done"
  echo "$2 unpacked ($(du -sh "$ASSETS/$2" | cut -f1))"
}

step_assets() {
  fetch_pack textures textures &
  fetch_pack fixtures_lightwheel fixtures &
  fetch_pack objaverse objects/objaverse &
  fetch_pack objects_lightwheel objects/lightwheel &
  wait
  for f in textures fixtures objects/objaverse objects/lightwheel; do
    [ -f "$ASSETS/$f/.affordance3d_complete" ] || { echo "asset pack $f incomplete; rerun this step" >&2; exit 1; }
  done
}

step_objects() {
  in_env python scripts/local/fetch_ar_sim_textures.py --config "$CONFIG"
}

step_pairs() {
  : "${AFFORDANCE3D_SSH_HOST:?set it to the ssh alias of the server}"
  in_env python scripts/local/fetch_ar_sim_pairs.py --config "$CONFIG" --host "$AFFORDANCE3D_SSH_HOST"
}

steps=("$@")
[ ${#steps[@]} -gt 0 ] || steps=(env sources assets pairs objects)
for s in "${steps[@]}"; do
  echo "== $s $(date '+%F %T')"
  "step_$s"
done
echo "== done $(date '+%F %T')"
