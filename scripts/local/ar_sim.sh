#!/usr/bin/env bash
# Mac only (issue AFFO-38): the interactive simulated AR demo, from the repository root:
#
#   bash scripts/local/ar_sim.sh --pair pair_0085                 # window: W/A/S/D/Q/E walk, Shift, drag, V, H, R, Esc
#   bash scripts/local/ar_sim.sh --pair pair_0085 --mode check    # rebuild check (PSNR against the server's frames)
#   bash scripts/local/ar_sim.sh --pair pair_0085 --mode record   # fixed-route MP4, offscreen
#   bash scripts/local/ar_sim.sh --pair pair_0085 --mode fps      # frame rate on the same route, in the window
#
# Needs the env and data of envs/local/setup_ar_sim_env.sh (once). Arguments go to scripts/ar_sim.py.
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV_NAME="${AFFORDANCE3D_ARSIM_ENV:-affordance3d-arsim}"
CONDA="${CONDA_EXE:-$(command -v conda || echo /opt/anaconda3/bin/conda)}"
[ "$(uname -s)" = Darwin ] || { echo "the AR demo runs on the Mac" >&2; exit 2; }
ARSIM_HOME="${AFFORDANCE3D_ARSIM_HOME:-$HOME/affordance3d_arsim}"
mkdir -p "$ARSIM_HOME/scratch/numba"
export NUMBA_CACHE_DIR="$ARSIM_HOME/scratch/numba" PYTHONDONTWRITEBYTECODE=1
exec "$CONDA" run --no-capture-output -n "$ENV_NAME" python scripts/ar_sim.py "$@"
