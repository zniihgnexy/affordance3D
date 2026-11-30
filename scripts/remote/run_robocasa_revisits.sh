#!/usr/bin/env bash
# Stage 1a (issue AFFO-28): RoboCasa two-visit pairs from scratch, CPU only, on the server:
#   AFFORDANCE3D_ROBOCASA_PYTHON=<python of the RoboCasa install> \
#     bash scripts/remote/run_robocasa_revisits.sh configs/stage1/robocasa_revisits.yaml [stage ...] [-- key=value ...]
# Without stages it runs generate, repro, check, figure. The RoboCasa install (another project's) is only read:
# no byte code, numba's cache in our scratch folder, RoboCasa's temporary object XML redirected there too
# (affordance3d/revisits/robocasa_scene.py). Rendering uses Mesa's software OpenGL; no GPU is touched.
set -euo pipefail
config="$1"; shift
stages=(); overrides=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; overrides=("$@"); break; fi
  stages+=("$1"); shift
done
[ ${#stages[@]} -gt 0 ] || stages=(generate repro check figure)
: "${AFFORDANCE3D_ROBOCASA_PYTHON:?set it to the python of the RoboCasa install (used read-only)}"
cd "$(dirname "$0")/../.."
source scripts/remote/env.sh
scratch="$AFFORDANCE3D_NAS/tmp/robocasa_scratch"
mkdir -p "$scratch/numba"
export NUMBA_CACHE_DIR="$scratch/numba" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=""
export __EGL_VENDOR_LIBRARY_FILENAMES="${AFFORDANCE3D_MESA_EGL:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-3}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for stage in "${stages[@]}"; do
  case "$stage" in
    generate|repro) py="$AFFORDANCE3D_ROBOCASA_PYTHON" ;;
    check|figure) py=python ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
  echo "== $stage $(date '+%F %T')"
  "$py" scripts/robocasa_revisits.py --config "$config" --stage "$stage" --set "${overrides[@]}"
done
echo "== done $(date '+%F %T')"
