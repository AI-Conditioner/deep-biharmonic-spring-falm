#!/usr/bin/env bash
set -uo pipefail
ulimit -u 65536 2>/dev/null || ulimit -u 4096 2>/dev/null || true
TAG="$1"
shift
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EXP_DIR="${DEEPRITZ_EXP_DIR:-${REPO_ROOT}/outputs}"
BASE_DIR="${EXP_DIR}/round22_7h_explore"
OUT="${BASE_DIR}/${TAG}"
mkdir -p "${OUT}"
if [ -f "${CONDA_EXE%/*}/../etc/profile.d/conda.sh" ]; then
  source "${CONDA_EXE%/*}/../etc/profile.d/conda.sh"
  conda activate "${DEEPRITZ_ENV:-drm}" || true
fi
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
cd "${REPO_ROOT}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
HOST="$(hostname)"
echo "[START] tag=${TAG} host=${HOST} cuda=${CUDA_VISIBLE_DEVICES:-unset} nproc_soft=$(ulimit -u) time=$(date -Iseconds)"
python -u src/sota_v4_suite.py --round-name round22_7h_explore --tag "${TAG}" --output-dir "${OUT}" --prestep 2000 --train-step 2000 --write-step 50 "$@" > "${OUT}/output.log" 2>&1
RC=$?
echo "[DONE] tag=${TAG} rc=${RC} host=${HOST} time=$(date -Iseconds)"
tail -n 6 "${OUT}/output.log" || true
if [ -f "${OUT}/metrics_${TAG}.json" ]; then
  python -c '
import json, sys
m = json.load(open(sys.argv[1]))
keys = ["tag","pde","arch","init_mode","width","n_hidden","test_error","test_error_last","boost_stage1_error","svd_lls_test_error_best","strong_svd_test_error_best","train_sec","peak_vram_mib","pirate_alphas","svd_lls_info_best","strong_svd_info_best"]
print("METRICS:", json.dumps({k: m.get(k) for k in keys}))
' "${OUT}/metrics_${TAG}.json" || true
fi
exit ${RC}
