#!/usr/bin/env bash
# ==============================================================================
# Week 2 Runner — Group G23 (Kaggle T4)
# Runs full PyTorch/CUDA/SciPy unit tests + Gate W2 latent reward & buffer diagnostics.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/kaggle/working}"
REPO_DIR="${REPO_DIR:-${WORK_DIR}/cjepa}"
CACHE_DIR="${CACHE_DIR:-${WORK_DIR}/swm_cache}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/week2}"
MAX_EPISODES="${MAX_EPISODES:-200}"
POLICY="${POLICY:-pusht_videosaur_1_epoch_30}"

export SDL_VIDEODRIVER="dummy"
export STABLEWM_HOME="${CACHE_DIR}"
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${PROJECT_DIR}:${REPO_DIR}:${PYTHONPATH:-}"

mkdir -p "${OUT_DIR}"

echo "[Week 2] Running full unit test suite (including PyTorch/CUDA/SciPy checks)..."
CUDA_VISIBLE_DEVICES=0 python3 -m unittest discover -s "${PROJECT_DIR}/tests" -v

echo "[Week 2] Running Gate W2 Latent Reward & Offline Buffer diagnostics..."
SLOTS_ARGS=()
if [ -n "${SLOTS_DIR:-}" ]; then
    SLOTS_ARGS+=(--slots-dir "${SLOTS_DIR}")
fi

CUDA_VISIBLE_DEVICES=0 python3 "${PROJECT_DIR}/diagnostics/diagnose_latent_reward.py" \
    --policy "${POLICY}" \
    --cache-dir "${CACHE_DIR}" \
    --repo-dir "${REPO_DIR}" \
    --output-dir "${OUT_DIR}" \
    --max-episodes "${MAX_EPISODES}" \
    ${SLOTS_ARGS[@]+"${SLOTS_ARGS[@]}"}

echo "[OK] Week 2 outputs saved in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
