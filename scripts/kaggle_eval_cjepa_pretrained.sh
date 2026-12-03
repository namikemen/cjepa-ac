#!/usr/bin/env bash
# ==============================================================================
# Run Pretrained Causal-JEPA Push-T Planning Evaluation on Kaggle 2xT4
#
# Guardrails enforced (per AGENTS.md):
#   - world.num_envs=4 (prevents 4-vCPU hang / RAM OOM vs default 50)
#   - wandb.use_wandb=false (avoids authors' default wandb entity)
#   - SDL_VIDEODRIVER=dummy (headless pygame rendering on Kaggle)
#   - Absolute cache_dir path (avoids unexpanded '~' bug in src/plan/run.py)
#   - No DDP: 2 independent seeds on GPU0 & GPU1 when PARALLEL_2GPU=1
#
# Usage:
#   MODE=smoke bash scripts/kaggle_eval_cjepa_pretrained.sh
#   MODE=full  bash scripts/kaggle_eval_cjepa_pretrained.sh
#   MODE=full PARALLEL_2GPU=1 bash scripts/kaggle_eval_cjepa_pretrained.sh
# ==============================================================================

set -euo pipefail

WORK_DIR="${WORK_DIR:-/kaggle/working}"
REPO_DIR="${REPO_DIR:-${WORK_DIR}/cjepa}"
CACHE_DIR="${CACHE_DIR:-${WORK_DIR}/swm_cache}"
MASKED_SLOTS="${MASKED_SLOTS:-1}"
POLICY="${POLICY:-pusht_videosaur_${MASKED_SLOTS}_epoch_30}"
MODE="${MODE:-smoke}"            # smoke (4 evals) | full (50 evals)
NUM_ENVS="${NUM_ENVS:-4}"        # Safe for Kaggle 4 vCPU
SEED="${SEED:-0}"
SEED_GPU1="${SEED_GPU1:-1}"
PARALLEL_2GPU="${PARALLEL_2GPU:-0}"
USE_WANDB="${USE_WANDB:-false}"

if [ "${MODE}" = "smoke" ]; then
    NUM_EVAL="${NUM_EVAL:-4}"
    CEM_STEPS="${CEM_STEPS:-15}"
    CEM_SAMPLES="${CEM_SAMPLES:-150}"
    if [ -z "${DATASET_NAME:-}" ] && [ -d "${CACHE_DIR}/pusht_expert_smoke" ]; then
        DATASET_NAME="pusht_expert_smoke"
    else
        DATASET_NAME="${DATASET_NAME:-pusht_expert_train}"
    fi
else
    NUM_EVAL="${NUM_EVAL:-50}"
    CEM_STEPS="${CEM_STEPS:-30}"
    CEM_SAMPLES="${CEM_SAMPLES:-300}"
    DATASET_NAME="${DATASET_NAME:-pusht_expert_train}"
fi

export PYTHONPATH="${REPO_DIR}"
export STABLEWM_HOME="${CACHE_DIR}"
export SDL_VIDEODRIVER="dummy"
export HYDRA_FULL_ERROR=1

cd "${REPO_DIR}"

run_one_seed() {
    local gpu_id="$1"
    local run_seed="$2"
    local out_file="cjepa_pretrained_m${MASKED_SLOTS}_pusht_${MODE}_s${run_seed}.txt"

    echo "[GPU ${gpu_id}] Starting C-JEPA Push-T planning: policy=${POLICY}, mode=${MODE}, num_eval=${NUM_EVAL}, num_envs=${NUM_ENVS}, seed=${run_seed}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" python3 src/plan/run.py \
        seed="${run_seed}" \
        policy="${POLICY}" \
        cache_dir="${CACHE_DIR}" \
        world.num_envs="${NUM_ENVS}" \
        world.history_size=1 \
        world.frame_skip=1 \
        plan_config.horizon=5 \
        plan_config.receding_horizon=5 \
        plan_config.action_block=5 \
        solver.n_steps="${CEM_STEPS}" \
        solver.num_samples="${CEM_SAMPLES}" \
        eval.num_eval="${NUM_EVAL}" \
        eval.eval_budget=50 \
        eval.dataset_name="${DATASET_NAME}" \
        eval.goal_offset_steps=25 \
        wandb.use_wandb="${USE_WANDB}" \
        output.filename="${out_file}"
}

if [ "${PARALLEL_2GPU}" = "1" ]; then
    echo "Launching 2 independent seeds in parallel on 2xT4 (NO DDP)..."
    run_one_seed 0 "${SEED}" &
    PID0=$!
    run_one_seed 1 "${SEED_GPU1}" &
    PID1=$!
    wait "${PID0}"
    wait "${PID1}"
    echo "Both GPU runs finished!"
else
    run_one_seed 0 "${SEED}"
fi

echo "Results saved under: ${REPO_DIR}/src/plan/"
ls -lh "${REPO_DIR}/src/plan/"cjepa_pretrained_*.txt || true
