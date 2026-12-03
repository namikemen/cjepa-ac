#!/usr/bin/env bash
# ==============================================================================
# Week 1 Runner — Group G23 (Kaggle 2xT4)
#
# Modes:
#   MODE=audit : Run checkpoint + dataset audit only
#   MODE=smoke : Run audit + 1 smoke eval (4 episodes, seed 0)
#   MODE=full  : Run audit + 5 seeds (0 1 2 3 4) x 50 episodes PushT_CEM baseline
#
# Guardrails enforced (per AGENTS.md):
#   - SDL_VIDEODRIVER=dummy (headless Push-T rendering)
#   - NUM_ENVS=4 (safe for Kaggle 4 vCPU / 29GB RAM)
#   - Absolute CACHE_DIR path
#   - USE_WANDB=false by default (no author entity)
#   - NO DDP: PARALLEL_2GPU=1 runs pairs of independent seeds on GPU0 & GPU1
#
# Usage:
#   MODE=audit bash scripts/kaggle_run_week1.sh
#   MODE=smoke bash scripts/kaggle_run_week1.sh
#   MODE=full PARALLEL_2GPU=1 bash scripts/kaggle_run_week1.sh
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/kaggle/working}"
REPO_DIR="${REPO_DIR:-${WORK_DIR}/cjepa}"
CACHE_DIR="${CACHE_DIR:-${WORK_DIR}/swm_cache}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/week1}"

MODE="${MODE:-smoke}"   # audit | smoke | full
POLICY="${POLICY:-pusht_videosaur_1_epoch_30}"
REWARD_TAG="${REWARD_TAG:-l2}"
NUM_ENVS="${NUM_ENVS:-4}"
SEEDS="${SEEDS:-0 1 2 3 4}"
SEED="${SEED:-0}"
PARALLEL_2GPU="${PARALLEL_2GPU:-0}"
USE_WANDB="${USE_WANDB:-false}"

export SDL_VIDEODRIVER="dummy"
export STABLEWM_HOME="${CACHE_DIR}"
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${PROJECT_DIR}:${REPO_DIR}:${PYTHONPATH:-}"

mkdir -p "${OUT_DIR}"

run_audit() {
    local audit_json="${OUT_DIR}/audit_${POLICY}.json"
    local ds_name="${DATASET_NAME:-pusht_expert_train}"
    echo "[Week 1] Auditing checkpoint ${POLICY}..."
    CUDA_VISIBLE_DEVICES=0 python3 "${PROJECT_DIR}/diagnostics/audit_cjepa_ckpt.py" \
        --policy "${POLICY}" \
        --cache-dir "${CACHE_DIR}" \
        --repo-dir "${REPO_DIR}" \
        --dataset-name "${ds_name}" \
        --output "${audit_json}"
}

run_eval_seed() {
    local gpu_id="$1"
    local run_seed="$2"
    local num_eval="$3"
    local cem_steps="$4"
    local cem_samples="$5"
    local ds_name="$6"
    local run_name="${7:-}"

    local extra_flags=()
    if [ "${USE_WANDB}" = "true" ]; then
        extra_flags+=(--use-wandb)
    fi
    if [ -n "${run_name}" ]; then
        extra_flags+=(--run-name "${run_name}")
    fi

    echo "[GPU ${gpu_id}] PushT_CEM eval | policy=${POLICY}, seed=${run_seed}, num_eval=${num_eval}, num_envs=${NUM_ENVS}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" python3 "${PROJECT_DIR}/scripts/eval_pusht_unified.py" \
        --method cem \
        --policy "${POLICY}" \
        --reward-tag "${REWARD_TAG}" \
        --seed "${run_seed}" \
        --num-eval "${num_eval}" \
        --num-envs "${NUM_ENVS}" \
        --goal-offset-steps 25 \
        --eval-budget 50 \
        --history-size 1 \
        --frame-skip 1 \
        --horizon 5 \
        --receding-horizon 5 \
        --action-block 5 \
        --cem-steps "${cem_steps}" \
        --cem-samples "${cem_samples}" \
        --cem-topk 30 \
        --dataset-name "${ds_name}" \
        --cache-dir "${CACHE_DIR}" \
        --repo-dir "${REPO_DIR}" \
        --output-dir "${OUT_DIR}" \
        --skip-existing \
        ${extra_flags[@]+"${extra_flags[@]}"}
}

if [ "${MODE}" = "audit" ]; then
    run_audit
    exit 0
fi

if [ "${MODE}" = "smoke" ]; then
    DS_NAME="${DATASET_NAME:-pusht_expert_train}"
    if [ ! -f "${OUT_DIR}/audit_${POLICY}.json" ]; then
        DATASET_NAME="${DS_NAME}" run_audit
    fi
    SMOKE_RUN_NAME="cjepa_cem_pusht_${REWARD_TAG}_smoke_s${SEED}"
    run_eval_seed 0 "${SEED}" "${NUM_EVAL:-4}" "${CEM_STEPS:-15}" "${CEM_SAMPLES:-150}" "${DS_NAME}" "${SMOKE_RUN_NAME}"
elif [ "${MODE}" = "full" ]; then
    DS_NAME="${DATASET_NAME:-pusht_expert_train}"
    if [ ! -f "${OUT_DIR}/audit_${POLICY}.json" ]; then
        DATASET_NAME="${DS_NAME}" run_audit
    fi
    NUM_EVAL_FULL="${NUM_EVAL:-50}"
    CEM_STEPS_FULL="${CEM_STEPS:-30}"
    CEM_SAMPLES_FULL="${CEM_SAMPLES:-300}"

    if [ "${PARALLEL_2GPU}" = "1" ]; then
        echo "[Week 1] Running seeds (${SEEDS}) across 2xT4 (NO DDP)..."
        read -r -a SEED_ARR <<< "${SEEDS}"
        idx=0
        total="${#SEED_ARR[@]}"
        while [ "${idx}" -lt "${total}" ]; do
            s0="${SEED_ARR[${idx}]}"
            run_eval_seed 0 "${s0}" "${NUM_EVAL_FULL}" "${CEM_STEPS_FULL}" "${CEM_SAMPLES_FULL}" "${DS_NAME}" &
            pid0=$!

            pid1=""
            if [ $((idx + 1)) -lt "${total}" ]; then
                s1="${SEED_ARR[$((idx + 1))]}"
                run_eval_seed 1 "${s1}" "${NUM_EVAL_FULL}" "${CEM_STEPS_FULL}" "${CEM_SAMPLES_FULL}" "${DS_NAME}" &
                pid1=$!
            fi

            wait "${pid0}"
            if [ -n "${pid1}" ]; then
                wait "${pid1}"
            fi
            idx=$((idx + 2))
        done
    else
        for s in ${SEEDS}; do
            run_eval_seed 0 "${s}" "${NUM_EVAL_FULL}" "${CEM_STEPS_FULL}" "${CEM_SAMPLES_FULL}" "${DS_NAME}"
        done
    fi
else
    echo "[ERROR] Unknown MODE='${MODE}'. Expected: audit | smoke | full" >&2
    exit 1
fi

echo "[OK] Week 1 outputs saved in ${OUT_DIR}"
ls -lh "${OUT_DIR}" || true
