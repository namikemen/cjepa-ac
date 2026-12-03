#!/usr/bin/env bash
# ==============================================================================
# Week 3 Runner — Group G23 (Kaggle 2xT4, NO DDP)
#
# Modes:
#   MODE=smoke            : GPU unit tests + 500->600 step resume train + 4-ep paired eval
#   MODE=gate_w3          : GPU unit tests + seed 0 100k PushT_AC (is_dist+imag vs is_dist offline)
#   MODE=ablation_uniform : seed 0 100k PushT_AC (uniform_dist+imag vs uniform_dist offline)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/kaggle/working}"
REPO_DIR="${REPO_DIR:-${WORK_DIR}/cjepa}"
CACHE_DIR="${CACHE_DIR:-${WORK_DIR}/swm_cache}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/week3}"
CKPT_DIR="${CKPT_DIR:-${WORK_DIR}/checkpoints/week3}"

MODE="${MODE:-gate_w3}"
POLICY="${POLICY:-pusht_videosaur_1_epoch_30}"
SEED="${SEED:-0}"
TOTAL_STEPS="${TOTAL_STEPS:-100000}"
NUM_ENVS="${NUM_ENVS:-4}"
PARALLEL_2GPU="${PARALLEL_2GPU:-1}"
USE_WANDB="${USE_WANDB:-false}"
PAIRED_JSON="${PAIRED_JSON:-${PROJECT_DIR}/results/week1/cjepa_cem_pusht_l2_s${SEED}.json}"

export SDL_VIDEODRIVER="dummy"
export STABLEWM_HOME="${CACHE_DIR}"
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${PROJECT_DIR}:${REPO_DIR}:${PYTHONPATH:-}"

mkdir -p "${OUT_DIR}" "${CKPT_DIR}"

SLOTS_ARGS=()
if [ -n "${SLOTS_DIR:-}" ]; then
    SLOTS_ARGS+=(--slots-dir "${SLOTS_DIR}")
fi
WANDB_ARGS=()
if [ "${USE_WANDB}" = "true" ]; then
    WANDB_ARGS+=(--use-wandb)
fi
PAIRED_ARGS=()
if [ -f "${PAIRED_JSON}" ]; then
    PAIRED_ARGS+=(--paired-eval-json "${PAIRED_JSON}")
fi

NUM_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
echo "[Week 3] MODE=${MODE} | SEED=${SEED} | NUM_GPUS=${NUM_GPUS} | PARALLEL_2GPU=${PARALLEL_2GPU}"

run_tests() {
    echo "[Week 3] Running full unit test suite..."
    CUDA_VISIBLE_DEVICES=0 python3 -m unittest discover -s "${PROJECT_DIR}/tests" -v
}

run_train_ac() {
    local gpu_id="$1"
    local reward_mode="$2"
    local reward_tag="$3"
    local imag_horizon="$4"
    local total_steps="$5"
    local run_name="$6"
    shift 6

    echo "[GPU ${gpu_id}] Training ${run_name} (reward=${reward_mode}, imag_horizon=${imag_horizon}, steps=${total_steps})"
    CUDA_VISIBLE_DEVICES="${gpu_id}" python3 "${PROJECT_DIR}/scripts/train_pusht_ac.py" \
        --policy "${POLICY}" \
        --cache-dir "${CACHE_DIR}" \
        --repo-dir "${REPO_DIR}" \
        --output-dir "${OUT_DIR}" \
        --ckpt-dir "${CKPT_DIR}" \
        --run-name "${run_name}" \
        --reward-mode "${reward_mode}" \
        --reward-tag "${reward_tag}" \
        --imag-horizon "${imag_horizon}" \
        --total-steps "${total_steps}" \
        --seed "${SEED}" \
        --num-envs "${NUM_ENVS}" \
        --preload-ram \
        ${SLOTS_ARGS[@]+"${SLOTS_ARGS[@]}"} \
        ${PAIRED_ARGS[@]+"${PAIRED_ARGS[@]}"} \
        ${WANDB_ARGS[@]+"${WANDB_ARGS[@]}"} \
        "$@"
}

if [ "${MODE}" = "smoke" ]; then
    run_tests
    SMOKE_NAME="cjepa_ac_pusht_isdist_smoke_s${SEED}"
    # 1. Initial 500-step train
    run_train_ac 0 "is_dist" "isdist_smoke" 2 500 "${SMOKE_NAME}" \
        --resume never \
        --save-every 250 \
        --log-every 100 \
        --val-every 250 \
        --eval-every 500 \
        --eval-episodes 4 \
        --imag-warmup-steps 100 \
        --skip-final-eval

    # 2. Auto-resume from step 500 -> 600 + 4-ep paired eval
    run_train_ac 0 "is_dist" "isdist_smoke" 2 600 "${SMOKE_NAME}" \
        --resume auto \
        --save-every 100 \
        --log-every 100 \
        --val-every 100 \
        --eval-every 0 \
        --imag-warmup-steps 100 \
        --final-eval-episodes 4

    # 3. Verify standalone eval_pusht_unified.py --method ac hook
    CUDA_VISIBLE_DEVICES=0 python3 "${PROJECT_DIR}/scripts/eval_pusht_unified.py" \
        --method ac \
        --policy "${POLICY}" \
        --ac-checkpoint "${CKPT_DIR}/${SMOKE_NAME}/best.pt" \
        --ac-exec-steps 1 \
        --reward-tag "isdist_smoke_eval" \
        --seed "${SEED}" \
        --num-eval 4 \
        --num-envs "${NUM_ENVS}" \
        --cache-dir "${CACHE_DIR}" \
        --repo-dir "${REPO_DIR}" \
        --output-dir "${OUT_DIR}" \
        --run-name "${SMOKE_NAME}_cli_eval" \
        ${PAIRED_ARGS[@]+"${PAIRED_ARGS[@]}"}

elif [ "${MODE}" = "gate_w3" ]; then
    run_tests
    RUN_IMAG="cjepa_ac_pusht_isdist_s${SEED}"
    RUN_OFF="cjepa_ac_pusht_isdist_offline_s${SEED}"

    if [ "${PARALLEL_2GPU}" = "1" ] && [ "${NUM_GPUS}" -ge 2 ]; then
        echo "[Week 3] Launching Gate W3 runs in parallel across 2xT4 (NO DDP)..."
        run_train_ac 0 "is_dist" "isdist" 3 "${TOTAL_STEPS}" "${RUN_IMAG}" --final-eval-episodes 50 &
        pid0=$!
        run_train_ac 1 "is_dist" "isdist_offline" 0 "${TOTAL_STEPS}" "${RUN_OFF}" --final-eval-episodes 50 &
        pid1=$!
        wait "${pid0}"
        wait "${pid1}"
    else
        echo "[Week 3] Launching Gate W3 runs sequentially on GPU 0..."
        run_train_ac 0 "is_dist" "isdist" 3 "${TOTAL_STEPS}" "${RUN_IMAG}" --final-eval-episodes 50
        run_train_ac 0 "is_dist" "isdist_offline" 0 "${TOTAL_STEPS}" "${RUN_OFF}" --final-eval-episodes 50
    fi

elif [ "${MODE}" = "ablation_uniform" ]; then
    RUN_UNI_IMAG="cjepa_ac_pusht_uniform_s${SEED}"
    RUN_UNI_OFF="cjepa_ac_pusht_uniform_offline_s${SEED}"

    if [ "${PARALLEL_2GPU}" = "1" ] && [ "${NUM_GPUS}" -ge 2 ]; then
        run_train_ac 0 "uniform_dist" "uniform" 3 "${TOTAL_STEPS}" "${RUN_UNI_IMAG}" --final-eval-episodes 50 &
        pid0=$!
        run_train_ac 1 "uniform_dist" "uniform_offline" 0 "${TOTAL_STEPS}" "${RUN_UNI_OFF}" --final-eval-episodes 50 &
        pid1=$!
        wait "${pid0}"
        wait "${pid1}"
    else
        run_train_ac 0 "uniform_dist" "uniform" 3 "${TOTAL_STEPS}" "${RUN_UNI_IMAG}" --final-eval-episodes 50
        run_train_ac 0 "uniform_dist" "uniform_offline" 0 "${TOTAL_STEPS}" "${RUN_UNI_OFF}" --final-eval-episodes 50
    fi
else
    echo "[ERROR] Unknown MODE='${MODE}'. Expected: smoke | gate_w3 | ablation_uniform" >&2
    exit 1
fi

echo "[OK] Week 3 outputs saved in ${OUT_DIR}:"
ls -lh "${OUT_DIR}" || true
