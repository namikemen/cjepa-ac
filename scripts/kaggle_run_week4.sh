#!/usr/bin/env bash
# ==============================================================================
# Week 4 Runner — Group G23 (Kaggle 2xT4, NO DDP)
#
# Modes:
#   MODE=core      : Complete 5-seed Core PushT_AC (is_dist, H_imag=3): seeds 1..4
#                    Wave 1: GPU0 s1 || GPU1 s2
#                    Wave 2: GPU0 s3 || GPU1 s4
#   MODE=ablations : Run Reward & Rollout ablations (5 waves, Wave 5 time-guarded):
#                    Wave 1: GPU0 uniform H=3 s0 || GPU1 uniform H=3 s1
#                    Wave 2: GPU0 uniform H=3 s2 || GPU1 uniform H=3 s3
#                    Wave 3: GPU0 uniform H=3 s4 || GPU1 isdist_offline H=0 s1
#                    Wave 4: GPU0 isdist_offline H=0 s2 || GPU1 uniform_offline H=0 s0
#                    Wave 5 (if elapsed < MAX_SESSION_HOURS): GPU0 uniform_offline s1 || GPU1 s2
#   MODE=custom    : Run custom SEEDS with REWARD_MODE, REWARD_TAG, IMAG_HORIZON
#
# Guardrails enforced (per AGENTS.md & Gate W1-W3):
#   - SDL_VIDEODRIVER=dummy, NUM_ENVS=4, USE_WANDB=false by default
#   - NO DDP: independent 1 seed / GPU on GPU0 & GPU1
#   - --preload-ram (mmap=False) for Kaggle CPU RAM speed
#   - --paired-eval-json per seed from results/week1/cjepa_cem_pusht_l2_s{seed}.json
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/kaggle/working}"
REPO_DIR="${REPO_DIR:-${WORK_DIR}/cjepa}"
CACHE_DIR="${CACHE_DIR:-${WORK_DIR}/swm_cache}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/week4}"
CKPT_DIR="${CKPT_DIR:-${WORK_DIR}/checkpoints/week4}"
STAGE_DIR="${STAGE_DIR:-}"

MODE="${MODE:-core}"
POLICY="${POLICY:-pusht_videosaur_1_epoch_30}"
TOTAL_STEPS="${TOTAL_STEPS:-100000}"
FINAL_EVAL_EPISODES="${FINAL_EVAL_EPISODES:-50}"
NUM_ENVS="${NUM_ENVS:-4}"
PARALLEL_2GPU="${PARALLEL_2GPU:-1}"
USE_WANDB="${USE_WANDB:-false}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MAX_SESSION_HOURS="${MAX_SESSION_HOURS:-8.5}"
MAX_WALL_HOURS="${MAX_WALL_HOURS:-9.5}"

# Custom mode options
SEEDS="${SEEDS:-0}"
REWARD_MODE="${REWARD_MODE:-is_dist}"
REWARD_TAG="${REWARD_TAG:-}"
IMAG_HORIZON="${IMAG_HORIZON:-3}"

export SDL_VIDEODRIVER="dummy"
export STABLEWM_HOME="${CACHE_DIR}"
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${PROJECT_DIR}:${REPO_DIR}:${PYTHONPATH:-}"

SESSION_START_EPOCH=$(date +%s)

mkdir -p "${OUT_DIR}" "${CKPT_DIR}"

SLOTS_ARGS=()
if [ -n "${SLOTS_DIR:-}" ]; then
    SLOTS_ARGS+=(--slots-dir "${SLOTS_DIR}")
fi
WANDB_ARGS=()
if [ "${USE_WANDB}" = "true" ]; then
    WANDB_ARGS+=(--use-wandb)
fi

NUM_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
echo "[Week 4] MODE=${MODE} | TOTAL_STEPS=${TOTAL_STEPS} | NUM_GPUS=${NUM_GPUS} | PARALLEL_2GPU=${PARALLEL_2GPU} | SKIP_EXISTING=${SKIP_EXISTING}"

default_reward_tag() {
    local reward_mode="$1"
    local imag_horizon="$2"
    local base_tag="isdist"
    if [ "${reward_mode}" = "uniform_dist" ]; then
        base_tag="uniform"
    fi
    if [ "${imag_horizon}" = "0" ]; then
        echo "${base_tag}_offline"
    else
        echo "${base_tag}"
    fi
}

stage_outputs() {
    if [ -z "${STAGE_DIR}" ]; then
        return 0
    fi
    mkdir -p "${STAGE_DIR}/checkpoints"
    local copied=0
    for f in "${OUT_DIR}"/*.json "${OUT_DIR}"/*.csv "${OUT_DIR}"/*.md; do
        [ -e "${f}" ] || continue
        cp -f "${f}" "${STAGE_DIR}/"
        copied=$((copied + 1))
    done
    for rdir in "${CKPT_DIR}"/cjepa_ac_pusht_*; do
        [ -d "${rdir}" ] || continue
        if [ -f "${rdir}/best.pt" ]; then
            local rname
            rname=$(basename "${rdir}")
            mkdir -p "${STAGE_DIR}/checkpoints/${rname}"
            cp -f "${rdir}/best.pt" "${STAGE_DIR}/checkpoints/${rname}/best.pt"
        fi
    done
    echo "[Stage] Synced ${copied} result files (plus best.pt checkpoints) to ${STAGE_DIR}"
}

run_one_ac() {
    local gpu_id="$1"
    local reward_mode="$2"
    local reward_tag="$3"
    local imag_horizon="$4"
    local run_seed="$5"

    if [ -z "${reward_tag}" ]; then
        reward_tag=$(default_reward_tag "${reward_mode}" "${imag_horizon}")
    fi

    local run_name="cjepa_ac_pusht_${reward_tag}_s${run_seed}"
    local out_json="${OUT_DIR}/${run_name}.json"

    if [ "${SKIP_EXISTING}" = "1" ] && [ -f "${out_json}" ]; then
        echo "[Skip] ${out_json} already exists."
        return 0
    fi

    local paired_json="${PAIRED_JSON_OVERRIDE:-${PROJECT_DIR}/results/week1/cjepa_cem_pusht_l2_s${run_seed}.json}"
    local paired_args=()
    if [ -f "${paired_json}" ]; then
        paired_args+=(--paired-eval-json "${paired_json}")
    else
        echo "[WARN] Paired Week 1 JSON not found for seed ${run_seed}: ${paired_json}" >&2
    fi

    echo "[GPU ${gpu_id}] Starting ${run_name} (reward=${reward_mode}, imag_horizon=${imag_horizon}, seed=${run_seed}, steps=${TOTAL_STEPS}, paired=${paired_json})"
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
        --total-steps "${TOTAL_STEPS}" \
        --final-eval-episodes "${FINAL_EVAL_EPISODES}" \
        --seed "${run_seed}" \
        --num-envs "${NUM_ENVS}" \
        --max-wall-hours "${MAX_WALL_HOURS}" \
        --preload-ram \
        ${SLOTS_ARGS[@]+"${SLOTS_ARGS[@]}"} \
        ${paired_args[@]+"${paired_args[@]}"} \
        ${WANDB_ARGS[@]+"${WANDB_ARGS[@]}"}
}

run_pair() {
    # Each spec has format: reward_mode:reward_tag:imag_horizon:seed
    local spec0="$1"
    local spec1="${2:-}"

    local m0 t0 h0 s0
    IFS=':' read -r m0 t0 h0 s0 <<< "${spec0}"

    if [ -z "${spec1}" ]; then
        run_one_ac 0 "${m0}" "${t0}" "${h0}" "${s0}"
        stage_outputs
        return 0
    fi

    local m1 t1 h1 s1
    IFS=':' read -r m1 t1 h1 s1 <<< "${spec1}"

    if [ "${PARALLEL_2GPU}" = "1" ] && [ "${NUM_GPUS}" -ge 2 ]; then
        echo "[Wave] Launching parallel pair on 2xT4 (NO DDP): GPU0=${m0}/${t0}/H=${h0}/s${s0} || GPU1=${m1}/${t1}/H=${h1}/s${s1}"
        run_one_ac 0 "${m0}" "${t0}" "${h0}" "${s0}" &
        local pid0=$!
        run_one_ac 1 "${m1}" "${t1}" "${h1}" "${s1}" &
        local pid1=$!

        local rc0=0
        local rc1=0
        set +e
        wait "${pid0}"
        rc0=$?
        wait "${pid1}"
        rc1=$?
        set -e

        stage_outputs
        if [ "${rc0}" -ne 0 ] || [ "${rc1}" -ne 0 ]; then
            echo "[ERROR] Wave failed (rc0=${rc0}, rc1=${rc1})" >&2
            return 1
        fi
    else
        echo "[Wave] Running sequentially on GPU 0..."
        run_one_ac 0 "${m0}" "${t0}" "${h0}" "${s0}"
        stage_outputs
        run_one_ac 0 "${m1}" "${t1}" "${h1}" "${s1}"
        stage_outputs
    fi
}

within_session_budget() {
    python3 -c "import time, sys; elapsed_h = (time.time() - ${SESSION_START_EPOCH}) / 3600.0; print(f'[Budget] Elapsed={elapsed_h:.2f}h / max_session_hours=${MAX_SESSION_HOURS}'); sys.exit(0 if elapsed_h < float('${MAX_SESSION_HOURS}') else 1)"
}

if [ "${MODE}" = "core" ]; then
    echo "[Week 4 Core] Completing seeds 1..4 of PushT_AC (is_dist, H_imag=3)..."
    run_pair "is_dist:isdist:3:1" "is_dist:isdist:3:2"
    run_pair "is_dist:isdist:3:3" "is_dist:isdist:3:4"

elif [ "${MODE}" = "ablations" ]; then
    echo "[Week 4 Ablations] Running uniform_dist (s0..s4) + offline H=0 ablations..."
    run_pair "uniform_dist:uniform:3:0" "uniform_dist:uniform:3:1"
    run_pair "uniform_dist:uniform:3:2" "uniform_dist:uniform:3:3"
    run_pair "uniform_dist:uniform:3:4" "is_dist:isdist_offline:0:1"
    run_pair "is_dist:isdist_offline:0:2" "uniform_dist:uniform_offline:0:0"

    if within_session_budget; then
        run_pair "uniform_dist:uniform_offline:0:1" "uniform_dist:uniform_offline:0:2"
    else
        echo "[Budget] Skipping Wave 5 (uniform_offline s1 & s2) to preserve safe Kaggle session finish."
    fi

elif [ "${MODE}" = "custom" ]; then
    read -r -a SEED_ARR <<< "${SEEDS}"
    idx=0
    total="${#SEED_ARR[@]}"
    while [ "${idx}" -lt "${total}" ]; do
        s0="${SEED_ARR[${idx}]}"
        spec0="${REWARD_MODE}:${REWARD_TAG}:${IMAG_HORIZON}:${s0}"
        spec1=""
        if [ $((idx + 1)) -lt "${total}" ]; then
            s1="${SEED_ARR[$((idx + 1))]}"
            spec1="${REWARD_MODE}:${REWARD_TAG}:${IMAG_HORIZON}:${s1}"
        fi
        run_pair "${spec0}" "${spec1}"
        idx=$((idx + 2))
    done
else
    echo "[ERROR] Unknown MODE='${MODE}'. Expected: core | ablations | custom" >&2
    exit 1
fi

stage_outputs
echo "[OK] Week 4 (${MODE}) outputs in ${OUT_DIR}:"
ls -lh "${OUT_DIR}" || true
