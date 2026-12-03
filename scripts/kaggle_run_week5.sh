#!/usr/bin/env bash
# ==============================================================================
# Week 5 Diagnostics & Ablation Runner — Group G23 (Kaggle 2xT4, NO DDP)
#
# Runs:
#   1. Full unit test suite (local + CUDA)
#   2. GPU deep diagnostics (temporal_ws, compare_rollouts, imag_audit, latency)
#   3. Closed-loop control frequency ablation (exec_steps in {2, 5}) in parallel
#      across 2xT4 (NO DDP):
#        GPU0 -> AC is_dist (s0..s4) at exec_steps=2 and exec_steps=5
#        GPU1 -> AC uniform (s0..s4) at exec_steps=2 and exec_steps=5
#   4. Publication figures fig1..fig5 + fig9 via analysis/plot_week5_figures.py
#   5. Stage all lightweight outputs (zero .pt files) into STAGE_DIR
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/kaggle/working}"
REPO_DIR="${REPO_DIR:-${WORK_DIR}/cjepa}"
CACHE_DIR="${CACHE_DIR:-${WORK_DIR}/swm_cache}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/week5}"
STAGE_DIR="${STAGE_DIR:-${WORK_DIR}/week5_outputs}"

POLICY="${POLICY:-pusht_videosaur_1_epoch_30}"
EVAL_EPISODES="${EVAL_EPISODES:-50}"
NUM_ENVS="${NUM_ENVS:-4}"
PARALLEL_2GPU="${PARALLEL_2GPU:-1}"
SKIP_TESTS="${SKIP_TESTS:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

export SDL_VIDEODRIVER="dummy"
export STABLEWM_HOME="${CACHE_DIR}"
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${PROJECT_DIR}:${REPO_DIR}:${PYTHONPATH:-}"

mkdir -p "${OUT_DIR}/figures" "${OUT_DIR}/videos" "${OUT_DIR}/exec_steps_eval" "${STAGE_DIR}"

SLOTS_ARGS=()
if [ -n "${SLOTS_DIR:-}" ]; then
    SLOTS_ARGS+=(--slots-dir "${SLOTS_DIR}")
fi

NUM_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
echo "[Week 5] NUM_GPUS=${NUM_GPUS} | PARALLEL_2GPU=${PARALLEL_2GPU} | OUT_DIR=${OUT_DIR} | STAGE_DIR=${STAGE_DIR}"

if [ "${SKIP_TESTS}" != "1" ]; then
    echo "[1/5] Running full unit test suite..."
    python3 -m unittest discover -s "${PROJECT_DIR}/tests" -v
fi

echo "[2/5] Running Week 5 GPU diagnostics (temporal_ws, compare_rollouts, imag_audit, latency)..."
CUDA_VISIBLE_DEVICES=0 python3 "${PROJECT_DIR}/diagnostics/diagnose_week5_rollouts.py" \
    --mode all \
    --policy "${POLICY}" \
    --cache-dir "${CACHE_DIR}" \
    --repo-dir "${REPO_DIR}" \
    --results-root "${PROJECT_DIR}/results" \
    --candidates-json "${PROJECT_DIR}/results/week5/week5_failure_candidates.json" \
    --output-dir "${OUT_DIR}" \
    --device cuda \
    ${SLOTS_ARGS[@]+"${SLOTS_ARGS[@]}"}

run_exec_sweep_for_reward() {
    local gpu_id="$1"
    local reward_tag="$2"
    local eval_dir="${OUT_DIR}/exec_steps_eval"

    for exec_steps in 2 5; do
        for seed in 0 1 2 3 4; do
            local ac_run="cjepa_ac_pusht_${reward_tag}_s${seed}"
            local out_name="cjepa_ac_pusht_${reward_tag}_exec${exec_steps}_s${seed}"
            local out_json="${eval_dir}/${out_name}.json"
            if [ "${SKIP_EXISTING}" = "1" ] && [ -f "${out_json}" ]; then
                echo "[Skip] ${out_json} already exists."
                continue
            fi
            local ckpt_path
            ckpt_path=$(python3 -c "
from pathlib import Path
from diagnostics.diagnose_week5_rollouts import find_ac_checkpoint
print(find_ac_checkpoint('${ac_run}', [Path('/kaggle/working/checkpoints'), Path('/kaggle/working'), Path('/kaggle/input')]))
")
            local paired_json="${PROJECT_DIR}/results/week1/cjepa_cem_pusht_l2_s${seed}.json"
            echo "[GPU ${gpu_id}] Eval ${out_name} (exec_steps=${exec_steps}, ckpt=${ckpt_path})"
            CUDA_VISIBLE_DEVICES="${gpu_id}" python3 "${PROJECT_DIR}/scripts/eval_pusht_unified.py" \
                --method ac \
                --policy "${POLICY}" \
                --ac-checkpoint "${ckpt_path}" \
                --ac-exec-steps "${exec_steps}" \
                --paired-eval-json "${paired_json}" \
                --reward-tag "${reward_tag}_exec${exec_steps}" \
                --seed "${seed}" \
                --num-eval "${EVAL_EPISODES}" \
                --num-envs "${NUM_ENVS}" \
                --cache-dir "${CACHE_DIR}" \
                --repo-dir "${REPO_DIR}" \
                --output-dir "${eval_dir}" \
                --run-name "${out_name}" \
                --skip-existing \
                --device cuda
        done
    done
}

echo "[3/5] Running Closed-Loop Frequency Ablation (exec_steps in {2, 5}, 5 seeds x 2 rewards)..."
if [ "${PARALLEL_2GPU}" = "1" ] && [ "${NUM_GPUS}" -ge 2 ]; then
    run_exec_sweep_for_reward 0 isdist &
    pid0=$!
    run_exec_sweep_for_reward 1 uniform &
    pid1=$!

    rc0=0
    rc1=0
    set +e
    wait "${pid0}"
    rc0=$?
    wait "${pid1}"
    rc1=$?
    set -e
    if [ "${rc0}" -ne 0 ] || [ "${rc1}" -ne 0 ]; then
        echo "[ERROR] exec_steps sweep failed (rc0=${rc0}, rc1=${rc1})" >&2
        exit 1
    fi
else
    run_exec_sweep_for_reward 0 isdist
    run_exec_sweep_for_reward 0 uniform
fi

echo "[4/5] Summarizing exec_steps ablation & generating publication figures..."
python3 "${PROJECT_DIR}/analysis/summarize_exec_steps.py" \
    --results-root "${PROJECT_DIR}/results" \
    --exec-eval-dir "${OUT_DIR}/exec_steps_eval" \
    --out-json "${OUT_DIR}/exec_steps_ablation_summary.json" \
    --out-md "${OUT_DIR}/exec_steps_ablation_table.md"

python3 "${PROJECT_DIR}/analysis/plot_week5_figures.py" \
    --stats-json "${PROJECT_DIR}/results/week5/week5_master_stats.json" \
    --output-dir "${OUT_DIR}/figures" \
    --exec-steps-json "${OUT_DIR}/exec_steps_ablation_summary.json"

echo "[5/5] Staging lightweight Week 5 outputs (zero .pt files) to ${STAGE_DIR}..."
mkdir -p "${STAGE_DIR}/figures" "${STAGE_DIR}/videos" "${STAGE_DIR}/exec_steps_eval"
for f in "${OUT_DIR}"/*.json "${OUT_DIR}"/*.md "${OUT_DIR}"/*.csv "${PROJECT_DIR}/results/week5"/*.json "${PROJECT_DIR}/results/week5"/*.md; do
    [ -f "${f}" ] || continue
    cp -f "${f}" "${STAGE_DIR}/"
done
for f in "${OUT_DIR}/figures"/*.png "${OUT_DIR}/figures"/*.pdf; do
    [ -f "${f}" ] || continue
    cp -f "${f}" "${STAGE_DIR}/figures/"
done
for f in "${OUT_DIR}/videos"/*.gif "${OUT_DIR}/videos"/*.mp4; do
    [ -f "${f}" ] || continue
    cp -f "${f}" "${STAGE_DIR}/videos/"
done
for f in "${OUT_DIR}/exec_steps_eval"/*.json "${OUT_DIR}/exec_steps_eval"/*.csv; do
    [ -f "${f}" ] || continue
    cp -f "${f}" "${STAGE_DIR}/exec_steps_eval/"
done

echo "[OK] Week 5 staged outputs in ${STAGE_DIR}:"
find "${STAGE_DIR}" -maxdepth 2 -type f | sort
