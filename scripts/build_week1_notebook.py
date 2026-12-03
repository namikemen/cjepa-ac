#!/usr/bin/env python3
"""Build a self-contained Kaggle notebook bundle for Group G23 Week 1."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "scripts" / "kaggle_kernel_week1"
NOTEBOOK_PATH = OUT_DIR / "cjepa-g23-week-1.ipynb"
METADATA_PATH = OUT_DIR / "kernel-metadata.json"

EMBED_PATHS = [
    "diagnostics/audit_cjepa_ckpt.py",
    "diagnostics/eval_harness.py",
    "scripts/eval_pusht_unified.py",
    "scripts/kaggle_run_week1.sh",
    "tests/test_eval_harness.py",
]


def _to_source_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _code_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": _to_source_lines(source),
    }


def _md_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": _to_source_lines(source),
    }


def build_notebook(run_full_eval: bool = False) -> dict:
    encoded_files: dict[str, str] = {}
    for rel_path in EMBED_PATHS:
        raw_bytes = (PROJECT_ROOT / rel_path).read_bytes()
        encoded_files[rel_path] = base64.b64encode(raw_bytes).decode("ascii")

    cell0_md = """# Group G23 — Week 1: Checkpoint Audit & Unified 5-Metric Push-T Baseline (`PushT_CEM`)

**Topic:** *Actor-Critic Policy Learning with Latent Rewards in Causal-JEPA* (`arXiv:2602.11389`)

This self-contained notebook executes the full **Week 1** pipeline:
1. Extract Week 1 code (`diagnostics/`, `scripts/`, `tests/`) into `/kaggle/working/project` and run unit tests.
2. Install `galilai-group/cjepa` + 3 pinned third-party dependencies (`stable-pretraining@92b5841`, `stable-worldmodel@221ac82`, `nerv@v0.1.0`).
3. Download the pre-trained checkpoint `pusht_videosaur_1_epoch_30_object.ckpt` (`HazelNam/CJEPA`) and `pusht_expert_train` / `pusht_expert_smoke` datasets.
4. Run **Checkpoint Audit** (`audit_cjepa_ckpt.py`) to export JSON inspecting `action_encoder`, FP16/FP32, and attention weights `w_s`.
5. Run **Unified 5-Metric Smoke Eval** (`eval_pusht_unified.py`, 4 episodes) to verify all 5 metrics (`success_rate`, `coverage_pct`, `steps_to_success`, `inference_time_ms`, `returned_reward_history`).
6. *(Optional)* Set `RUN_FULL_EVAL=1` in the final cell to run the full **5 seeds x 50 episodes** `PushT_CEM` baseline on 2xT4.

**Recommended Kaggle Notebook Configuration:**
- **Accelerator:** `GPU T4 x2` (or `GPU T4 x1`)
- **Internet:** `ON`
- **Persistence:** `Files only`"""

    cell1_hw = """# Cell 1: Hardware & disk check
import os, subprocess, torch

WORK_DIR = "/kaggle/working"
CACHE_DIR = f"{WORK_DIR}/swm_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
print(subprocess.check_output(["df", "-h", WORK_DIR], text=True))"""

    encoded_json_literal = json.dumps(encoded_files, indent=2)
    cell2_materialize = f"""# Cell 2: Materialize Week 1 project files & run local unit tests
import base64
import os
import subprocess
from pathlib import Path

PROJECT_DIR = Path("/kaggle/working/project")
EMBEDDED_FILES = {encoded_json_literal}

for rel_path, b64_payload in EMBEDDED_FILES.items():
    dest = PROJECT_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(base64.b64decode(b64_payload.encode("ascii")))

(PROJECT_DIR / "diagnostics" / "__init__.py").write_text("", encoding="utf-8")
os.chmod(PROJECT_DIR / "scripts" / "kaggle_run_week1.sh", 0o755)
print(f"[OK] Materialized {{len(EMBEDDED_FILES)}} files into {{PROJECT_DIR}}")

res = subprocess.run(
    ["python3", "-m", "unittest", "discover", "-s", str(PROJECT_DIR / "tests"), "-v"],
    cwd=str(PROJECT_DIR),
    check=True,
)"""

    cell3_setup = """%%bash
# Cell 3: Install system deps, clone cjepa, and install pinned third-party repos
set -euo pipefail

WORK_DIR="/kaggle/working"
REPO_DIR="${WORK_DIR}/cjepa"

echo "[1/5] Installing system deps (swig, ffmpeg, unzip)..."
apt-get update -qq && apt-get install -y -qq swig ffmpeg unzip > /dev/null

echo "[2/5] Cloning galilai-group/cjepa..."
if [ ! -d "${REPO_DIR}/.git" ]; then
    git clone -q https://github.com/galilai-group/cjepa.git "${REPO_DIR}"
fi
if [ ! -d "${REPO_DIR}/custom_models" ]; then
    git -C "${REPO_DIR}" checkout a07c8ab8255f5a2f373585d9aaad86251ed3586c -- custom_models
fi

echo "[3/5] Installing core Python dependencies..."
pip install -q --upgrade pip setuptools wheel setuptools-scm
pip install -q gdown huggingface_hub \\
    einops av accelerate tensorboard tensorboardX wget \\
    pygame pymunk shapely hydra-core loguru tabulate \\
    lightning torchmetrics datasets nevergrad timm \\
    requests-cache prettytable submitit zstandard typer \\
    hydra-submitit-launcher richuru rich filelock \\
    "transformers==4.49.0" "gymnasium>=0.29" minigrid

echo "[4/5] Installing optional dependencies (best-effort)..."
for pkg in seaborn webdataset hickle pycocotools minari ogbench torchcodec; do
    pip install -q "$pkg" || echo "[WARN] Optional package '$pkg' skipped"
done

echo "[5/5] Installing pinned third-party repos (stable-pretraining, stable-worldmodel, nerv)..."
mkdir -p "${REPO_DIR}/src/third_party"
cd "${REPO_DIR}/src/third_party"

if [ ! -d "stable-pretraining" ]; then
    wget -q -O spt.zip "https://github.com/galilai-group/stable-pretraining/archive/92b584174e48a43644ac747a85db8e5599043a1d.zip"
    unzip -q spt.zip && mv stable-pretraining-92b584174e48a43644ac747a85db8e5599043a1d stable-pretraining && rm -f spt.zip
fi
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 pip install --no-deps --no-build-isolation -e "${REPO_DIR}/src/third_party/stable-pretraining"

if [ ! -d "stable-worldmodel" ]; then
    wget -q -O swm.zip "https://github.com/galilai-group/stable-worldmodel/archive/221ac820a1adea75bed99df45ab592bb5f42306c.zip"
    unzip -q swm.zip && mv stable-worldmodel-221ac820a1adea75bed99df45ab592bb5f42306c stable-worldmodel && rm -f swm.zip
fi
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 pip install --no-deps --no-build-isolation -e "${REPO_DIR}/src/third_party/stable-worldmodel"

if [ ! -d "nerv" ]; then
    wget -q -O nerv.zip "https://github.com/Wuziyi616/nerv/archive/refs/tags/v0.1.0.zip"
    unzip -q nerv.zip && mv nerv-0.1.0 nerv && rm -f nerv.zip
fi
if [ -f "${REPO_DIR}/src/custom_codes/misc.py" ]; then
    cp "${REPO_DIR}/src/custom_codes/misc.py" "${REPO_DIR}/src/third_party/nerv/nerv/utils/misc.py"
fi
python3 -c "import site; open(site.getsitepackages()[0] + '/cjepa_third_party.pth', 'w').write('${REPO_DIR}/src/third_party\\n${REPO_DIR}/src/third_party/nerv\\n')"

echo "[OK] Environment setup completed!" """

    cell4_data = """%%bash
# Cell 4: Stage pretrained Push-T C-JEPA checkpoint & dataset (Kaggle Dataset first, then HF/GDrive)
set -euo pipefail

WORK_DIR="/kaggle/working"
CACHE_DIR="${WORK_DIR}/swm_cache"
KAGGLE_CORE_DIR="/kaggle/input/cjepa-pusht-core"
POLICY="pusht_videosaur_1_epoch_30"
CKPT_FILE="${POLICY}_object.ckpt"
CKPT_PATH="${CACHE_DIR}/${CKPT_FILE}"
CKPT_URL="https://huggingface.co/HazelNam/CJEPA/resolve/main/cjepa-ckpts/${CKPT_FILE}"

mkdir -p "${CACHE_DIR}"

if [ -d "${KAGGLE_CORE_DIR}" ]; then
    echo "[OK] Found attached Kaggle Dataset at ${KAGGLE_CORE_DIR}, symlinking core files..."
    for fname in \\
        "${CKPT_FILE}" \\
        "pusht_videosaur_model.ckpt" \\
        "pusht_expert_action_meta.pkl" \\
        "pusht_expert_proprio_meta.pkl" \\
        "pusht_expert_state_meta.pkl"; do
        if [ ! -e "${CACHE_DIR}/${fname}" ] && [ -e "${KAGGLE_CORE_DIR}/${fname}" ]; then
            ln -s "${KAGGLE_CORE_DIR}/${fname}" "${CACHE_DIR}/${fname}"
        fi
    done
fi

if [ ! -e "${CKPT_PATH}" ]; then
    echo "Downloading ${CKPT_FILE} (~106 MB)..."
    wget -q -O "${CKPT_PATH}" "${CKPT_URL}"
fi
ls -lh "${CKPT_PATH}"

if [ -d "${CACHE_DIR}/pusht_expert_train" ]; then
    echo "[OK] pusht_expert_train already exists."
elif [ -d "${KAGGLE_CORE_DIR}/pusht_expert_train" ]; then
    ln -s "${KAGGLE_CORE_DIR}/pusht_expert_train" "${CACHE_DIR}/pusht_expert_train"
    echo "[OK] Symlinked from ${KAGGLE_CORE_DIR}/pusht_expert_train"
    if [ ! -e "${CACHE_DIR}/pusht_expert_val" ] && [ -d "${KAGGLE_CORE_DIR}/pusht_expert_val" ]; then
        ln -s "${KAGGLE_CORE_DIR}/pusht_expert_val" "${CACHE_DIR}/pusht_expert_val"
    fi
elif [ -d "/kaggle/input/pusht-expert/pusht_expert_train" ]; then
    ln -s /kaggle/input/pusht-expert/pusht_expert_train "${CACHE_DIR}/pusht_expert_train"
    echo "[OK] Symlinked from /kaggle/input/pusht-expert/pusht_expert_train"
else
    echo "Downloading pusht_expert from Google Drive (may stop at 50 files if rate-limited)..."
    mkdir -p "${WORK_DIR}/gdrive_pusht"
    gdown --folder "https://drive.google.com/drive/folders/19ST8nfhZ4rMxrTfh2kgBErCcS5Kk1o-D" \\
        -O "${WORK_DIR}/gdrive_pusht" --remaining-ok || echo "[WARN] gdown hit folder/rate limit; continuing with downloaded subset"
    for z in "${WORK_DIR}/gdrive_pusht"/*.zip; do
        [ -e "$z" ] || continue
        unzip -q -o "$z" -d "${CACHE_DIR}"
        rm -f "$z"
    done
    for d in pusht_expert_train pusht_expert_val; do
        if [ -d "${WORK_DIR}/gdrive_pusht/${d}" ] && [ ! -d "${CACHE_DIR}/${d}" ]; then
            mv "${WORK_DIR}/gdrive_pusht/${d}" "${CACHE_DIR}/${d}"
        fi
    done
fi
ls -lh "${CACHE_DIR}" """

    cell5_audit = """%%bash
# Cell 5: Week 1 Gate W1a — Checkpoint & Dataset Audit
set -euo pipefail

DS_NAME="pusht_expert_train"
PROJECT_DIR=/kaggle/working/project \\
OUT_DIR=/kaggle/working/results/week1 \\
MODE=audit \\
DATASET_NAME="${DS_NAME}" \\
bash /kaggle/working/project/scripts/kaggle_run_week1.sh

echo "=== AUDIT REPORT ==="
cat /kaggle/working/results/week1/audit_pusht_videosaur_1_epoch_30.json"""

    cell6_smoke = """%%bash
# Cell 6: Week 1 Smoke Eval (4 episodes, unified 5-metric harness)
set -euo pipefail

PROJECT_DIR=/kaggle/working/project \\
OUT_DIR=/kaggle/working/results/week1 \\
MODE=smoke \\
bash /kaggle/working/project/scripts/kaggle_run_week1.sh

echo "=== SUMMARY CSV ==="
cat /kaggle/working/results/week1/summary.csv
echo "=== SMOKE JSON ==="
cat /kaggle/working/results/week1/cjepa_cem_pusht_l2_smoke_s0.json"""

    default_full_flag = "1" if run_full_eval else "0"
    cell7_full = """%%bash
# Cell 7: Full 5-Seed PushT_CEM Baseline (set RUN_FULL_EVAL=1 to run)
set -euo pipefail

RUN_FULL_EVAL="${RUN_FULL_EVAL:-__DEFAULT_RUN_FULL_EVAL__}"
if [ "${RUN_FULL_EVAL}" != "1" ]; then
    echo "[INFO] Skipping Full 5-Seed Baseline (set RUN_FULL_EVAL=1 to execute 5 seeds x 50 episodes)."
    exit 0
fi

NUM_GPUS=$(nvidia-smi -L | wc -l)
PAR=0
if [ "${NUM_GPUS}" -ge 2 ]; then
    PAR=1
fi

PROJECT_DIR=/kaggle/working/project \\
OUT_DIR=/kaggle/working/results/week1 \\
MODE=full \\
PARALLEL_2GPU="${PAR}" \\
SEEDS="${SEEDS:-0 1 2 3 4}" \\
bash /kaggle/working/project/scripts/kaggle_run_week1.sh

python3 - <<'PY'
import csv, json, statistics
from pathlib import Path

out_dir = Path("/kaggle/working/results/week1")
seed_files = []
for s in [0, 1, 2, 3, 4]:
    p = out_dir / f"cjepa_cem_pusht_l2_s{s}.json"
    if p.exists():
        seed_files.append((s, json.loads(p.read_text(encoding="utf-8"))))

if not seed_files:
    raise SystemExit("No full 5-seed JSON files found!")

csv_path = out_dir / "summary_full_5seeds.csv"
rows = []
for s, data in seed_files:
    cov = data["coverage_pct"]
    sts = data["steps_to_success"]
    tim = data["inference_time_ms"]
    rew = data["returned_reward_history"]
    rows.append({
        "seed": s,
        "num_episodes": data["num_episodes"],
        "success_rate": data["success_rate"],
        "coverage_final_mean": cov["final_mean"],
        "coverage_max_mean": cov["max_mean"],
        "steps_to_success_solved": sts["mean_solved"] if sts["mean_solved"] is not None else float("nan"),
        "steps_to_success_capped": sts["mean_all_capped"],
        "inference_per_env_step_ms": tim["per_env_step_ms"],
        "inference_per_decision_ms": tim["per_decision_ms_mean"],
        "env_return_mean": rew["env_return_mean"],
        "wall_time_sec": tim["total_eval_wall_time_sec"],
    })

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("=== FULL 5-SEED SUMMARY CSV ===")
print(csv_path.read_text(encoding="utf-8"))
print("=== AGGREGATE ACROSS SEEDS (mean +- std) ===")
for key in [
    "success_rate",
    "coverage_final_mean",
    "coverage_max_mean",
    "steps_to_success_solved",
    "steps_to_success_capped",
    "inference_per_env_step_ms",
    "inference_per_decision_ms",
    "env_return_mean",
]:
    vals = [float(r[key]) for r in rows if r[key] == r[key]]
    m = statistics.fmean(vals) if vals else float("nan")
    sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    print(f"  {key:28s}: {m:.4f} +- {sd:.4f} (n={len(vals)})")
PY""".replace("__DEFAULT_RUN_FULL_EVAL__", default_full_flag)

    notebook = {
        "cells": [
            _md_cell("g23-w1-intro", cell0_md),
            _code_cell("g23-w1-hw", cell1_hw),
            _code_cell("g23-w1-files", cell2_materialize),
            _code_cell("g23-w1-setup", cell3_setup),
            _code_cell("g23-w1-data", cell4_data),
            _code_cell("g23-w1-audit", cell5_audit),
            _code_cell("g23-w1-smoke", cell6_smoke),
            _code_cell("g23-w1-full", cell7_full),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return notebook


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Week 1 self-contained Kaggle notebook.")
    parser.add_argument(
        "--run-full-eval",
        action="store_true",
        help="Default Cell 7 RUN_FULL_EVAL to 1 (executes full 5-seed x 50-episode PushT_CEM baseline).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = build_notebook(run_full_eval=args.run_full_eval)
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")

    metadata = {
        "id": "ikenote/cjepa-g23-week-1",
        "title": "CJEPA G23 Week 1",
        "code_file": "cjepa-g23-week-1.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["ikenote/cjepa-pusht-core"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Built {NOTEBOOK_PATH} (run_full_eval={args.run_full_eval}) and {METADATA_PATH}")


if __name__ == "__main__":
    main()
