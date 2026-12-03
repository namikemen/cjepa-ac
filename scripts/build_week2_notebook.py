#!/usr/bin/env python3
"""Build self-contained Kaggle GPU notebook for Group G23 Week 2 (Gate W2)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "scripts" / "kaggle_kernel_week2"
NOTEBOOK_PATH = OUT_DIR / "cjepa-g23-week-2.ipynb"
METADATA_PATH = OUT_DIR / "kernel-metadata.json"

EMBED_PATHS = [
    "ac/__init__.py",
    "ac/hungarian_gpu.py",
    "ac/latent_reward.py",
    "ac/latent_buffer.py",
    "diagnostics/audit_cjepa_ckpt.py",
    "diagnostics/eval_harness.py",
    "diagnostics/diagnose_latent_reward.py",
    "analysis/__init__.py",
    "analysis/summarize_eval.py",
    "scripts/kaggle_run_week2.sh",
    "tests/test_eval_harness.py",
    "tests/test_summarize_eval.py",
    "tests/test_week2_latent_reward_and_buffer.py",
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


def build_notebook() -> dict:
    encoded_files = {
        rel_path: base64.b64encode((PROJECT_ROOT / rel_path).read_bytes()).decode("ascii")
        for rel_path in EMBED_PATHS
    }
    encoded_json = json.dumps(encoded_files, indent=2)

    cell0_md = """# Group G23 — Week 2 (Gate W2): Latent Reward $r_{\\text{IS-dist}}$, GPU Hungarian & Offline HER Buffer

Run comprehensive Week 2 verification and diagnostics on Kaggle GPU T4:
1. Attach `ikenote/cjepa-pusht-core` + staged slots output from `ikenote/cjepa-g23-stage-slots`.
2. Install `cjepa` + pinned deps (`stable-pretraining@92b5841`, `stable-worldmodel@221ac82`, `nerv@v0.1.0`, `transformers==4.49.0`).
3. Run the full Unit Test suite (including PyTorch CUDA `fp16` + SciPy equivalence + anti-leak checks).
4. Run `diagnostics/diagnose_latent_reward.py` to export `week2_diagnostics.json`, `week2_correlation_table.md`, `ws_slot_masks_viz.png`, and `slots_manifest.json`."""

    cell1_hw = """# Cell 1: Hardware/GPU & /kaggle/input mount check
import os, subprocess, torch
from pathlib import Path

WORK_DIR = "/kaggle/working"
CACHE_DIR = f"{WORK_DIR}/swm_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
print(subprocess.check_output(["df", "-h", WORK_DIR], text=True))

for hit in sorted(Path("/kaggle/input").rglob("manifest.json")):
    if (hit.parent / "train" / "slots.npy").is_file():
        print("[OK] Found staged slots manifest:", hit)
for hit in sorted(Path("/kaggle/input").rglob("pusht_videosaur_1_epoch_30_object.ckpt")):
    print("[OK] Found pretrained checkpoint:", hit)"""

    cell2_files = f"""# Cell 2: Materialize Week 2 project files into /kaggle/working/project
import base64
import os
from pathlib import Path

PROJECT_DIR = Path("/kaggle/working/project")
EMBEDDED_FILES = {encoded_json}

for rel_path, payload in EMBEDDED_FILES.items():
    dest = PROJECT_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(base64.b64decode(payload.encode("ascii")))

(PROJECT_DIR / "diagnostics" / "__init__.py").write_text("", encoding="utf-8")
os.chmod(PROJECT_DIR / "scripts" / "kaggle_run_week2.sh", 0o755)
print(f"[OK] Materialized {{len(EMBEDDED_FILES)}} files into {{PROJECT_DIR}}")"""

    cell3_setup = """%%bash
# Cell 3: Install system deps, clone cjepa, install pinned third-party repos & symlink core cache
set -euo pipefail

WORK_DIR="/kaggle/working"
REPO_DIR="${WORK_DIR}/cjepa"
CACHE_DIR="${WORK_DIR}/swm_cache"
mkdir -p "${CACHE_DIR}"

echo "[1/4] Installing system deps..."
apt-get update -qq && apt-get install -y -qq swig ffmpeg unzip > /dev/null

echo "[2/4] Cloning galilai-group/cjepa..."
if [ ! -d "${REPO_DIR}/.git" ]; then
    git clone -q https://github.com/galilai-group/cjepa.git "${REPO_DIR}"
fi
if [ ! -d "${REPO_DIR}/custom_models" ]; then
    git -C "${REPO_DIR}" checkout a07c8ab8255f5a2f373585d9aaad86251ed3586c -- custom_models
fi

echo "[3/4] Installing Python dependencies..."
pip install -q --upgrade pip setuptools wheel setuptools-scm
pip install -q gdown huggingface_hub \
    einops av accelerate tensorboard tensorboardX wget \
    pygame pymunk shapely hydra-core loguru tabulate \
    lightning torchmetrics datasets nevergrad timm \
    requests-cache prettytable submitit zstandard typer \
    hydra-submitit-launcher richuru rich filelock scipy matplotlib \
    "transformers==4.49.0" "gymnasium>=0.29" minigrid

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

echo "[4/4] Symlinking cjepa-pusht-core into ${CACHE_DIR}..."
CORE_CKPT=$(find /kaggle/input -name "pusht_videosaur_1_epoch_30_object.ckpt" -print -quit || true)
if [ -n "${CORE_CKPT}" ]; then
    KAGGLE_CORE_DIR=$(dirname "${CORE_CKPT}")
    for fname in pusht_videosaur_1_epoch_30_object.ckpt pusht_videosaur_model.ckpt pusht_expert_action_meta.pkl pusht_expert_proprio_meta.pkl pusht_expert_state_meta.pkl pusht_expert_train pusht_expert_val; do
        if [ ! -e "${CACHE_DIR}/${fname}" ] && [ -e "${KAGGLE_CORE_DIR}/${fname}" ]; then
            ln -s "${KAGGLE_CORE_DIR}/${fname}" "${CACHE_DIR}/${fname}"
        fi
    done
fi
ls -lh "${CACHE_DIR}" """

    cell4_tests = """%%bash
# Cell 4: Run full unit test suite (including PyTorch CUDA fp16 & SciPy checks)
set -euo pipefail

export PYTHONPATH="/kaggle/working/project:/kaggle/working/cjepa:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES=0 python3 -m unittest discover -s /kaggle/working/project/tests -v"""

    cell5_diag = """%%bash
# Cell 5: Run Gate W2 Diagnostics (GPU Hungarian + Spearman/Pearson Corr + Mask Viz + HER Buffer)
set -euo pipefail

PROJECT_DIR=/kaggle/working/project \
OUT_DIR=/kaggle/working/results/week2 \
CACHE_DIR=/kaggle/working/swm_cache \
MAX_EPISODES=200 \
bash /kaggle/working/project/scripts/kaggle_run_week2.sh

# Expose results directly at /kaggle/working/week2_outputs for easy retrieval
mkdir -p /kaggle/working/week2_outputs
cp /kaggle/working/results/week2/* /kaggle/working/week2_outputs/
ls -lh /kaggle/working/week2_outputs/
cat /kaggle/working/week2_outputs/week2_correlation_table.md"""

    return {
        "cells": [
            _md_cell("g23-w2-intro", cell0_md),
            _code_cell("g23-w2-hw", cell1_hw),
            _code_cell("g23-w2-files", cell2_files),
            _code_cell("g23-w2-setup", cell3_setup),
            _code_cell("g23-w2-tests", cell4_tests),
            _code_cell("g23-w2-diag", cell5_diag),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    metadata = {
        "id": "ikenote/cjepa-g23-week-2",
        "title": "CJEPA G23 Week 2",
        "code_file": "cjepa-g23-week-2.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["ikenote/cjepa-pusht-core"],
        "competition_sources": [],
        "kernel_sources": ["ikenote/cjepa-g23-stage-slots"],
        "model_sources": [],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Built {NOTEBOOK_PATH} and {METADATA_PATH}")


if __name__ == "__main__":
    main()
