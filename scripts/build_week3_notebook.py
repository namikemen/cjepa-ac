#!/usr/bin/env python3
"""Build self-contained Kaggle GPU notebook for Group G23 Week 3 (Gate W3: PushT_AC)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "scripts" / "kaggle_kernel_week3"
NOTEBOOK_PATH = OUT_DIR / "cjepa-g23-week-3.ipynb"
METADATA_PATH = OUT_DIR / "kernel-metadata.json"

EMBED_PATHS = [
    "ac/__init__.py",
    "ac/hungarian_gpu.py",
    "ac/latent_reward.py",
    "ac/latent_buffer.py",
    "ac/networks.py",
    "ac/imagination.py",
    "ac/td3_bc.py",
    "ac/policy.py",
    "diagnostics/audit_cjepa_ckpt.py",
    "diagnostics/eval_harness.py",
    "diagnostics/diagnose_latent_reward.py",
    "analysis/__init__.py",
    "analysis/summarize_eval.py",
    "scripts/eval_pusht_unified.py",
    "scripts/train_pusht_ac.py",
    "scripts/kaggle_run_week3.sh",
    "tests/test_eval_harness.py",
    "tests/test_summarize_eval.py",
    "tests/test_week2_latent_reward_and_buffer.py",
    "tests/test_week3_pusht_ac.py",
    "results/week1/cjepa_cem_pusht_l2_s0.json",
    "results/week1/cjepa_cem_pusht_l2_s1.json",
    "results/week1/cjepa_cem_pusht_l2_s2.json",
    "results/week1/cjepa_cem_pusht_l2_s3.json",
    "results/week1/cjepa_cem_pusht_l2_s4.json",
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

    cell0_md = """# Group G23 — Week 3 (Gate W3): Closed-Loop `PushT_AC` Training & Paired Evaluation

Implement and validate **PushT_AC** (Set-Attention Actor-Critic + TD3+BC + $r_{\\text{IS-dist}}$ + C-JEPA short-horizon imagination) on Kaggle GPU T4:
1. Attach `ikenote/cjepa-pusht-core` + staged slots `ikenote/cjepa-g23-stage-slots`.
2. Install `cjepa` + pinned deps (`stable-pretraining@92b5841`, `stable-worldmodel@221ac82`, `nerv@v0.1.0`, `transformers==4.49.0`).
3. Run full Unit Tests on CUDA (including `test_week3_pusht_ac.py`).
4. Smoke-test training + auto-resume + `eval_pusht_unified.py --method ac`.
5. Run Gate W3 Seed 0 (`100k` steps): `PushT_AC (is_dist + imag H=3)` vs. `PushT_AC (is_dist offline H=0)` with paired 50-episode evaluation against `PushT_CEM` Seed 0."""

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
print(subprocess.check_output(["free", "-h"], text=True))

for hit in sorted(Path("/kaggle/input").rglob("manifest.json")):
    if (hit.parent / "train" / "slots.npy").is_file():
        print("[OK] Found staged slots manifest:", hit)
for hit in sorted(Path("/kaggle/input").rglob("pusht_videosaur_1_epoch_30_object.ckpt")):
    print("[OK] Found pretrained checkpoint:", hit)
for hit in sorted(Path("/kaggle/input").rglob("3_pixels.mp4")):
    if hit.parent.name == "videos" and hit.parent.parent.name == "pusht_expert_train":
        print("[OK] Found pusht_expert_train/videos with 3_pixels.mp4:", hit.parent)"""

    cell2_files = f"""# Cell 2: Materialize Week 3 project files into /kaggle/working/project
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
os.chmod(PROJECT_DIR / "scripts" / "kaggle_run_week3.sh", 0o755)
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

echo "[4/4] Staging cjepa-pusht-core & merging Week 1 paired eval videos into ${CACHE_DIR}..."
CORE_CKPT=$(find /kaggle/input -path "*cjepa-pusht-core*" -name "pusht_videosaur_1_epoch_30_object.ckpt" -print -quit 2>/dev/null || true)
if [ -z "${CORE_CKPT}" ]; then
    CORE_CKPT=$(find /kaggle/input -name "pusht_videosaur_1_epoch_30_object.ckpt" -print -quit 2>/dev/null || true)
fi

if [ -L "${CACHE_DIR}/pusht_expert_train" ]; then
    rm -f "${CACHE_DIR}/pusht_expert_train"
fi
mkdir -p "${CACHE_DIR}/pusht_expert_train/videos"

if [ -n "${CORE_CKPT}" ]; then
    KAGGLE_CORE_DIR=$(dirname "${CORE_CKPT}")
    for fname in pusht_videosaur_1_epoch_30_object.ckpt pusht_videosaur_model.ckpt pusht_expert_action_meta.pkl pusht_expert_proprio_meta.pkl pusht_expert_state_meta.pkl pusht_expert_val; do
        if [ ! -e "${CACHE_DIR}/${fname}" ] && [ -e "${KAGGLE_CORE_DIR}/${fname}" ]; then
            ln -s "${KAGGLE_CORE_DIR}/${fname}" "${CACHE_DIR}/${fname}"
        fi
    done
    if [ -d "${KAGGLE_CORE_DIR}/pusht_expert_train" ]; then
        for entry in "${KAGGLE_CORE_DIR}/pusht_expert_train"/*; do
            [ -e "${entry}" ] || continue
            bname=$(basename "${entry}")
            if [ "${bname}" != "videos" ] && [ ! -e "${CACHE_DIR}/pusht_expert_train/${bname}" ]; then
                ln -s "${entry}" "${CACHE_DIR}/pusht_expert_train/${bname}"
            fi
        done
        if [ -d "${KAGGLE_CORE_DIR}/pusht_expert_train/videos" ]; then
            while IFS= read -r -d '' mp4; do
                ln -sf "${mp4}" "${CACHE_DIR}/pusht_expert_train/videos/$(basename "${mp4}")"
            done < <(find -L "${KAGGLE_CORE_DIR}/pusht_expert_train/videos" -maxdepth 1 -name "*_pixels.mp4" -print0 2>/dev/null)
        fi
    fi
fi

while IFS= read -r vdir; do
    [ -d "${vdir}" ] || continue
    while IFS= read -r -d '' mp4; do
        ln -sf "${mp4}" "${CACHE_DIR}/pusht_expert_train/videos/$(basename "${mp4}")"
    done < <(find -L "${vdir}" -maxdepth 1 -name "*_pixels.mp4" -print0 2>/dev/null)
done < <(find /kaggle/input -path "*/pusht_expert_train/videos" 2>/dev/null || true)

CACHE_DIR="${CACHE_DIR}" python3 - <<'PY'
import json
import os
import subprocess
import zipfile
from pathlib import Path

cache_dir = Path(os.environ["CACHE_DIR"])
vid_dir = cache_dir / "pusht_expert_train" / "videos"
vid_dir.mkdir(parents=True, exist_ok=True)

week1_jsons = sorted(Path("/kaggle/working/project/results/week1").glob("cjepa_cem_pusht_l2_s*.json"))
if not week1_jsons:
    raise SystemExit("[ERROR] No Week 1 paired eval JSONs found in /kaggle/working/project/results/week1")

required_eps = sorted({
    int(ep)
    for p in week1_jsons
    for ep in json.loads(p.read_text(encoding="utf-8"))["episodes_idx"]
})

def find_missing() -> list[int]:
    miss = []
    for ep in required_eps:
        vp = vid_dir / f"{ep}_pixels.mp4"
        if not vp.exists() or vp.stat().st_size <= 0:
            miss.append(ep)
    return miss

missing = find_missing()
if missing:
    print(f"[WARN] Missing {len(missing)}/{len(required_eps)} paired videos ({missing[:10]}). Attempting gdown fallback...")
    dl_dir = Path("/tmp/gdrive_pusht")
    dl_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "gdown",
            "--folder",
            "https://drive.google.com/drive/folders/19ST8nfhZ4rMxrTfh2kgBErCcS5Kk1o-D",
            "-O",
            str(dl_dir),
            "--remaining-ok",
        ],
        check=False,
    )
    for zpath in sorted(dl_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(dl_dir)
        except Exception as exc:
            print(f"[WARN] Failed extracting {zpath}: {exc}")
    for mp4 in sorted(dl_dir.rglob("*_pixels.mp4")):
        if mp4.stat().st_size > 0:
            dst = vid_dir / mp4.name
            if dst.is_symlink() or not dst.exists() or dst.stat().st_size <= 0:
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                os.symlink(mp4, dst)
    missing = find_missing()

if missing:
    raise SystemExit(
        f"[ERROR] Still missing {len(missing)}/{len(required_eps)} Week 1 paired eval videos: {missing}"
    )

total_vids = sum(1 for p in vid_dir.glob("*_pixels.mp4") if p.exists() and p.stat().st_size > 0)
print(f"Total merged videos in {vid_dir}: {total_vids}")
print(f"[OK] Verified all {len(required_eps)}/{len(required_eps)} Week 1 paired eval videos exist")
PY

ls -lh "${CACHE_DIR}" "${CACHE_DIR}/pusht_expert_train" """

    cell4_smoke = """%%bash
# Cell 4: Run Unit Tests + Smoke Run (500->600 auto-resume + 4-ep paired eval + CLI eval hook)
set -euo pipefail

MODE=smoke \
PROJECT_DIR=/kaggle/working/project \
OUT_DIR=/kaggle/working/results/week3 \
CKPT_DIR=/kaggle/working/checkpoints/week3 \
CACHE_DIR=/kaggle/working/swm_cache \
bash /kaggle/working/project/scripts/kaggle_run_week3.sh"""

    cell5_gate = """%%bash
# Cell 5: Run Gate W3 (Seed 0, 100k steps: PushT_AC is_dist+imag vs is_dist offline + 50-ep paired eval)
set -euo pipefail

MODE=gate_w3 \
SEED=0 \
TOTAL_STEPS=100000 \
PARALLEL_2GPU=1 \
PROJECT_DIR=/kaggle/working/project \
OUT_DIR=/kaggle/working/results/week3 \
CKPT_DIR=/kaggle/working/checkpoints/week3 \
CACHE_DIR=/kaggle/working/swm_cache \
bash /kaggle/working/project/scripts/kaggle_run_week3.sh

mkdir -p /kaggle/working/week3_outputs/checkpoints
cp /kaggle/working/results/week3/* /kaggle/working/week3_outputs/
for rdir in /kaggle/working/checkpoints/week3/cjepa_ac_pusht_isdist_*; do
    if [ -f "${rdir}/best.pt" ]; then
        rname=$(basename "${rdir}")
        mkdir -p "/kaggle/working/week3_outputs/checkpoints/${rname}"
        cp "${rdir}/best.pt" "/kaggle/working/week3_outputs/checkpoints/${rname}/best.pt"
    fi
done
ls -lh /kaggle/working/week3_outputs/"""

    cell6_compare = """# Cell 6: Print Gate W3 Paired Comparison vs Week 1 PushT_CEM (Seed 0, 50 episodes)
import json
from pathlib import Path

files = [
    ("PushT_CEM (Week 1)", Path("/kaggle/working/project/results/week1/cjepa_cem_pusht_l2_s0.json")),
    ("PushT_AC (is_dist + imag)", Path("/kaggle/working/week3_outputs/cjepa_ac_pusht_isdist_s0.json")),
    ("PushT_AC (is_dist offline)", Path("/kaggle/working/week3_outputs/cjepa_ac_pusht_isdist_offline_s0.json")),
]

print(f"{'Method':<30} | {'SR(%)':>7} | {'CovFin':>7} | {'CovMax':>7} | {'StepSolv':>8} | {'StepCap':>8} | {'ms/step':>9} | {'EnvRet':>9} | {'LatRet':>9}")
print("-" * 118)
for label, p in files:
    if not p.is_file():
        print(f"{label:<30} | MISSING ({p})")
        continue
    d = json.loads(p.read_text())
    sr = d["success_rate"]
    cf = d["coverage_pct"]["final_mean"]
    cm = d["coverage_pct"]["max_mean"]
    ss = d["steps_to_success"]["mean_solved"]
    ss_s = f"{ss:.2f}" if ss is not None else "N/A"
    sc = d["steps_to_success"]["mean_all_capped"]
    ms = d["inference_time_ms"]["per_env_step_ms"]
    er = d["returned_reward_history"]["env_return_mean"]
    lr = d["returned_reward_history"].get("latent_return_mean")
    lr_s = f"{lr:.2f}" if lr is not None else "N/A"
    print(f"{label:<30} | {sr:7.2f} | {cf:7.2f} | {cm:7.2f} | {ss_s:>8} | {sc:8.2f} | {ms:9.3f} | {er:9.2f} | {lr_s:>9}")"""

    return {
        "cells": [
            _md_cell("g23-w3-intro", cell0_md),
            _code_cell("g23-w3-hw", cell1_hw),
            _code_cell("g23-w3-files", cell2_files),
            _code_cell("g23-w3-setup", cell3_setup),
            _code_cell("g23-w3-smoke", cell4_smoke),
            _code_cell("g23-w3-gate", cell5_gate),
            _code_cell("g23-w3-compare", cell6_compare),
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
        "id": "ikenote/cjepa-g23-week-3",
        "title": "CJEPA G23 Week 3",
        "code_file": "cjepa-g23-week-3.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["ikenote/cjepa-pusht-core"],
        "competition_sources": [],
        "kernel_sources": ["ikenote/cjepa-g23-stage-slots", "ikenote/cjepa-g23-week-1"],
        "model_sources": [],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Built {NOTEBOOK_PATH} and {METADATA_PATH}")


if __name__ == "__main__":
    main()
