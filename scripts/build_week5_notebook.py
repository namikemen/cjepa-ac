#!/usr/bin/env python3
"""Build self-contained Kaggle 2xT4 notebook for Group G23 Week 5 Deep Diagnostics."""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "scripts" / "kaggle_kernel_week5"
NOTEBOOK_PATH = OUT_DIR / "cjepa-g23-week-5-diagnostics.ipynb"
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
    "analysis/__init__.py",
    "analysis/summarize_eval.py",
    "analysis/week5_analysis.py",
    "analysis/plot_week5_figures.py",
    "analysis/summarize_exec_steps.py",
    "diagnostics/audit_cjepa_ckpt.py",
    "diagnostics/eval_harness.py",
    "diagnostics/record_pusht_rollout.py",
    "diagnostics/diagnose_week5_rollouts.py",
    "scripts/eval_pusht_unified.py",
    "scripts/kaggle_run_week5.sh",
    "tests/test_eval_harness.py",
    "tests/test_summarize_eval.py",
    "tests/test_week2_latent_reward_and_buffer.py",
    "tests/test_week3_pusht_ac.py",
    "tests/test_week5_analysis.py",
    "results/week1/cjepa_cem_pusht_l2_s0.json",
    "results/week1/cjepa_cem_pusht_l2_s1.json",
    "results/week1/cjepa_cem_pusht_l2_s2.json",
    "results/week1/cjepa_cem_pusht_l2_s3.json",
    "results/week1/cjepa_cem_pusht_l2_s4.json",
    "results/week3/cjepa_ac_pusht_isdist_s0.json",
    "results/week3/cjepa_ac_pusht_isdist_s0_train_history.json",
    "results/week3/cjepa_ac_pusht_isdist_offline_s0.json",
    "results/week3/cjepa_ac_pusht_isdist_offline_s0_train_history.json",
    "results/week4/cjepa_ac_pusht_isdist_s1.json",
    "results/week4/cjepa_ac_pusht_isdist_s1_train_history.json",
    "results/week4/cjepa_ac_pusht_isdist_s2.json",
    "results/week4/cjepa_ac_pusht_isdist_s2_train_history.json",
    "results/week4/cjepa_ac_pusht_isdist_s3.json",
    "results/week4/cjepa_ac_pusht_isdist_s3_train_history.json",
    "results/week4/cjepa_ac_pusht_isdist_s4.json",
    "results/week4/cjepa_ac_pusht_isdist_s4_train_history.json",
    "results/week4/cjepa_ac_pusht_uniform_s0.json",
    "results/week4/cjepa_ac_pusht_uniform_s0_train_history.json",
    "results/week4/cjepa_ac_pusht_uniform_s1.json",
    "results/week4/cjepa_ac_pusht_uniform_s1_train_history.json",
    "results/week4/cjepa_ac_pusht_uniform_s2.json",
    "results/week4/cjepa_ac_pusht_uniform_s2_train_history.json",
    "results/week4/cjepa_ac_pusht_uniform_s3.json",
    "results/week4/cjepa_ac_pusht_uniform_s3_train_history.json",
    "results/week4/cjepa_ac_pusht_uniform_s4.json",
    "results/week4/cjepa_ac_pusht_uniform_s4_train_history.json",
    "results/week4/cjepa_ac_pusht_isdist_offline_s1.json",
    "results/week4/cjepa_ac_pusht_isdist_offline_s1_train_history.json",
    "results/week4/cjepa_ac_pusht_isdist_offline_s2.json",
    "results/week4/cjepa_ac_pusht_isdist_offline_s2_train_history.json",
    "results/week4/cjepa_ac_pusht_uniform_offline_s0.json",
    "results/week4/cjepa_ac_pusht_uniform_offline_s0_train_history.json",
    "results/week4/cjepa_ac_pusht_uniform_offline_s1.json",
    "results/week4/cjepa_ac_pusht_uniform_offline_s1_train_history.json",
    "results/week4/cjepa_ac_pusht_uniform_offline_s2.json",
    "results/week5/week5_master_stats.json",
    "results/week5/week5_failure_candidates.json",
    "results/week5/week5_master_report.md",
]

SETUP_BASH = """%%bash
# Cell 3: Install system deps, clone cjepa, install pinned third-party repos & merge Week 1 paired videos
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
pip install -q gdown huggingface_hub \\
    einops av accelerate tensorboard tensorboardX wget \\
    pygame pymunk shapely hydra-core loguru tabulate \\
    lightning torchmetrics datasets nevergrad timm \\
    requests-cache prettytable submitit zstandard typer \\
    hydra-submitit-launcher richuru rich filelock scipy matplotlib pillow \\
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
    raise SystemExit(f"[ERROR] Still missing {len(missing)}/{len(required_eps)} Week 1 paired eval videos: {missing}")

total_vids = sum(1 for p in vid_dir.glob("*_pixels.mp4") if p.exists() and p.stat().st_size > 0)
print(f"Total merged videos in {vid_dir}: {total_vids}")
print(f"[OK] Verified all {len(required_eps)}/{len(required_eps)} Week 1 paired eval videos exist")
PY

ls -lh "${CACHE_DIR}" "${CACHE_DIR}/pusht_expert_train"
"""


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
    keep_paths = [p for p in EMBED_PATHS if not p.endswith("_train_history.json")]
    raw_files = {
        rel_path: (PROJECT_ROOT / rel_path).read_bytes().decode("utf-8")
        for rel_path in keep_paths
    }
    compressed_b64 = base64.b64encode(
        zlib.compress(json.dumps(raw_files).encode("utf-8"), level=9)
    ).decode("ascii")

    cell0_md = """# Group G23 — Week 5 Deep GPU Diagnostics & Control Frequency Ablation

This notebook automatically runs the full Week 5 deep diagnostics on Kaggle **2x Tesla T4 (no DDP)**:
1. Verify all **10 `best.pt` checkpoints** (`isdist s0..s4`, `uniform s0..s4`), `val/slots.npy`, and `48/48` paired eval videos.
2. Run `diagnostics/diagnose_week5_rollouts.py --mode all`:
   - `temporal_ws`: temporal $w_s(t)$ traces + VideoSAUR slot masks (`fig6_temporal_ws_masks`).
   - `compare_rollouts`: synchronized 3-way comparison `CEM` vs `AC r_IS` vs `AC uniform` (`fig7` + four 4-panel `.gif/.mp4` videos).
   - `imag_audit`: C-JEPA imagination rollout error audit across $h=1..5$ on 21 `val` episodes (`fig8_imagination_error_and_ws_shift`).
   - `latency`: CUDA-synced component-level latency micro-benchmark on Tesla T4.
3. Run closed-loop control frequency ablation **`exec_steps ∈ {2, 5}`** across 5 seeds x 2 rewards (parallel 2xT4).
4. Export all tables & 9 publication figures `fig1..fig9` (300 DPI `.png` + `.pdf`) to `/kaggle/working/week5_outputs/`."""

    cell1_hw = """# Cell 1: Hardware/GPU & 5-source input mount verification (fail-fast)
import glob, os, subprocess, torch
from pathlib import Path

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
if torch.cuda.is_available():
    for idx in range(torch.cuda.device_count()):
        print(f"  GPU {idx}: {torch.cuda.get_device_name(idx)}")
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)

# Verify all 10 H=3 best.pt checkpoints exist across attached kernel inputs
required_runs = [f"cjepa_ac_pusht_isdist_s{s}" for s in range(5)] + [f"cjepa_ac_pusht_uniform_s{s}" for s in range(5)]
found_ckpts = {}
for rname in required_runs:
    hits = sorted(glob.glob(f"/kaggle/input/**/{rname}/best.pt", recursive=True))
    assert hits, f"Missing best.pt for {rname} under /kaggle/input!"
    found_ckpts[rname] = hits[0]
print(f"[OK] Verified all {len(found_ckpts)}/10 H=3 best.pt checkpoints:")
for k, v in sorted(found_ckpts.items()):
    print(f"  {k} -> {v}")

slots_hits = [p for p in Path("/kaggle/input").rglob("manifest.json") if (p.parent / "val" / "slots.npy").exists()]
assert slots_hits, "Missing staged val/slots.npy under /kaggle/input!"
print(f"[OK] Found staged slots dir: {slots_hits[0].parent}")

core_hits = list(Path("/kaggle/input").rglob("pusht_videosaur_1_epoch_30_object.ckpt"))
assert core_hits, "Missing pusht_videosaur_1_epoch_30_object.ckpt under /kaggle/input!"
print(f"[OK] Found core checkpoint dir: {core_hits[0].parent}")"""

    cell2_unpack = f"""# Cell 2: Unpack compressed Group G23 code, tests, & Week 1-5 results (+ train histories from /kaggle/input)
import base64, glob, json, shutil, zlib
from pathlib import Path

PROJECT_DIR = Path("/kaggle/working/project")
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
BUNDLE_B64 = {json.dumps(compressed_b64)}
RAW_FILES = json.loads(zlib.decompress(base64.b64decode(BUNDLE_B64)).decode("utf-8"))

for rel_path, content in RAW_FILES.items():
    target = PROJECT_DIR / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

# Restore *_train_history.json from attached Week 3 & Week 4 kernel outputs (so full end-to-end tests pass)
for hit in sorted(glob.glob("/kaggle/input/**/*_train_history.json", recursive=True)):
    src = Path(hit)
    if src.name in ("cjepa_ac_pusht_isdist_s0_train_history.json", "cjepa_ac_pusht_isdist_offline_s0_train_history.json"):
        dst = PROJECT_DIR / "results/week3" / src.name
    else:
        dst = PROJECT_DIR / "results/week4" / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)

(PROJECT_DIR / "diagnostics" / "__init__.py").write_text("", encoding="utf-8")
(PROJECT_DIR / "scripts" / "kaggle_run_week5.sh").chmod(0o755)
print(f"[OK] Unpacked {{len(RAW_FILES)}} embedded files into {{PROJECT_DIR}}")"""

    cell4_run = """%%bash
# Cell 4: Run Week 5 tests, GPU deep diagnostics, exec_steps ablation, & figure generation
set -euo pipefail

PROJECT_DIR=/kaggle/working/project \
OUT_DIR=/kaggle/working/results/week5 \
STAGE_DIR=/kaggle/working/week5_outputs \
CACHE_DIR=/kaggle/working/swm_cache \
PARALLEL_2GPU=1 \
EVAL_EPISODES=50 \
NUM_ENVS=4 \
bash /kaggle/working/project/scripts/kaggle_run_week5.sh"""

    cell5_verify = """# Cell 5: Verify generated figures, videos, JSONs, & zero .pt files in stage dir
import json
from pathlib import Path
from IPython.display import Image, display

stage = Path("/kaggle/working/week5_outputs")
pt_files = list(stage.rglob("*.pt"))
assert not pt_files, f"Unexpected .pt files in stage dir: {pt_files}"

for req in (
    "temporal_ws_traces.json",
    "rollout_trajectories_detail.json",
    "imagination_audit.json",
    "latency_breakdown.json",
    "exec_steps_ablation_summary.json",
    "exec_steps_ablation_table.md",
):
    assert (stage / req).is_file(), f"Missing staged file: {stage / req}"

print("=== Latency Breakdown ===")
print(json.dumps(json.loads((stage / "latency_breakdown.json").read_text()), indent=2))
print("\\n=== Exec Steps Ablation ===")
print((stage / "exec_steps_ablation_table.md").read_text())

figs = sorted((stage / "figures").glob("*.png"))
vids = sorted((stage / "videos").glob("*.gif"))
print(f"[OK] Staged {len(figs)} PNG figures and {len(vids)} comparison GIFs.")
for f in figs:
    print(" -", f.name)
    display(Image(filename=str(f)))"""

    return {
        "cells": [
            _md_cell("g23-w5-intro", cell0_md),
            _code_cell("g23-w5-hw", cell1_hw),
            _code_cell("g23-w5-unpack", cell2_unpack),
            _code_cell("g23-w5-setup", SETUP_BASH),
            _code_cell("g23-w5-run", cell4_run),
            _code_cell("g23-w5-verify", cell5_verify),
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
    nb_payload = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(nb_payload, indent=1) + "\n", encoding="utf-8")

    metadata = {
        "id": "ikenote/cjepa-g23-week-5-diagnostics",
        "title": "CJEPA G23 Week 5 Diagnostics",
        "code_file": "cjepa-g23-week-5-diagnostics.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["ikenote/cjepa-pusht-core"],
        "competition_sources": [],
        "kernel_sources": [
            "ikenote/cjepa-g23-stage-slots",
            "ikenote/cjepa-g23-week-1",
            "ikenote/cjepa-g23-week-3",
            "ikenote/cjepa-g23-week-4-core",
            "ikenote/cjepa-g23-week-4-ablations",
        ],
        "model_sources": [],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Built {NOTEBOOK_PATH} ({NOTEBOOK_PATH.stat().st_size / 1e6:.2f} MB) and {METADATA_PATH}")


if __name__ == "__main__":
    main()
