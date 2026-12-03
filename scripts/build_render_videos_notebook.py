#!/usr/bin/env python3
"""Build self-contained Kaggle CPU-only notebook to render PushT_AC (& optional PushT_CEM) videos."""

from __future__ import annotations

import base64
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "scripts" / "kaggle_kernel_render_videos"
NOTEBOOK_PATH = OUT_DIR / "cjepa-g23-render-videos.ipynb"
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
    "diagnostics/record_pusht_rollout.py",
    "scripts/eval_pusht_unified.py",
    "results/week1/cjepa_cem_pusht_l2_s0.json",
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

    cell0_md = """# Group G23 — Render Push-T Rollout Videos (`PushT_AC` vs. `PushT_CEM`, CPU-Only)

Notebook chạy **CPU-only** (không tốn GPU quota) để quay và hiển thị video `.gif` / `.mp4` cách agent giải bài toán Push-T:
1. Gắn `ikenote/cjepa-pusht-core` + `ikenote/cjepa-g23-week-1` (paired videos) + `ikenote/cjepa-g23-week-3` (`PushT_AC` `best.pt`).
2. Render **`PushT_AC`** trên các episode ghép cặp từ Week 1 (mặc định 3 episodes: `0 1 2`).
3. Tùy chọn render thêm **`PushT_CEM`** trên cùng episode để đối chiếu trực tiếp (`RENDER_CEM=True`).
4. Hiển thị trực tiếp các `.gif` ngay dưới cell cuối cùng và lưu file vào `/kaggle/working/videos/`."""

    cell1_unpack = f"""import base64
import json
from pathlib import Path

WORK_ROOT = Path("/tmp/project")
WORK_ROOT.mkdir(parents=True, exist_ok=True)

EMBEDDED_FILES = json.loads({json.dumps(encoded_json)})

for rel_path, b64_str in EMBEDDED_FILES.items():
    target = WORK_ROOT / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(base64.b64decode(b64_str))

(WORK_ROOT / "diagnostics" / "__init__.py").write_text("", encoding="utf-8")
print(f"Unpacked {{len(EMBEDDED_FILES)}} files to {{WORK_ROOT}}")"""

    cell2_setup = """%%bash
set -euo pipefail
export SDL_VIDEODRIVER=dummy

WORK_DIR="/tmp"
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
if [ -z "${CORE_CKPT}" ]; then
    echo "ERROR: Could not find pusht_videosaur_1_epoch_30_object.ckpt under /kaggle/input"
    exit 1
fi

if [ -L "${CACHE_DIR}/pusht_expert_train" ]; then
    rm -f "${CACHE_DIR}/pusht_expert_train"
fi
mkdir -p "${CACHE_DIR}/pusht_expert_train/videos"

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

while IFS= read -r vdir; do
    [ -d "${vdir}" ] || continue
    while IFS= read -r -d '' mp4; do
        ln -sf "${mp4}" "${CACHE_DIR}/pusht_expert_train/videos/$(basename "${mp4}")"
    done < <(find -L "${vdir}" -maxdepth 1 -name "*_pixels.mp4" -print0 2>/dev/null)
done < <(find /kaggle/input -path "*/pusht_expert_train/videos" 2>/dev/null || true)

echo "Available .mp4 videos in cache:" $(ls -1 "${CACHE_DIR}/pusht_expert_train/videos/"*_pixels.mp4 2>/dev/null | wc -l)
"""

    cell3_render = """import glob
import subprocess
from pathlib import Path

WORK_ROOT = Path("/tmp/project")
CACHE_DIR = Path("/tmp/swm_cache")
CJEPA_DIR = Path("/tmp/cjepa")
VIDEO_DIR = Path("/kaggle/working/videos")
PAIRED_JSON = WORK_ROOT / "results/week1/cjepa_cem_pusht_l2_s0.json"

# Tìm checkpoint PushT_AC best.pt từ ikenote/cjepa-g23-week-3 (ưu tiên is_dist + imag H=3)
candidates = sorted(glob.glob("/kaggle/input/**/cjepa_ac_pusht_isdist_s0/best.pt", recursive=True))
if not candidates:
    candidates = sorted(glob.glob("/kaggle/input/**/best.pt", recursive=True))
assert candidates, "Không tìm thấy checkpoint best.pt trong /kaggle/input! Hãy kiểm tra đã gắn kernel ikenote/cjepa-g23-week-3."

AC_CKPT = candidates[0]
print("Using PushT_AC checkpoint:", AC_CKPT)

# Các vị trí episode trong paired eval muốn quay (0, 1, 2 = 3 episode đầu tiên)
EPISODE_POSITIONS = ["0", "1", "2"]
FPS = "6"

# 1) Render PushT_AC (nhanh trên CPU: vài phút cho 3 episodes)
cmd_ac = [
    "python", str(WORK_ROOT / "diagnostics/record_pusht_rollout.py"),
    "--method", "ac",
    "--ac-checkpoint", AC_CKPT,
    "--paired-eval-json", str(PAIRED_JSON),
    "--episode-positions", *EPISODE_POSITIONS,
    "--cache-dir", str(CACHE_DIR),
    "--repo-dir", str(CJEPA_DIR),
    "--device", "cpu",
    "--output-dir", str(VIDEO_DIR / "ac"),
    "--run-name", "pusht_ac_isdist_s0",
    "--format", "both",
    "--fps", FPS,
]
print("Running PushT_AC rollout...")
subprocess.run(cmd_ac, check=True)

# 2) Tùy chọn: bật True nếu muốn quay thêm PushT_CEM trên CPU để so sánh (chậm hơn, ~5-10 phút/ep)
RENDER_CEM = False
if RENDER_CEM:
    cmd_cem = [
        "python", str(WORK_ROOT / "diagnostics/record_pusht_rollout.py"),
        "--method", "cem",
        "--paired-eval-json", str(PAIRED_JSON),
        "--episode-positions", EPISODE_POSITIONS[0],
        "--cache-dir", str(CACHE_DIR),
        "--repo-dir", str(CJEPA_DIR),
        "--device", "cpu",
        "--output-dir", str(VIDEO_DIR / "cem"),
        "--run-name", "pusht_cem_l2_s0",
        "--format", "both",
        "--fps", FPS,
    ]
    print("Running PushT_CEM rollout...")
    subprocess.run(cmd_cem, check=True)
"""

    cell4_display = """from pathlib import Path
from IPython.display import Image, display

VIDEO_DIR = Path("/kaggle/working/videos")
gifs = sorted(VIDEO_DIR.rglob("*.gif"))
print(f"Found {len(gifs)} rendered GIF(s):")
for g in gifs:
    print(" -", g)
    display(Image(filename=str(g)))
"""

    return {
        "cells": [
            _md_cell("cell-0", cell0_md),
            _code_cell("cell-1", cell1_unpack),
            _code_cell("cell-2", cell2_setup),
            _code_cell("cell-3", cell3_render),
            _code_cell("cell-4", cell4_display),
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
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    metadata = {
        "id": "ikenote/cjepa-g23-render-pusht-videos",
        "title": "CJEPA G23 Render PushT Videos",
        "code_file": "cjepa-g23-render-videos.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["ikenote/cjepa-pusht-core"],
        "competition_sources": [],
        "kernel_sources": [
            "ikenote/cjepa-g23-week-1",
            "ikenote/cjepa-g23-week-3",
        ],
        "model_sources": [],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Built {NOTEBOOK_PATH} and {METADATA_PATH}")


if __name__ == "__main__":
    main()
