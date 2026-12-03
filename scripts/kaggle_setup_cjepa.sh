#!/usr/bin/env bash
# ==============================================================================
# Kaggle 2xT4 One-Click Setup for Causal-JEPA (Pretrained Push-T Evaluation)
# Repo: https://github.com/galilai-group/cjepa (arXiv:2602.11389)
# Usage:
#   bash scripts/kaggle_setup_cjepa.sh
# Optional env vars:
#   WORK_DIR=/kaggle/working
#   CACHE_DIR=/kaggle/working/swm_cache
#   MASKED_SLOTS=1            # 0, 1 (best*), or 2
#   DOWNLOAD_DATASET=1        # 1 to download pusht_expert_train from GDrive
# ==============================================================================
set -euo pipefail

WORK_DIR="${WORK_DIR:-/kaggle/working}"
REPO_DIR="${REPO_DIR:-${WORK_DIR}/cjepa}"
CACHE_DIR="${CACHE_DIR:-${WORK_DIR}/swm_cache}"
MASKED_SLOTS="${MASKED_SLOTS:-1}"
DOWNLOAD_DATASET="${DOWNLOAD_DATASET:-1}"

echo "=========================================="
echo "[1/6] Checking hardware & environment"
echo "=========================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python3 --version
mkdir -p "${WORK_DIR}" "${CACHE_DIR}"

echo "=========================================="
echo "[2/6] Installing system deps (swig, ffmpeg)"
echo "=========================================="
if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y -qq swig ffmpeg unzip >/dev/null
fi

echo "=========================================="
echo "[3/6] Cloning galilai-group/cjepa"
echo "=========================================="
if [ ! -d "${REPO_DIR}/.git" ]; then
    git clone https://github.com/galilai-group/cjepa.git "${REPO_DIR}"
else
    echo "Repo already exists at ${REPO_DIR}, skipping clone."
fi
# Restore legacy custom_models/ module path required to unpickle pretrained _object.ckpt from HuggingFace
if [ ! -d "${REPO_DIR}/custom_models" ]; then
    git -C "${REPO_DIR}" checkout a07c8ab8255f5a2f373585d9aaad86251ed3586c -- custom_models
fi
cd "${REPO_DIR}"

echo "=========================================="
echo "[4/6] Installing Python deps & pinned third-party repos"
echo "=========================================="
pip install -q --upgrade pip setuptools wheel setuptools-scm
pip install -q gdown huggingface_hub \
    einops av accelerate tensorboard tensorboardX wget \
    pygame pymunk shapely hydra-core loguru tabulate \
    lightning torchmetrics datasets nevergrad timm \
    requests-cache prettytable submitit zstandard typer \
    hydra-submitit-launcher richuru rich filelock \
    "transformers==4.49.0" "gymnasium>=0.29" minigrid

for pkg in seaborn webdataset hickle pycocotools minari ogbench torchcodec; do
    pip install -q "$pkg" || echo "[WARN] Optional package '$pkg' skipped"
done

mkdir -p "${REPO_DIR}/src/third_party"
cd "${REPO_DIR}/src/third_party"

# --- 4a. stable-pretraining @ 92b5841 ---
if [ ! -d "stable-pretraining" ]; then
    echo "Downloading stable-pretraining @ 92b5841..."
    wget -q -O spt.zip "https://github.com/galilai-group/stable-pretraining/archive/92b584174e48a43644ac747a85db8e5599043a1d.zip"
    unzip -q spt.zip
    mv stable-pretraining-92b584174e48a43644ac747a85db8e5599043a1d stable-pretraining
    rm -f spt.zip
fi
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 pip install --no-deps --no-build-isolation -e "${REPO_DIR}/src/third_party/stable-pretraining"

# --- 4b. stable-worldmodel @ 221ac82 ---
if [ ! -d "stable-worldmodel" ]; then
    echo "Downloading stable-worldmodel @ 221ac82..."
    wget -q -O swm.zip "https://github.com/galilai-group/stable-worldmodel/archive/221ac820a1adea75bed99df45ab592bb5f42306c.zip"
    unzip -q swm.zip
    mv stable-worldmodel-221ac820a1adea75bed99df45ab592bb5f42306c stable-worldmodel
    rm -f swm.zip
fi
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 pip install --no-deps --no-build-isolation -e "${REPO_DIR}/src/third_party/stable-worldmodel"

# --- 4c. nerv @ v0.1.0 + Lightning 2.x patch (use .pth for Python 3.13 compatibility) ---
if [ ! -d "nerv" ]; then
    echo "Downloading nerv @ v0.1.0..."
    wget -q -O nerv.zip "https://github.com/Wuziyi616/nerv/archive/refs/tags/v0.1.0.zip"
    unzip -q nerv.zip
    mv nerv-0.1.0 nerv
    rm -f nerv.zip
fi
if [ -f "${REPO_DIR}/src/custom_codes/misc.py" ]; then
    cp "${REPO_DIR}/src/custom_codes/misc.py" "${REPO_DIR}/src/third_party/nerv/nerv/utils/misc.py"
fi
python3 -c "import site; open(site.getsitepackages()[0] + '/cjepa_third_party.pth', 'w').write('${REPO_DIR}/src/third_party\n${REPO_DIR}/src/third_party/nerv\n')"

cd "${REPO_DIR}"

echo "=========================================="
echo "[5/6] Staging pretrained Push-T C-JEPA checkpoints (Kaggle Dataset or HuggingFace)"
echo "=========================================="
CKPT_NAME="pusht_videosaur_${MASKED_SLOTS}_epoch_30_object.ckpt"
CKPT_URL="https://huggingface.co/HazelNam/CJEPA/resolve/main/cjepa-ckpts/${CKPT_NAME}"
CKPT_PATH="${CACHE_DIR}/${CKPT_NAME}"
KAGGLE_CORE_DIR="${KAGGLE_CORE_DIR:-/kaggle/input/cjepa-pusht-core}"

if [ -d "${KAGGLE_CORE_DIR}" ]; then
    echo "Found Kaggle Dataset at ${KAGGLE_CORE_DIR}, symlinking available core files..."
    for fname in \
        "${CKPT_NAME}" \
        "pusht_videosaur_model.ckpt" \
        "pusht_expert_action_meta.pkl" \
        "pusht_expert_proprio_meta.pkl" \
        "pusht_expert_state_meta.pkl"; do
        if [ ! -e "${CACHE_DIR}/${fname}" ] && [ -e "${KAGGLE_CORE_DIR}/${fname}" ]; then
            ln -s "${KAGGLE_CORE_DIR}/${fname}" "${CACHE_DIR}/${fname}"
        fi
    done
fi

if [ ! -e "${CKPT_PATH}" ]; then
    echo "Downloading ${CKPT_NAME} (~106 MB)..."
    wget -q --show-progress -O "${CKPT_PATH}" "${CKPT_URL}"
else
    echo "Checkpoint ready at ${CKPT_PATH}"
fi

echo "=========================================="
echo "[6/6] Preparing pusht_expert_train dataset"
echo "=========================================="
if [ -d "${CACHE_DIR}/pusht_expert_train" ]; then
    echo "pusht_expert_train already exists at ${CACHE_DIR}/pusht_expert_train"
elif [ -d "${KAGGLE_CORE_DIR}/pusht_expert_train" ]; then
    echo "Found Kaggle Dataset at ${KAGGLE_CORE_DIR}/pusht_expert_train, symlinking..."
    ln -s "${KAGGLE_CORE_DIR}/pusht_expert_train" "${CACHE_DIR}/pusht_expert_train"
    if [ ! -e "${CACHE_DIR}/pusht_expert_val" ] && [ -d "${KAGGLE_CORE_DIR}/pusht_expert_val" ]; then
        ln -s "${KAGGLE_CORE_DIR}/pusht_expert_val" "${CACHE_DIR}/pusht_expert_val"
    fi
elif [ -d "/kaggle/input/pusht-expert/pusht_expert_train" ]; then
    echo "Found Kaggle Dataset at /kaggle/input/pusht-expert/pusht_expert_train, symlinking..."
    ln -s /kaggle/input/pusht-expert/pusht_expert_train "${CACHE_DIR}/pusht_expert_train"
elif [ "${DOWNLOAD_DATASET}" = "1" ]; then
    echo "Downloading pusht_expert folder from Google Drive (authors' link)..."
    mkdir -p "${WORK_DIR}/gdrive_pusht"
    gdown --folder "https://drive.google.com/drive/folders/19ST8nfhZ4rMxrTfh2kgBErCcS5Kk1o-D" \
        -O "${WORK_DIR}/gdrive_pusht" --remaining-ok || {
        echo "[WARN] gdown hit Google Drive rate-limit or failed."
        echo "       Tip: Download manually from https://drive.google.com/drive/folders/19ST8nfhZ4rMxrTfh2kgBErCcS5Kk1o-D"
        echo "       and upload as a Kaggle Dataset attached to /kaggle/input/pusht-expert/."
    }
    # Auto-unzip any zip files if present
    for z in "${WORK_DIR}/gdrive_pusht"/*.zip; do
        [ -e "$z" ] || continue
        echo "Unzipping $z into ${CACHE_DIR}..."
        unzip -q -o "$z" -d "${CACHE_DIR}"
        rm -f "$z"
    done
    # Move unzipped folders if they landed directly inside gdrive_pusht
    for d in pusht_expert_train pusht_expert_val; do
        if [ -d "${WORK_DIR}/gdrive_pusht/${d}" ] && [ ! -d "${CACHE_DIR}/${d}" ]; then
            mv "${WORK_DIR}/gdrive_pusht/${d}" "${CACHE_DIR}/${d}"
        fi
    done
fi

# Build pusht_expert_smoke matching available .mp4 videos (handles gdown 50-file folder cap cleanly)
if [ -d "${CACHE_DIR}/pusht_expert_train/videos" ]; then
    CACHE_DIR="${CACHE_DIR}" python3 - <<'PY'
import os, glob, shutil, numpy as np, datasets
cache_dir = os.environ["CACHE_DIR"]
src_dir = os.path.join(cache_dir, "pusht_expert_train")
dst_dir = os.path.join(cache_dir, "pusht_expert_smoke")
vid_src = os.path.realpath(os.path.join(src_dir, "videos"))
avail_eps = sorted({
    int(os.path.basename(p).split("_")[0])
    for p in glob.glob(os.path.join(vid_src, "*_pixels.mp4"))
})[:64]
if len(avail_eps) >= 4:
    ds = datasets.load_from_disk(src_dir)
    ep_col = np.asarray(ds["episode_idx"][:])
    ep_vals, ep_counts = np.unique(ep_col, return_counts=True)
    long_eps = set(ep_vals[ep_counts > 26].tolist())
    avail_eps = [e for e in avail_eps if e in long_eps]
    keep_idx = np.nonzero(np.isin(ep_col, avail_eps))[0].tolist()
    if len(avail_eps) >= 4:
        if os.path.exists(dst_dir):
            shutil.rmtree(dst_dir)
        ds.select(keep_idx).save_to_disk(dst_dir)
        os.symlink(vid_src, os.path.join(dst_dir, "videos"))
        print(f"[OK] Built pusht_expert_smoke: {len(avail_eps)} episodes, {len(keep_idx)} steps")
PY
fi

echo "=========================================="
echo "Setup complete! Summary:"
echo "  REPO_DIR  = ${REPO_DIR}"
echo "  CACHE_DIR = ${CACHE_DIR}"
echo "  CKPT_PATH = ${CKPT_PATH}"
ls -lh "${CACHE_DIR}"
echo "=========================================="
