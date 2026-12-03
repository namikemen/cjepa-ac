#!/usr/bin/env python3
"""Build self-contained Kaggle GPU notebooks for Group G23 Week 4 (Core + Ablations)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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
    "scripts/kaggle_run_week4.sh",
    "tests/test_eval_harness.py",
    "tests/test_summarize_eval.py",
    "tests/test_week2_latent_reward_and_buffer.py",
    "tests/test_week3_pusht_ac.py",
    "results/week1/cjepa_cem_pusht_l2_s0.json",
    "results/week1/cjepa_cem_pusht_l2_s1.json",
    "results/week1/cjepa_cem_pusht_l2_s2.json",
    "results/week1/cjepa_cem_pusht_l2_s3.json",
    "results/week1/cjepa_cem_pusht_l2_s4.json",
    "results/week3/cjepa_ac_pusht_isdist_s0.json",
    "results/week3/cjepa_ac_pusht_isdist_offline_s0.json",
]

SHARED_SETUP_BASH = """%%bash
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


def _build_encoded_json() -> str:
    encoded_files = {
        rel_path: base64.b64encode((PROJECT_ROOT / rel_path).read_bytes()).decode("ascii")
        for rel_path in EMBED_PATHS
    }
    return json.dumps(encoded_files, indent=2)


def _shared_cells(prefix: str, intro_md: str, encoded_json: str) -> list[dict]:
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

    cell2_files = f"""# Cell 2: Materialize Week 4 project files into /kaggle/working/project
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
os.chmod(PROJECT_DIR / "scripts" / "kaggle_run_week4.sh", 0o755)
print(f"[OK] Materialized {{len(EMBEDDED_FILES)}} files into {{PROJECT_DIR}}")"""

    cell4_tests = """%%bash
# Cell 4: Run full CUDA unit test suite before multi-seed training
set -euo pipefail
export SDL_VIDEODRIVER="dummy"
export PYTHONPATH="/kaggle/working/project:/kaggle/working/cjepa:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES=0 python3 -m unittest discover -s /kaggle/working/project/tests -v"""

    return [
        _md_cell(f"{prefix}-intro", intro_md),
        _code_cell(f"{prefix}-hw", cell1_hw),
        _code_cell(f"{prefix}-files", cell2_files),
        _code_cell(f"{prefix}-setup", SHARED_SETUP_BASH),
        _code_cell(f"{prefix}-tests", cell4_tests),
    ]


def _wrap_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _build_core_notebook(encoded_json: str) -> dict:
    intro_md = """# Group G23 — Week 4 Core: 5-Seed `PushT_AC (is_dist + imag H=3)` Paired Evaluation

Complete the **remaining 4 seeds (`s1..s4`)** for Core `PushT_AC (is_dist, H_imag=3)` with 50-episode paired evaluation against `results/week1/cjepa_cem_pusht_l2_s{0..4}.json`, then aggregate all **5 seeds (`s0` from Week 3 + `s1..s4`)** with `rliable`-style IQM + 95% bootstrap CI."""

    cell5_run = """%%bash
# Cell 5: Run Week 4 Core (seeds 1..4 in 2 waves across 2xT4, NO DDP)
set -euo pipefail

MODE=core \
TOTAL_STEPS=100000 \
FINAL_EVAL_EPISODES=50 \
PARALLEL_2GPU=1 \
PROJECT_DIR=/kaggle/working/project \
OUT_DIR=/kaggle/working/results/week4 \
CKPT_DIR=/kaggle/working/checkpoints/week4 \
STAGE_DIR=/kaggle/working/week4_core_outputs \
CACHE_DIR=/kaggle/working/swm_cache \
bash /kaggle/working/project/scripts/kaggle_run_week4.sh

ls -lh /kaggle/working/week4_core_outputs/"""

    cell6_summarize = """# Cell 6: Merge Seed 0 (Week 3) + Seeds 1..4 (Week 4) and summarize 5 seeds vs PushT_CEM
import json
import shutil
import subprocess
import sys
from pathlib import Path

stage_dir = Path("/kaggle/working/week4_core_outputs")
stage_dir.mkdir(parents=True, exist_ok=True)
agg_dir = Path("/tmp/agg_week4_core")
if agg_dir.exists():
    shutil.rmtree(agg_dir)
agg_dir.mkdir(parents=True)

s0_src = Path("/kaggle/working/project/results/week3/cjepa_ac_pusht_isdist_s0.json")
if s0_src.is_file():
    shutil.copy2(s0_src, agg_dir / s0_src.name)

for p in sorted(stage_dir.glob("cjepa_ac_pusht_isdist_s[0-9].json")):
    shutil.copy2(p, agg_dir / p.name)

matched = sorted(agg_dir.glob("cjepa_ac_pusht_isdist_s[0-9].json"))
print(f"Found {len(matched)} Core PushT_AC (is_dist) seed files: {[p.name for p in matched]}")

ac_sum_json = stage_dir / "week4_core_5seeds_summary.json"
ac_sum_md = stage_dir / "week4_core_5seeds_table.md"
if matched:
    subprocess.run(
        [
            sys.executable,
            "/kaggle/working/project/analysis/summarize_eval.py",
            "--input-dir",
            str(agg_dir),
            "--pattern",
            "cjepa_ac_pusht_isdist_s[0-9].json",
            "--out-json",
            str(ac_sum_json),
            "--out-md",
            str(ac_sum_md),
            "--title",
            "Week 4 Core — PushT_AC (is_dist + imag H=3, 5 seeds x 50 paired eps)",
        ],
        check=True,
    )

cem_sum_json = Path("/tmp/agg_week1_cem_summary.json")
cem_sum_md = Path("/tmp/agg_week1_cem_table.md")
subprocess.run(
    [
        sys.executable,
        "/kaggle/working/project/analysis/summarize_eval.py",
        "--input-dir",
        "/kaggle/working/project/results/week1",
        "--pattern",
        "cjepa_cem_pusht_l2_s[0-9].json",
        "--out-json",
        str(cem_sum_json),
        "--out-md",
        str(cem_sum_md),
        "--title",
        "Gate W1 Baseline — PushT_CEM (5 seeds x 50 eps)",
    ],
    check=True,
)

if ac_sum_json.is_file() and cem_sum_json.is_file():
    ac = json.loads(ac_sum_json.read_text())["metrics"]
    cem = json.loads(cem_sum_json.read_text())["metrics"]
    print("\\n=== Side-by-Side 5-Seed Comparison (PushT_CEM vs PushT_AC is_dist) ===")
    for k, label in [
        ("success_rate", "Success Rate (%)"),
        ("coverage_final_pct", "Final Coverage (%)"),
        ("coverage_max_pct", "Max Coverage (%)"),
        ("steps_to_success_solved", "Steps (Solved)"),
        ("steps_to_success_capped", "Steps (Capped)"),
        ("inference_per_env_step_ms", "Latency (ms/step)"),
        ("env_return_mean", "Env Return"),
        ("latent_return_mean", "Latent Return"),
    ]:
        am = ac.get(k)
        cm = cem.get(k)
        a_str = f"{am['mean']:.2f} +/- {am['sample_sd']:.2f} (IQM {am['seed_iqm']:.2f})" if am else "N/A"
        c_str = f"{cm['mean']:.2f} +/- {cm['sample_sd']:.2f} (IQM {cm['seed_iqm']:.2f})" if cm else "N/A"
        print(f"  {label:<22} | CEM: {c_str:<36} | AC: {a_str}")"""

    cells = _shared_cells("g23-w4-core", intro_md, encoded_json)
    cells.extend([
        _code_cell("g23-w4-core-run", cell5_run),
        _code_cell("g23-w4-core-sum", cell6_summarize),
    ])
    return _wrap_notebook(cells)


def _build_ablations_notebook(encoded_json: str) -> dict:
    intro_md = """# Group G23 — Week 4 Ablations: `uniform_dist` (5 Seeds) & Offline `H=0`

Run the ablation matrix on Kaggle 2xT4:
- **Ablation 1 (Reward):** `PushT_AC (uniform_dist + imag H=3)` across 5 seeds (`s0..s4`).
- **Ablation 2 (Rollout):** Remaining seeds of `PushT_AC (is_dist offline H=0)` (`s1..s2`) and `uniform_dist offline H=0` (`s0..s2`, Wave 5 guarded by `MAX_SESSION_HOURS=8.5`)."""

    cell5_run = """%%bash
# Cell 5: Run Week 4 Ablations (up to 5 waves across 2xT4, NO DDP, Wave 5 time-guarded)
set -euo pipefail

MODE=ablations \
TOTAL_STEPS=100000 \
FINAL_EVAL_EPISODES=50 \
PARALLEL_2GPU=1 \
MAX_SESSION_HOURS=8.5 \
PROJECT_DIR=/kaggle/working/project \
OUT_DIR=/kaggle/working/results/week4 \
CKPT_DIR=/kaggle/working/checkpoints/week4 \
STAGE_DIR=/kaggle/working/week4_ablations_outputs \
CACHE_DIR=/kaggle/working/swm_cache \
bash /kaggle/working/project/scripts/kaggle_run_week4.sh

ls -lh /kaggle/working/week4_ablations_outputs/"""

    cell6_summarize = """# Cell 6: Summarize all completed Week 4 ablation groups
import shutil
import subprocess
import sys
from pathlib import Path

stage_dir = Path("/kaggle/working/week4_ablations_outputs")
stage_dir.mkdir(parents=True, exist_ok=True)


def run_summary(src_files: list[Path], tmp_name: str, pattern: str, out_stem: str, title: str) -> None:
    if not src_files:
        print(f"[Skip] No files found for {out_stem}")
        return
    tmp_dir = Path("/tmp") / tmp_name
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    for f in src_files:
        shutil.copy2(f, tmp_dir / f.name)
    print(f"\\n[Summarize] {out_stem}: {[f.name for f in sorted(tmp_dir.iterdir())]}")
    subprocess.run(
        [
            sys.executable,
            "/kaggle/working/project/analysis/summarize_eval.py",
            "--input-dir",
            str(tmp_dir),
            "--pattern",
            pattern,
            "--out-json",
            str(stage_dir / f"{out_stem}_summary.json"),
            "--out-md",
            str(stage_dir / f"{out_stem}_table.md"),
            "--title",
            title,
        ],
        check=True,
    )


uniform_files = sorted(stage_dir.glob("cjepa_ac_pusht_uniform_s[0-9].json"))
run_summary(
    uniform_files,
    "agg_w4_uniform",
    "cjepa_ac_pusht_uniform_s[0-9].json",
    "week4_ablation_uniform",
    "Week 4 Ablation 1 — PushT_AC (uniform_dist + imag H=3)",
)

isdist_off_files = []
w3_off_s0 = Path("/kaggle/working/project/results/week3/cjepa_ac_pusht_isdist_offline_s0.json")
if w3_off_s0.is_file():
    isdist_off_files.append(w3_off_s0)
isdist_off_files.extend(sorted(stage_dir.glob("cjepa_ac_pusht_isdist_offline_s[0-9].json")))
run_summary(
    isdist_off_files,
    "agg_w4_isdist_offline",
    "cjepa_ac_pusht_isdist_offline_s[0-9].json",
    "week4_ablation_isdist_offline",
    "Week 4 Ablation 2a — PushT_AC (is_dist offline H=0)",
)

uniform_off_files = sorted(stage_dir.glob("cjepa_ac_pusht_uniform_offline_s[0-9].json"))
run_summary(
    uniform_off_files,
    "agg_w4_uniform_offline",
    "cjepa_ac_pusht_uniform_offline_s[0-9].json",
    "week4_ablation_uniform_offline",
    "Week 4 Ablation 2b — PushT_AC (uniform_dist offline H=0)",
)

print("\\n[OK] Final staged files in", stage_dir)
for item in sorted(stage_dir.iterdir()):
    if item.is_file():
        print(f"  {item.name}: {item.stat().st_size} bytes")"""

    cells = _shared_cells("g23-w4-abl", intro_md, encoded_json)
    cells.extend([
        _code_cell("g23-w4-abl-run", cell5_run),
        _code_cell("g23-w4-abl-sum", cell6_summarize),
    ])
    return _wrap_notebook(cells)


def _write_bundle(
    *,
    out_dir: Path,
    nb_filename: str,
    nb_payload: dict,
    kernel_id: str,
    kernel_title: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / nb_filename
    meta_path = out_dir / "kernel-metadata.json"

    nb_path.write_text(json.dumps(nb_payload, indent=1) + "\n", encoding="utf-8")
    metadata = {
        "id": kernel_id,
        "title": kernel_title,
        "code_file": nb_filename,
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
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Built {nb_path} and {meta_path}")


def main() -> None:
    encoded_json = _build_encoded_json()

    _write_bundle(
        out_dir=PROJECT_ROOT / "scripts" / "kaggle_kernel_week4_core",
        nb_filename="cjepa-g23-week-4-core.ipynb",
        nb_payload=_build_core_notebook(encoded_json),
        kernel_id="ikenote/cjepa-g23-week-4-core",
        kernel_title="CJEPA G23 Week 4 Core",
    )
    _write_bundle(
        out_dir=PROJECT_ROOT / "scripts" / "kaggle_kernel_week4_ablations",
        nb_filename="cjepa-g23-week-4-ablations.ipynb",
        nb_payload=_build_ablations_notebook(encoded_json),
        kernel_id="ikenote/cjepa-g23-week-4-ablations",
        kernel_title="CJEPA G23 Week 4 Ablations",
    )


if __name__ == "__main__":
    main()
