#!/usr/bin/env python3
"""Build self-contained Kaggle CPU notebook to stage HazelNam/CJEPA Push-T slots."""

from __future__ import annotations

import base64
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "scripts" / "kaggle_kernel_stage_slots"
NOTEBOOK_PATH = OUT_DIR / "cjepa-g23-stage-slots.ipynb"
METADATA_PATH = OUT_DIR / "kernel-metadata.json"

EMBED_PATHS = [
    "ac/__init__.py",
    "ac/hungarian_gpu.py",
    "ac/latent_reward.py",
    "ac/latent_buffer.py",
    "scripts/stage_pusht_slots.py",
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

    cell0_md = """# Group G23 — Stage Push-T Pre-extracted VideoSAUR Slots (CPU Kernel, 0 GPU Quota)

Downloads `pusht_videosaur_slots.pkl` (~4.79 GB) from HuggingFace `HazelNam/CJEPA` directly on Kaggle CPU
and packs it alongside `pusht_expert_{action,proprio,state}_meta.pkl` from `ikenote/cjepa-pusht-core` into
zero-copy `mmap` `.npy` arrays at `/kaggle/working/pusht_slots_mmap/`."""

    cell1_hw = """# Cell 1: Inspect CPU/RAM/Disk & /kaggle/input mounts
import subprocess
from pathlib import Path

print(subprocess.check_output(["df", "-h", "/tmp", "/kaggle/working"], text=True))
print(subprocess.check_output(["free", "-h"], text=True))
for p in sorted(Path("/kaggle/input").rglob("*")):
    if p.name.endswith(".pkl"):
        print("Found pkl:", p, f"{p.stat().st_size / 1e6:.1f} MB")"""

    cell2_files = f"""# Cell 2: Materialize staging scripts into /kaggle/working/project
import base64
from pathlib import Path

PROJECT_DIR = Path("/kaggle/working/project")
EMBEDDED_FILES = {encoded_json}

for rel_path, payload in EMBEDDED_FILES.items():
    dest = PROJECT_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(base64.b64decode(payload.encode("ascii")))

print(f"[OK] Materialized {{len(EMBEDDED_FILES)}} files into {{PROJECT_DIR}}")"""

    cell3_stage = """%%bash
# Cell 3: Download pusht_videosaur_slots.pkl to /tmp and pack mmap .npy arrays
set -euo pipefail

pip install -q huggingface_hub || true

PYTHONPATH=/kaggle/working/project python3 /kaggle/working/project/scripts/stage_pusht_slots.py \
    --tmp-dir /tmp \
    --out-dir /kaggle/working/pusht_slots_mmap \
    --cleanup-tmp

echo "=== STAGED DIRECTORY ==="
du -sh /kaggle/working/pusht_slots_mmap/*
ls -lh /kaggle/working/pusht_slots_mmap/train /kaggle/working/pusht_slots_mmap/val /kaggle/working/pusht_slots_mmap/diagnostics_states
echo "=== MANIFEST JSON ==="
cat /kaggle/working/pusht_slots_mmap/manifest.json
df -h /kaggle/working"""

    return {
        "cells": [
            _md_cell("g23-stage-intro", cell0_md),
            _code_cell("g23-stage-hw", cell1_hw),
            _code_cell("g23-stage-files", cell2_files),
            _code_cell("g23-stage-run", cell3_stage),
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
        "id": "ikenote/cjepa-g23-stage-slots",
        "title": "CJEPA G23 Stage Slots",
        "code_file": "cjepa-g23-stage-slots.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["ikenote/cjepa-pusht-core"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Built {NOTEBOOK_PATH} and {METADATA_PATH}")


if __name__ == "__main__":
    main()
