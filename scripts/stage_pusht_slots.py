#!/usr/bin/env python3
"""Stage HuggingFace HazelNam/CJEPA Push-T pre-extracted slots into zero-copy mmap .npy arrays.

Designed to run directly on Kaggle CPU (0 GPU quota consumed) so the 4.79 GB
pusht_videosaur_slots.pkl never touches local laptop disk. Separates policy buffer arrays
(`train/`, `val/` with slots, actions, proprios + `norm_stats.json`) from ground-truth
states (`diagnostics_states/`) to enforce anti-leakage boundaries.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle as pkl
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ac.latent_buffer import HERConfig, OfflineLatentReplayBuffer

SLOTS_HF_REPO = "HazelNam/CJEPA"
SLOTS_HF_FILENAME = "pusht_videosaur_slots.pkl"
SLOTS_HF_URL = f"https://huggingface.co/{SLOTS_HF_REPO}/resolve/main/{SLOTS_HF_FILENAME}"


def _auto_find_file(filename: str, search_roots: list[Path]) -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.is_file():
            return direct
        for hit in root.rglob(filename):
            if hit.is_file():
                return hit
    return None


def _resolve_core_meta_paths(core_dir_arg: str | None) -> dict[str, Path]:
    roots: list[Path] = []
    if core_dir_arg:
        roots.append(Path(core_dir_arg))
    roots.extend([Path("/kaggle/input"), Path("/kaggle/working/swm_cache"), PROJECT_ROOT])

    req_files = {
        "action": "pusht_expert_action_meta.pkl",
        "proprio": "pusht_expert_proprio_meta.pkl",
        "state": "pusht_expert_state_meta.pkl",
    }
    resolved: dict[str, Path] = {}
    for key, fname in req_files.items():
        found = _auto_find_file(fname, roots)
        if found is None:
            raise FileNotFoundError(
                f"Could not locate {fname} under {roots}. Attach ikenote/cjepa-pusht-core or pass --core-dir."
            )
        resolved[key] = found
    return resolved


def _download_slots_pkl(tmp_dir: Path) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    target = tmp_dir / SLOTS_HF_FILENAME
    if target.exists() and target.stat().st_size > 1_000_000_000:
        print(f"[OK] Reusing existing {target} ({target.stat().st_size / 1e9:.2f} GB)")
        return target

    print(f"[INFO] Downloading {SLOTS_HF_FILENAME} into {tmp_dir} (this stays off local Mac disk)...")
    try:
        from huggingface_hub import hf_hub_download

        dl_path = hf_hub_download(
            repo_id=SLOTS_HF_REPO,
            filename=SLOTS_HF_FILENAME,
            local_dir=str(tmp_dir),
        )
        return Path(dl_path)
    except Exception as exc:
        print(f"[WARN] huggingface_hub download failed ({exc}); falling back to curl...")
        subprocess.run(
            ["curl", "-fL", "-C", "-", "-o", str(target), SLOTS_HF_URL],
            check=True,
        )
        return target


def _natural_ep_sort_key(ep_key: Any) -> tuple[int, str]:
    s = str(ep_key)
    m = re.match(r"^(\d+)", s)
    if m:
        return (int(m.group(1)), s)
    return (10**12, s)


def _pack_split(
    split: str,
    slot_split: dict[Any, Any],
    act_split: dict[Any, Any],
    prop_split: dict[Any, Any],
    state_split: dict[Any, Any] | None,
    out_dir: Path,
) -> dict[str, Any]:
    common_keys = set(slot_split.keys()) & set(act_split.keys()) & set(prop_split.keys())
    if state_split is not None:
        common_keys &= set(state_split.keys())
    ordered_keys = sorted(common_keys, key=_natural_ep_sort_key)

    if not ordered_keys:
        raise ValueError(f"[{split}] No overlapping episode keys across slots/action/proprio!")

    missing_in_act_prop = len(set(slot_split.keys()) - common_keys)
    missing_in_slots = len((set(act_split.keys()) & set(prop_split.keys())) - set(slot_split.keys()))

    # Inspect shapes and exact aligned lengths per episode
    first_slots = np.asarray(slot_split[ordered_keys[0]])
    n_slots = int(first_slots.shape[1])
    slot_dim = int(first_slots.shape[2])
    act_dim = int(np.asarray(act_split[ordered_keys[0]]).shape[1])
    prop_dim = int(np.asarray(prop_split[ordered_keys[0]]).shape[1])
    state_dim = (
        int(np.asarray(state_split[ordered_keys[0]]).shape[1])
        if state_split is not None
        else 0
    )

    ep_lengths: list[int] = []
    ep_starts: list[int] = []
    length_mismatches = 0
    cursor = 0
    for key in ordered_keys:
        ls = int(np.asarray(slot_split[key]).shape[0])
        la = int(np.asarray(act_split[key]).shape[0])
        lp = int(np.asarray(prop_split[key]).shape[0])
        dims = [ls, la, lp]
        if state_split is not None:
            dims.append(int(np.asarray(state_split[key]).shape[0]))
        if len(set(dims)) > 1:
            length_mismatches += 1
        ep_len = min(dims)
        ep_starts.append(cursor)
        ep_lengths.append(ep_len)
        cursor += ep_len

    total_frames = cursor
    est_gb = (
        total_frames * (n_slots * slot_dim + act_dim + prop_dim + state_dim) * 4
    ) / 1e9
    print(
        f"[{split}] episodes={len(ordered_keys)}, total_frames={total_frames}, "
        f"slots=({n_slots}, {slot_dim}), est_size={est_gb:.2f} GB, length_mismatches={length_mismatches}"
    )

    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = out_dir / "diagnostics_states"
    diag_dir.mkdir(parents=True, exist_ok=True)

    mm_slots = np.lib.format.open_memmap(
        split_dir / "slots.npy", mode="w+", dtype=np.float32, shape=(total_frames, n_slots, slot_dim)
    )
    mm_actions = np.lib.format.open_memmap(
        split_dir / "actions.npy", mode="w+", dtype=np.float32, shape=(total_frames, act_dim)
    )
    mm_proprios = np.lib.format.open_memmap(
        split_dir / "proprios.npy", mode="w+", dtype=np.float32, shape=(total_frames, prop_dim)
    )
    mm_states = (
        np.lib.format.open_memmap(
            diag_dir / f"{split}_states.npy", mode="w+", dtype=np.float32, shape=(total_frames, state_dim)
        )
        if state_split is not None
        else None
    )

    slots_nan_count = 0
    action_nan_count = 0
    proprio_nan_count = 0
    state_nan_count = 0

    # Accumulate clean float64 stats over non-NaN entries (for norm_stats on train)
    act_sum = np.zeros(act_dim, dtype=np.float64)
    act_sq = np.zeros(act_dim, dtype=np.float64)
    act_valid_cnt = np.zeros(act_dim, dtype=np.int64)

    prop_sum = np.zeros(prop_dim, dtype=np.float64)
    prop_sq = np.zeros(prop_dim, dtype=np.float64)
    prop_valid_cnt = np.zeros(prop_dim, dtype=np.int64)

    act_min = np.full(act_dim, np.inf, dtype=np.float64)
    act_max = np.full(act_dim, -np.inf, dtype=np.float64)
    prop_min = np.full(prop_dim, np.inf, dtype=np.float64)
    prop_max = np.full(prop_dim, -np.inf, dtype=np.float64)

    for idx, key in enumerate(ordered_keys):
        start = ep_starts[idx]
        length = ep_lengths[idx]
        end = start + length

        s_arr = np.asarray(slot_split[key][:length], dtype=np.float32)
        a_arr = np.asarray(act_split[key][:length], dtype=np.float32)
        p_arr = np.asarray(prop_split[key][:length], dtype=np.float32)

        if not np.isfinite(s_arr).all():
            slots_nan_count += int((~np.isfinite(s_arr)).sum())
            s_arr = np.nan_to_num(s_arr, nan=0.0, posinf=0.0, neginf=0.0)

        a_finite = np.isfinite(a_arr)
        if not a_finite.all():
            action_nan_count += int((~a_finite).sum())
        for d in range(act_dim):
            vals = a_arr[:, d][a_finite[:, d]].astype(np.float64)
            if vals.size > 0:
                act_sum[d] += vals.sum()
                act_sq[d] += (vals * vals).sum()
                act_valid_cnt[d] += vals.size
                act_min[d] = min(act_min[d], float(vals.min()))
                act_max[d] = max(act_max[d], float(vals.max()))
        a_clean = np.nan_to_num(a_arr, nan=0.0, posinf=0.0, neginf=0.0)

        p_finite = np.isfinite(p_arr)
        if not p_finite.all():
            proprio_nan_count += int((~p_finite).sum())
        for d in range(prop_dim):
            vals = p_arr[:, d][p_finite[:, d]].astype(np.float64)
            if vals.size > 0:
                prop_sum[d] += vals.sum()
                prop_sq[d] += (vals * vals).sum()
                prop_valid_cnt[d] += vals.size
                prop_min[d] = min(prop_min[d], float(vals.min()))
                prop_max[d] = max(prop_max[d], float(vals.max()))
        p_clean = np.nan_to_num(p_arr, nan=0.0, posinf=0.0, neginf=0.0)

        mm_slots[start:end] = s_arr
        mm_actions[start:end] = a_clean
        mm_proprios[start:end] = p_clean

        if mm_states is not None and state_split is not None:
            st_arr = np.asarray(state_split[key][:length], dtype=np.float32)
            if not np.isfinite(st_arr).all():
                state_nan_count += int((~np.isfinite(st_arr)).sum())
                st_arr = np.nan_to_num(st_arr, nan=0.0, posinf=0.0, neginf=0.0)
            mm_states[start:end] = st_arr

    mm_slots.flush()
    mm_actions.flush()
    mm_proprios.flush()
    del mm_slots, mm_actions, mm_proprios
    if mm_states is not None:
        mm_states.flush()
        del mm_states

    np.save(split_dir / "ep_starts.npy", np.asarray(ep_starts, dtype=np.int64))
    np.save(split_dir / "ep_lengths.npy", np.asarray(ep_lengths, dtype=np.int64))
    ep_id_strs = [str(k) for k in ordered_keys]
    (split_dir / "ep_ids.json").write_text(json.dumps(ep_id_strs), encoding="utf-8")
    if state_split is not None:
        (diag_dir / f"{split}_ep_ids.json").write_text(json.dumps(ep_id_strs), encoding="utf-8")

    act_mean = act_sum / np.maximum(act_valid_cnt, 1)
    act_var = np.maximum(act_sq / np.maximum(act_valid_cnt, 1) - act_mean * act_mean, 0.0)
    act_std = np.maximum(np.sqrt(act_var), 1e-6)

    prop_mean = prop_sum / np.maximum(prop_valid_cnt, 1)
    prop_var = np.maximum(prop_sq / np.maximum(prop_valid_cnt, 1) - prop_mean * prop_mean, 0.0)
    prop_std = np.maximum(np.sqrt(prop_var), 1e-6)

    if slots_nan_count > 0:
        raise ValueError(f"[{split}] Non-finite entries detected in pre-extracted slots: {slots_nan_count}!")

    split_meta = {
        "num_episodes": len(ordered_keys),
        "total_frames": int(total_frames),
        "slots_shape": [int(total_frames), n_slots, slot_dim],
        "actions_shape": [int(total_frames), act_dim],
        "proprios_shape": [int(total_frames), prop_dim],
        "states_shape": [int(total_frames), state_dim] if state_split is not None else None,
        "missing_in_action_or_proprio": int(missing_in_act_prop),
        "missing_in_slots": int(missing_in_slots),
        "length_mismatches": int(length_mismatches),
        "nan_counts": {
            "slots": slots_nan_count,
            "actions_raw": action_nan_count,
            "proprios_raw": proprio_nan_count,
            "states_raw": state_nan_count,
        },
        "action_min": act_min.tolist(),
        "action_max": act_max.tolist(),
        "proprio_min": prop_min.tolist(),
        "proprio_max": prop_max.tolist(),
        "computed_norm_stats": {
            "action_mean": act_mean.tolist(),
            "action_std": act_std.tolist(),
            "proprio_mean": prop_mean.tolist(),
            "proprio_std": prop_std.tolist(),
        },
        "first_episode_id": ep_id_strs[0],
        "last_episode_id": ep_id_strs[-1],
    }
    return split_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage pusht_videosaur_slots.pkl into mmap .npy files.")
    parser.add_argument("--slots-pkl", default=None, help="Existing path to pusht_videosaur_slots.pkl")
    parser.add_argument("--tmp-dir", default="/tmp", help="Temp directory to download 4.79GB slots pkl")
    parser.add_argument("--core-dir", default=None, help="Directory with pusht_expert_{action,proprio,state}_meta.pkl")
    parser.add_argument("--out-dir", default="/kaggle/working/pusht_slots_mmap", help="Output directory for packed mmap arrays")
    parser.add_argument("--cleanup-tmp", action="store_true", help="Delete downloaded .pkl after verifying staged outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_paths = _resolve_core_meta_paths(args.core_dir)
    print(f"[OK] Resolved meta pickles: { {k: str(v) for k, v in meta_paths.items()} }")

    downloaded_in_tmp = False
    if args.slots_pkl and Path(args.slots_pkl).is_file():
        slots_pkl_path = Path(args.slots_pkl)
    else:
        slots_pkl_path = _download_slots_pkl(Path(args.tmp_dir))
        downloaded_in_tmp = True

    print(f"[INFO] Loading {slots_pkl_path} ({slots_pkl_path.stat().st_size / 1e9:.2f} GB)...")
    with slots_pkl_path.open("rb") as f:
        slot_data = pkl.load(f)
    if not isinstance(slot_data, dict):
        raise ValueError(f"Expected dict inside {slots_pkl_path}, got {type(slot_data).__name__}.")
    print(f"[OK] Loaded slot_data splits: { {k: len(v) for k, v in slot_data.items() if isinstance(v, dict)} }")

    with meta_paths["action"].open("rb") as f:
        action_data = pkl.load(f)
    with meta_paths["proprio"].open("rb") as f:
        proprio_data = pkl.load(f)
    with meta_paths["state"].open("rb") as f:
        state_data = pkl.load(f)

    manifest: dict[str, Any] = {
        "source_slots_repo": SLOTS_HF_REPO,
        "source_slots_file": SLOTS_HF_FILENAME,
        "meta_sources": {k: str(v) for k, v in meta_paths.items()},
        "out_dir": str(out_dir),
        "splits": {},
    }

    for split in ("train", "val", "test"):
        if split not in slot_data or split not in action_data or split not in proprio_data:
            continue
        split_meta = _pack_split(
            split=split,
            slot_split=slot_data[split],
            act_split=action_data[split],
            prop_split=proprio_data[split],
            state_split=state_data.get(split) if isinstance(state_data, dict) else None,
            out_dir=out_dir,
        )
        manifest["splits"][split] = split_meta
        del slot_data[split]
        gc.collect()

    del slot_data, action_data, proprio_data, state_data
    gc.collect()

    if "train" not in manifest["splits"]:
        raise RuntimeError("Staged manifest missing 'train' split!")

    # Canonical normalization stats computed strictly over train split
    norm_stats = manifest["splits"]["train"]["computed_norm_stats"]
    (out_dir / "norm_stats.json").write_text(json.dumps(norm_stats, indent=2) + "\n", encoding="utf-8")
    manifest["norm_stats"] = norm_stats

    # Verify zero-copy OfflineLatentReplayBuffer roundtrip cleanly on train & val
    buf_verify = {}
    for split in manifest["splits"]:
        buf = OfflineLatentReplayBuffer.from_mmap_dir(
            out_dir / split,
            norm_stats_path=out_dir / "norm_stats.json",
            config=HERConfig(history_frames=3, action_block=5),
            mmap=True,
        )
        batch = buf.sample_batch(8, rng=0)
        buf_verify[split] = {
            "num_episodes": buf.num_episodes,
            "num_transitions": buf.num_transitions,
            "z_hist_shape": list(batch["z_hist"].shape),
            "z_next_finite": bool(np.isfinite(batch["z_next"]).all()),
        }
    manifest["buffer_verification"] = buf_verify

    # Record file sizes
    file_sizes_mb = {}
    total_bytes = 0
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            total_bytes += sz
            file_sizes_mb[str(p.relative_to(out_dir))] = round(sz / (1024 * 1024), 2)
    manifest["file_sizes_mb"] = file_sizes_mb
    manifest["total_staged_gb"] = round(total_bytes / 1e9, 3)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved manifest to {manifest_path} (total staged size: {manifest['total_staged_gb']} GB)")

    if args.cleanup_tmp and downloaded_in_tmp and slots_pkl_path.exists():
        slots_pkl_path.unlink()
        print(f"[OK] Removed temp download {slots_pkl_path}")


if __name__ == "__main__":
    main()
