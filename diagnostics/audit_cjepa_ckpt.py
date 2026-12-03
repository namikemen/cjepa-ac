#!/usr/bin/env python3
"""Audit pre-trained Causal-JEPA Push-T checkpoints, encoder/predictor shapes,
unmasked transformer attention extraction, and offline dataset metadata.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any


def add_cjepa_paths(repo_dir: str | Path) -> list[str]:
    """Ensure cjepa and pinned third-party repos are importable on sys.path."""
    repo_path = Path(repo_dir).resolve()
    candidates = [
        repo_path / "src" / "third_party" / "stable-pretraining",
        repo_path / "src" / "third_party" / "stable-worldmodel",
        repo_path / "src" / "third_party" / "nerv",
        repo_path / "src" / "third_party",
        repo_path,
    ]
    added: list[str] = []
    for path in candidates:
        path_str = str(path)
        if path.exists() and path_str not in sys.path:
            sys.path.insert(0, path_str)
            added.append(path_str)

    custom_models_dir = repo_path / "custom_models"
    if not custom_models_dir.exists():
        print(
            f"[WARN] {custom_models_dir} does not exist. "
            "Unpickling pretrained *_object.ckpt may require restoring custom_models/ from commit a07c8ab.",
            file=sys.stderr,
        )
    return added


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch") and hasattr(x, "dim")


def _is_numpy_array(x: Any) -> bool:
    return type(x).__module__.startswith("numpy") and hasattr(x, "ndim")


def extract_interaction_weights_from_attention(
    attn_weights: Any,
    total_frames: int,
    num_total_slots: int,
    num_visual_slots: int,
    history_frames: int,
    eps: float = 1e-12,
) -> Any:
    """Compute normalized per-visual-slot interaction weights w_s from transformer attention.

    Supports torch.Tensor, numpy.ndarray, or nested Python lists with shape
    (B, T_total * P, T_total * P), where P = num_total_slots and S = num_visual_slots.
    Works in pure Python when torch/numpy are absent so unit tests run locally.
    """
    if total_frames <= 0 or num_total_slots <= 0 or num_visual_slots <= 0:
        raise ValueError("Frame and slot counts must be positive.")
    if history_frames <= 0 or history_frames >= total_frames:
        raise ValueError(
            f"history_frames ({history_frames}) must satisfy 0 < history_frames < total_frames ({total_frames})."
        )
    if num_visual_slots >= num_total_slots:
        raise ValueError(
            f"Expected auxiliary proprio/action tokens: num_total_slots ({num_total_slots}) > num_visual_slots ({num_visual_slots})."
        )

    aux_indices = [num_total_slots - 1]
    if num_total_slots - 2 >= num_visual_slots:
        aux_indices.append(num_total_slots - 2)

    if _is_torch_tensor(attn_weights):
        import torch

        if attn_weights.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, L, L), got shape {tuple(attn_weights.shape)}")
        bsz, seq_q, seq_k = attn_weights.shape
        expected_len = total_frames * num_total_slots
        if seq_q != expected_len or seq_k != expected_len:
            raise ValueError(f"Expected sequence length {expected_len}, got ({seq_q}, {seq_k}).")
        attn_5d = attn_weights.reshape(
            bsz, total_frames, num_total_slots, total_frames, num_total_slots
        )
        # Query: first future frame t = history_frames, visual slots 0..S-1
        # Key: history frames 0..history_frames-1, auxiliary tokens (action, proprio)
        aux_idx_t = torch.tensor(aux_indices, device=attn_weights.device, dtype=torch.long)
        sliced = attn_5d[:, history_frames, :num_visual_slots, :history_frames, :]
        sliced = sliced.index_select(dim=-1, index=aux_idx_t)  # (B, S, T_hist, n_aux)
        raw = sliced.float().mean(dim=(-2, -1)).clamp(min=0.0)  # (B, S)
        denom = raw.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(raw, 1.0 / float(num_visual_slots))
        weights = torch.where(denom > eps, raw / denom.clamp(min=eps), uniform)
        return weights

    if _is_numpy_array(attn_weights):
        import numpy as np

        arr = np.asarray(attn_weights, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D array (B, L, L), got shape {arr.shape}")
        bsz, seq_q, seq_k = arr.shape
        expected_len = total_frames * num_total_slots
        if seq_q != expected_len or seq_k != expected_len:
            raise ValueError(f"Expected sequence length {expected_len}, got ({seq_q}, {seq_k}).")
        attn_5d = arr.reshape(
            bsz, total_frames, num_total_slots, total_frames, num_total_slots
        )
        sliced = attn_5d[:, history_frames, :num_visual_slots, :history_frames, :][..., aux_indices]
        raw = np.maximum(sliced.mean(axis=(-2, -1)), 0.0)
        denom = raw.sum(axis=-1, keepdims=True)
        uniform = np.full_like(raw, 1.0 / float(num_visual_slots))
        weights = np.where(denom > eps, raw / np.maximum(denom, eps), uniform)
        return weights

    # Pure-Python fallback for nested lists (B, T_total*P, T_total*P)
    expected_len = total_frames * num_total_slots
    if not isinstance(attn_weights, (list, tuple)) or len(attn_weights) == 0:
        raise ValueError("attn_weights must be a non-empty 3D list/array/tensor.")

    results: list[list[float]] = []
    for b_mat in attn_weights:
        if len(b_mat) != expected_len:
            raise ValueError(f"Expected sequence length {expected_len}, got {len(b_mat)}.")
        raw_scores: list[float] = []
        for s in range(num_visual_slots):
            q_flat = history_frames * num_total_slots + s
            q_row = b_mat[q_flat]
            if len(q_row) != expected_len:
                raise ValueError(f"Expected row length {expected_len}, got {len(q_row)}.")
            acc = 0.0
            count = 0
            for t_k in range(history_frames):
                base_k = t_k * num_total_slots
                for p_aux in aux_indices:
                    acc += float(q_row[base_k + p_aux])
                    count += 1
            raw_scores.append(max(acc / max(count, 1), 0.0))
        total = sum(raw_scores)
        if total > eps and math.isfinite(total):
            results.append([val / total for val in raw_scores])
        else:
            results.append([1.0 / float(num_visual_slots)] * num_visual_slots)
    return results


def _count_params(module: Any) -> int:
    if module is None:
        return 0
    return int(sum(p.numel() for p in module.parameters()))


def _resolve_device(device_arg: str) -> str:
    import torch

    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def _check_finite(tensor: Any) -> tuple[bool, float, float]:
    import torch

    finite = bool(torch.isfinite(tensor).all().item())
    t_float = tensor.detach().float()
    return finite, float(t_float.min().item()), float(t_float.max().item())


def _backfill_hf_config(cfg: Any) -> bool:
    """Fill missing PretrainedConfig fields on an unpickled HuggingFace config."""
    cfg_type = type(cfg)
    try:
        cfg_dict = object.__getattribute__(cfg, "__dict__")
    except AttributeError:
        return False
    if not isinstance(cfg_dict, dict):
        return False

    fallback_defaults: dict[str, Any] = {
        "output_attentions": False,
        "output_hidden_states": False,
        "return_dict": True,
        "torchscript": False,
        "use_bfloat16": False,
        "_attn_implementation_internal": None,
    }

    changed = False
    for priv_key, pub_key in (
        ("_output_attentions", "output_attentions"),
        ("_output_hidden_states", "output_hidden_states"),
    ):
        if priv_key in cfg_dict and pub_key not in cfg_dict:
            cfg_dict[pub_key] = cfg_dict[priv_key]
            changed = True

    fresh = None
    try:
        fresh = cfg_type()
    except Exception:
        fresh = None

    if fresh is not None:
        try:
            fresh_dict = object.__getattribute__(fresh, "__dict__")
        except AttributeError:
            fresh_dict = {}
        if isinstance(fresh_dict, dict):
            for key, val in fresh_dict.items():
                if key not in cfg_dict:
                    cfg_dict[key] = val
                    changed = True

    for key, val in fallback_defaults.items():
        if key not in cfg_dict:
            cfg_dict[key] = val
            changed = True

    return changed


def _build_fresh_hf_config(old_cfg: Any) -> Any:
    """Construct a fresh HuggingFace config instance preserving checkpoint fields."""
    _backfill_hf_config(old_cfg)
    cfg_type = type(old_cfg)
    try:
        raw_dict = dict(object.__getattribute__(old_cfg, "__dict__"))
    except AttributeError:
        raw_dict = {}

    clean_kwargs = {k: v for k, v in raw_dict.items() if not k.startswith("_")}
    if hasattr(cfg_type, "from_dict"):
        try:
            return cfg_type.from_dict(dict(clean_kwargs))
        except Exception:
            pass
    try:
        return cfg_type(**clean_kwargs)
    except Exception:
        new_cfg = cfg_type()
        try:
            new_dict = object.__getattribute__(new_cfg, "__dict__")
            for k, v in clean_kwargs.items():
                new_dict[k] = v
        except AttributeError:
            pass
        return new_cfg


def _is_outermost_hf_pretrained_model(mod: Any) -> bool:
    mod_type = type(mod)
    mod_path = getattr(mod_type, "__module__", "")
    if not mod_path.startswith("transformers."):
        return False
    return (
        hasattr(mod, "config")
        and hasattr(mod, "state_dict")
        and hasattr(mod, "load_state_dict")
        and (hasattr(mod, "base_model_prefix") or "modeling_" in mod_path)
    )


def _rebuild_unpickled_hf_models(root: Any) -> int:
    """Rebuild outermost unpickled HuggingFace PreTrainedModel children."""
    rebuilt_count = 0
    if not (hasattr(root, "named_children") and callable(root.named_children)):
        return 0

    for attr_name, child in list(root.named_children()):
        if _is_outermost_hf_pretrained_model(child):
            if getattr(child, "_g23_hf_rebuilt", False):
                continue
            old_cfg = getattr(child, "config", None)
            if old_cfg is None:
                continue

            new_cfg = _build_fresh_hf_config(old_cfg)
            fresh = type(child)(new_cfg)
            old_sd = child.state_dict()
            fresh.load_state_dict(old_sd, strict=True)

            # Preserve device, dtype, training mode, and requires_grad
            if hasattr(child, "parameters") and callable(child.parameters):
                ref_param = next(iter(child.parameters()), None)
                if ref_param is not None and hasattr(fresh, "to"):
                    fresh = fresh.to(device=ref_param.device, dtype=ref_param.dtype)
            if hasattr(fresh, "train") and hasattr(child, "training"):
                fresh.train(bool(child.training))
            if hasattr(child, "named_parameters") and hasattr(fresh, "named_parameters"):
                req_map = {n: p.requires_grad for n, p in child.named_parameters()}
                for n, p in fresh.named_parameters():
                    if n in req_map and hasattr(p, "requires_grad_"):
                        p.requires_grad_(req_map[n])

            setattr(fresh, "_g23_hf_rebuilt", True)
            setattr(root, attr_name, fresh)
            rebuilt_count += 1
        else:
            rebuilt_count += _rebuild_unpickled_hf_models(child)

    return rebuilt_count


def patch_unpickled_hf_configs(model: Any) -> int:
    """Repair unpickled HuggingFace modules/configs across transformers version skews.

    1. Rebuilds outermost unpickled HF PreTrainedModel children (e.g. Dinov2Model)
       using the currently installed transformers class while preserving weights
       and config fields (fixing missing submodules like Dinov2SelfAttention.dropout).
    2. Attaches nn.Dropout on any remaining HF attention modules missing .dropout.
    3. Backfills missing PretrainedConfig fields on any remaining HF configs.
    """
    patched_count = _rebuild_unpickled_hf_models(model)

    modules_iter = model.modules() if hasattr(model, "modules") and callable(model.modules) else [model]
    seen_cfg_ids: set[int] = set()

    for mod in modules_iter:
        mod_type = type(mod)
        mod_path = getattr(mod_type, "__module__", "")
        if mod_path.startswith("transformers.") and "Attention" in mod_type.__name__:
            if not hasattr(mod, "dropout"):
                p = getattr(mod, "dropout_prob", None)
                if p is None:
                    p = getattr(getattr(mod, "config", None), "attention_probs_dropout_prob", 0.0)
                try:
                    import torch.nn as nn

                    mod.dropout = nn.Dropout(float(p or 0.0))
                    patched_count += 1
                except Exception:
                    pass

        cfg = getattr(mod, "config", None)
        if cfg is None:
            continue
        cfg_type = type(cfg)
        if not getattr(cfg_type, "__module__", "").startswith("transformers."):
            continue
        cfg_id = id(cfg)
        if cfg_id in seen_cfg_ids:
            continue
        seen_cfg_ids.add(cfg_id)

        if _backfill_hf_config(cfg):
            patched_count += 1

    return patched_count


def audit_checkpoint(
    policy: str,
    cache_dir: str,
    repo_dir: str,
    dataset_name: str | None = "pusht_expert_train",
    device: str = "auto",
) -> dict[str, Any]:
    """Load pretrained C-JEPA cost model, inspect shapes/attention, and audit dataset."""
    added_paths = add_cjepa_paths(repo_dir)

    import torch
    import stable_worldmodel as swm
    from einops import rearrange

    target_device = _resolve_device(device)
    cache_path = Path(cache_dir).expanduser().resolve()
    ckpt_file = cache_path / f"{policy}_object.ckpt"

    report: dict[str, Any] = {
        "policy": policy,
        "cache_dir": str(cache_path),
        "repo_dir": str(Path(repo_dir).resolve()),
        "added_sys_paths": added_paths,
        "device": target_device,
        "checkpoint_path": str(ckpt_file),
        "checkpoint_exists": ckpt_file.exists(),
    }
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    model = swm.policy.AutoCostModel(policy, str(cache_path))
    hf_configs_patched = patch_unpickled_hf_configs(model)
    model = model.to(target_device).eval()
    model.requires_grad_(False)
    report["hf_configs_patched"] = hf_configs_patched

    submodules = {
        "encoder": getattr(model, "encoder", None),
        "slot_attention": getattr(model, "slot_attention", None),
        "initializer": getattr(model, "initializer", None),
        "predictor": getattr(model, "predictor", None),
        "proprio_encoder": getattr(model, "proprio_encoder", None),
        "action_encoder": getattr(model, "action_encoder", None),
        "decoder": getattr(model, "decoder", None),
    }
    param_counts = {name: _count_params(mod) for name, mod in submodules.items()}
    param_counts["total"] = _count_params(model)

    proprio_enc = submodules["proprio_encoder"]
    action_enc = submodules["action_encoder"]
    predictor = submodules["predictor"]

    proprio_in_chans = int(getattr(proprio_enc, "in_chans", 4)) if proprio_enc is not None else 0
    proprio_emb_dim = int(getattr(proprio_enc, "emb_dim", 0)) if proprio_enc is not None else 0
    action_in_chans = int(getattr(action_enc, "in_chans", 10)) if action_enc is not None else 0
    action_emb_dim = int(getattr(action_enc, "emb_dim", 0)) if action_enc is not None else 0

    pred_history = int(getattr(predictor, "history_frames", getattr(model, "history_size", 5)))
    pred_future = int(getattr(predictor, "pred_frames", getattr(model, "num_pred", 3)))
    pred_total_frames = int(getattr(predictor, "total_frames", pred_history + pred_future))
    pred_num_slots = int(getattr(predictor, "num_slots", 6))
    pred_slot_dim = int(getattr(predictor, "slot_dim", 128))
    pred_num_masked = int(getattr(predictor, "num_masked_slots", 0))

    transformer = getattr(predictor, "transformer", None)
    transformer_layers = getattr(transformer, "layers", [])
    transformer_depth = len(transformer_layers)
    transformer_heads = (
        int(getattr(transformer_layers[0][0], "num_heads", 0))
        if transformer_depth > 0 and len(transformer_layers[0]) > 0
        else 0
    )

    report["model_class"] = type(model).__name__
    report["param_counts"] = param_counts
    report["model_config"] = {
        "history_size": int(getattr(model, "history_size", -1)),
        "num_pred": int(getattr(model, "num_pred", -1)),
        "use_hungarian": bool(getattr(model, "use_hungarian", False)),
        "hungarian_cost_type": getattr(model, "hungarian_cost_type", None),
        "encoder_image_size": getattr(model, "encoder_image_size", None),
        "proprio_encoder": {
            "in_chans": proprio_in_chans,
            "emb_dim": proprio_emb_dim,
            "num_frames": getattr(proprio_enc, "num_frames", None),
            "tubelet_size": getattr(proprio_enc, "tubelet_size", None),
        },
        "action_encoder": {
            "in_chans": action_in_chans,
            "emb_dim": action_emb_dim,
            "num_frames": getattr(action_enc, "num_frames", None),
            "tubelet_size": getattr(action_enc, "tubelet_size", None),
            "inferred_action_block_if_2d": (action_in_chans // 2) if action_in_chans % 2 == 0 else None,
        },
        "predictor": {
            "class": type(predictor).__name__,
            "num_slots": pred_num_slots,
            "slot_dim": pred_slot_dim,
            "history_frames": pred_history,
            "pred_frames": pred_future,
            "total_frames": pred_total_frames,
            "num_masked_slots": pred_num_masked,
            "future_action_conditioning": getattr(predictor, "future_action_conditioning", None),
            "transformer_depth": transformer_depth,
            "transformer_heads": transformer_heads,
        },
    }

    # --- Dummy encode pass ---
    enc_size = int(getattr(model, "encoder_image_size", 196) or 196)
    dummy_info: dict[str, Any] = {
        "pixels": torch.randn(2, 1, 3, enc_size, enc_size, device=target_device),
    }
    if proprio_enc is not None:
        dummy_info["proprio"] = torch.randn(2, 1, proprio_in_chans, device=target_device)
    if action_enc is not None:
        dummy_info["action"] = torch.randn(2, 1, action_in_chans, device=target_device)

    with torch.no_grad():
        encoded = model.encode(
            dummy_info,
            pixels_key="pixels",
            target="embed",
            proprio_key="proprio" if proprio_enc is not None else None,
            action_key="action" if action_enc is not None else None,
            return_last_slot=True,
        )

    pixels_embed_shape = list(encoded["pixels_embed"].shape)
    embed_shape = list(encoded["embed"].shape)
    num_visual_slots = pixels_embed_shape[2]
    num_total_tokens = embed_shape[2]
    report["encode_audit"] = {
        "input_pixels_shape": [2, 1, 3, enc_size, enc_size],
        "pixels_embed_shape": pixels_embed_shape,
        "proprio_embed_shape": list(encoded["proprio_embed"].shape) if "proprio_embed" in encoded else None,
        "action_embed_shape": list(encoded["action_embed"].shape) if "action_embed" in encoded else None,
        "embed_shape": embed_shape,
        "num_visual_slots": num_visual_slots,
        "num_total_tokens_per_frame": num_total_tokens,
        "token_count_matches_predictor": bool(num_total_tokens == pred_num_slots),
    }

    # --- Dummy predictor.inference pass (FP32 and optional FP16 autocast) ---
    dummy_hist = torch.randn(2, pred_history, pred_num_slots, pred_slot_dim, device=target_device)
    with torch.no_grad():
        pred_fp32 = predictor.inference(dummy_hist)
    fp32_finite, fp32_min, fp32_max = _check_finite(pred_fp32)

    inference_audit: dict[str, Any] = {
        "input_shape": list(dummy_hist.shape),
        "fp32_output_shape": list(pred_fp32.shape),
        "fp32_finite": fp32_finite,
        "fp32_min": fp32_min,
        "fp32_max": fp32_max,
    }
    if target_device.startswith("cuda"):
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            pred_fp16 = predictor.inference(dummy_hist)
        fp16_finite, fp16_min, fp16_max = _check_finite(pred_fp16)
        inference_audit.update(
            {
                "fp16_output_shape": list(pred_fp16.shape),
                "fp16_finite": fp16_finite,
                "fp16_min": fp16_min,
                "fp16_max": fp16_max,
            }
        )
    report["predictor_inference_audit"] = inference_audit

    # --- Unmasked attention extraction & attention_probing audit ---
    with torch.no_grad():
        bsz, t_hist, n_slots, d_slot = dummy_hist.shape
        t_pred = predictor.pred_frames
        t_total = t_hist + t_pred
        inf_time_pos = predictor.time_pos_embed[:, -t_total:, :, :]
        anchors = dummy_hist[:, 0, :, :]
        anchor_queries = predictor.id_projector(anchors)
        input_history = dummy_hist + inf_time_pos[:, :t_hist, :, :]
        tokens_grid = predictor.mask_token.expand(bsz, t_pred, n_slots, d_slot)
        pos_grid = inf_time_pos[:, t_hist:t_total, :, :].expand(bsz, t_pred, n_slots, d_slot)
        anchor_grid = anchor_queries.unsqueeze(1).expand(bsz, t_pred, n_slots, d_slot)
        input_future = tokens_grid + pos_grid + anchor_grid
        full_input = torch.cat([input_history, input_future], dim=1)
        x_flat = rearrange(full_input, "b t s d -> b (t s) d")
        out_flat, attn_weights_list = predictor.transformer(x_flat, return_attention=True)
        last_attn = attn_weights_list[-1]

    attn_finite, _, _ = _check_finite(last_attn)
    row_sums = last_attn.sum(dim=-1)
    max_row_sum_err = float((row_sums - 1.0).abs().max().item())
    sample_ws = extract_interaction_weights_from_attention(
        last_attn,
        total_frames=t_total,
        num_total_slots=n_slots,
        num_visual_slots=num_visual_slots,
        history_frames=t_hist,
    )
    attn_audit: dict[str, Any] = {
        "num_layers_returned": len(attn_weights_list),
        "last_layer_attn_shape": list(last_attn.shape),
        "attn_finite": attn_finite,
        "max_row_sum_err": max_row_sum_err,
        "sample_interaction_weights_unmasked": sample_ws.detach().cpu().tolist(),
        "has_attention_probing": hasattr(predictor, "attention_probing"),
    }

    if hasattr(predictor, "attention_probing"):
        with torch.no_grad():
            probe_out, probe_masked_idx, probe_dict = predictor.attention_probing(dummy_hist)
        attn_audit["attention_probing_out_shape"] = list(probe_out.shape)
        attn_audit["attention_probing_masked_indices"] = probe_masked_idx.detach().cpu().tolist()
        attn_audit["attention_probing_num_keys"] = len(probe_dict)
    report["attention_audit"] = attn_audit

    # --- Dataset audit (optional) ---
    if dataset_name:
        ds_dir = cache_path / dataset_name
        ds_info: dict[str, Any] = {"dataset_name": dataset_name, "path": str(ds_dir), "exists": ds_dir.exists()}
        if ds_dir.exists():
            import datasets
            import numpy as np

            ds = datasets.load_from_disk(str(ds_dir)).with_format("numpy")
            ep_idx = np.asarray(ds["episode_idx"][:])
            unique_eps = np.unique(ep_idx)
            actions = np.asarray(ds["action"][:])
            proprios = np.asarray(ds["proprio"][:])
            videos_dir = ds_dir / "videos"
            mp4_count = len(list(videos_dir.glob("*_pixels.mp4"))) if videos_dir.exists() else 0
            ds_info.update(
                {
                    "num_rows": int(len(ds)),
                    "num_episodes": int(len(unique_eps)),
                    "columns": list(ds.column_names),
                    "action_shape": list(actions.shape),
                    "action_min": actions.min(axis=0).tolist(),
                    "action_max": actions.max(axis=0).tolist(),
                    "proprio_shape": list(proprios.shape),
                    "proprio_min": proprios.min(axis=0).tolist(),
                    "proprio_max": proprios.max(axis=0).tolist(),
                    "num_pixel_mp4s": mp4_count,
                }
            )
        report["dataset_audit"] = ds_info

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit pre-trained Causal-JEPA Push-T checkpoint and dataset.")
    parser.add_argument("--policy", default="pusht_videosaur_1_epoch_30", help="Checkpoint prefix without _object.ckpt")
    parser.add_argument("--cache-dir", default="/kaggle/working/swm_cache", help="Absolute cache directory")
    parser.add_argument("--repo-dir", default="/kaggle/working/cjepa", help="Path to cloned cjepa repository")
    parser.add_argument("--dataset-name", default="pusht_expert_train", help="Dataset directory name inside cache-dir")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = audit_checkpoint(
        policy=args.policy,
        cache_dir=args.cache_dir,
        repo_dir=args.repo_dir,
        dataset_name=args.dataset_name,
        device=args.device,
    )
    print(json.dumps(report, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Audit report saved to {out_path}")


if __name__ == "__main__":
    main()
