#!/usr/bin/env python3
"""Interaction-Sensitive Latent Distance Reward (r_IS-dist) for Causal-JEPA.

Computes:
    r_IS-dist(z_t, a_t, z_{t+1}; z_goal) = - sum_{s=1}^S w_s(z_t, a_t) ||z_{t+1,s} - z_{g,s}||_2^2

with:
  - Exact Hungarian slot alignment (GPU-vectorized for S <= 6, zero CPU sync)
  - Permutation-invariant alignment across (z_t, z_{t+1}, z_goal)
  - Clean switch between 'is_dist' and 'uniform_dist' (w_s = 1/S)
  - Optional potential-based reward shaping: gamma * Phi(z_{t+1}) - Phi(z_t)
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass
from typing import Any

from .hungarian_gpu import align_slots_to_reference, matched_slot_squared_distances

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _is_torch_tensor(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _is_numpy_array(x: Any) -> bool:
    return type(x).__module__.startswith("numpy") and hasattr(x, "ndim")


@dataclass
class LatentRewardConfig:
    """Configuration for Interaction-Sensitive Latent Distance Reward."""

    mode: str = "is_dist"  # "is_dist" | "uniform_dist"
    use_hungarian: bool = True
    align_next_to_curr: bool = True
    cost_type: str = "mse"
    normalize_by_dim: bool = False
    potential_shaping: bool = False
    gamma: float = 0.99
    reward_scale: float = 1.0
    layer_mode: str = "last"  # "last" | "last_2" | "mean_all"
    aux_mode: str = "action_proprio"  # "action_proprio" | "action_only" | "proprio_only"
    direction: str = "future_to_aux"  # "future_to_aux" | "aux_to_visual" | "both"
    norm_mode: str = "l1"  # "l1" | "softmax"
    sharpness_power: float = 1.0
    temperature: float = 1.0
    eps: float = 1e-12

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def predict_with_attention(
    predictor: Any,
    history_embed: Any,
    no_grad: bool = True,
) -> tuple[Any, list[Any]]:
    """Run MaskedSlotPredictor unmasked inference forward pass and return layer attentions.

    Mirrors MaskedSlotPredictor.inference in cjepa/src/cjepa_predictor.py so it works
    cleanly for any history_frames (e.g., 1, 2, or 3) without masked-slot bias.
    Returns (pred_future: (B, T_pred, S_total, D), attn_weights_list).
    """
    if not _HAS_TORCH:
        raise RuntimeError("predict_with_attention requires PyTorch.")

    ctx = torch.no_grad() if no_grad else contextlib.nullcontext()
    with ctx:
        bsz, t_hist, n_slots, d_slot = history_embed.shape
        t_pred = int(predictor.pred_frames)
        t_total = t_hist + t_pred
        inf_time_pos = predictor.time_pos_embed[:, -t_total:, :, :]

        anchors = history_embed[:, 0, :, :]
        anchor_queries = predictor.id_projector(anchors)

        input_history = history_embed + inf_time_pos[:, :t_hist, :, :]
        tokens_grid = predictor.mask_token.expand(bsz, t_pred, n_slots, d_slot)
        pos_grid = inf_time_pos[:, t_hist:t_total, :, :].expand(bsz, t_pred, n_slots, d_slot)
        anchor_grid = anchor_queries.unsqueeze(1).expand(bsz, t_pred, n_slots, d_slot)
        input_future = tokens_grid + pos_grid + anchor_grid
        full_input = torch.cat([input_history, input_future], dim=1)

        x_flat = full_input.reshape(bsz, t_total * n_slots, d_slot)
        out_flat, attn_weights_list = predictor.transformer(x_flat, return_attention=True)
        out = out_flat.reshape(bsz, t_total, n_slots, d_slot)
        out = predictor.to_out(out)
        pred_future = out[:, t_hist:, :, :]
        return pred_future, list(attn_weights_list)


def _select_aux_indices(num_total_slots: int, num_visual_slots: int, aux_mode: str) -> list[int]:
    if num_visual_slots >= num_total_slots:
        raise ValueError(
            f"Expected auxiliary tokens: num_total_slots ({num_total_slots}) > num_visual_slots ({num_visual_slots})."
        )
    has_two_aux = (num_total_slots - 2) >= num_visual_slots
    if aux_mode == "action_proprio":
        return [num_total_slots - 2, num_total_slots - 1] if has_two_aux else [num_total_slots - 1]
    if aux_mode == "action_only":
        return [num_total_slots - 1]
    if aux_mode == "proprio_only":
        if not has_two_aux:
            raise ValueError(
                f"aux_mode='proprio_only' requires >=2 aux tokens (got total={num_total_slots}, visual={num_visual_slots})."
            )
        return [num_total_slots - 2]
    raise ValueError(f"Unknown aux_mode '{aux_mode}'. Expected 'action_proprio', 'action_only', or 'proprio_only'.")


def _select_layers(attn_weights: Any, layer_mode: str) -> list[Any]:
    is_layer_list = (
        isinstance(attn_weights, (list, tuple))
        and len(attn_weights) > 0
        and (_is_torch_tensor(attn_weights[0]) or _is_numpy_array(attn_weights[0]) or _is_py_3d(attn_weights[0]))
    )
    layers = list(attn_weights) if is_layer_list else [attn_weights]
    if not layers:
        raise ValueError("attn_weights cannot be empty.")

    if layer_mode == "last":
        return [layers[-1]]
    if layer_mode == "last_2":
        return layers[-2:] if len(layers) >= 2 else layers
    if layer_mode == "mean_all":
        return layers
    raise ValueError(f"Unknown layer_mode '{layer_mode}'. Expected 'last', 'last_2', or 'mean_all'.")


def _is_py_3d(x: Any) -> bool:
    return (
        isinstance(x, (list, tuple))
        and len(x) > 0
        and isinstance(x[0], (list, tuple))
        and len(x[0]) > 0
        and isinstance(x[0][0], (list, tuple))
        and (len(x[0][0]) == 0 or not isinstance(x[0][0][0], (list, tuple)))
    )


def _normalize_weights_torch(
    raw: Any,
    num_visual_slots: int,
    norm_mode: str,
    sharpness_power: float,
    temperature: float,
    eps: float,
) -> Any:
    raw_f = raw.float().clamp(min=0.0)
    if norm_mode == "l1":
        if sharpness_power != 1.0:
            raw_f = raw_f.pow(float(sharpness_power))
        denom = raw_f.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(raw_f, 1.0 / float(num_visual_slots))
        return torch.where(denom > eps, raw_f / denom.clamp(min=eps), uniform)
    if norm_mode == "softmax":
        temp = max(float(temperature), eps)
        scaled = raw_f.pow(float(sharpness_power)) if sharpness_power != 1.0 else raw_f
        return torch.softmax(scaled / temp, dim=-1)
    raise ValueError(f"Unknown norm_mode '{norm_mode}'. Expected 'l1' or 'softmax'.")


def _normalize_weights_py(
    raw_rows: list[list[float]],
    num_visual_slots: int,
    norm_mode: str,
    sharpness_power: float,
    temperature: float,
    eps: float,
) -> list[list[float]]:
    out: list[list[float]] = []
    for row in raw_rows:
        pos = [max(float(v), 0.0) for v in row]
        if sharpness_power != 1.0:
            pos = [v ** float(sharpness_power) for v in pos]
        if norm_mode == "l1":
            total = sum(pos)
            if total > eps and math.isfinite(total):
                out.append([v / total for v in pos])
            else:
                out.append([1.0 / float(num_visual_slots)] * num_visual_slots)
        elif norm_mode == "softmax":
            temp = max(float(temperature), eps)
            logits = [v / temp for v in pos]
            max_l = max(logits)
            exps = [math.exp(l - max_l) for l in logits]
            s_exp = sum(exps)
            if s_exp > eps and math.isfinite(s_exp):
                out.append([e / s_exp for e in exps])
            else:
                out.append([1.0 / float(num_visual_slots)] * num_visual_slots)
        else:
            raise ValueError(f"Unknown norm_mode '{norm_mode}'. Expected 'l1' or 'softmax'.")
    return out


def compute_interaction_weights(
    attn_weights: Any,
    total_frames: int,
    num_total_slots: int = 6,
    num_visual_slots: int = 4,
    history_frames: int = 3,
    layer_mode: str = "last",
    aux_mode: str = "action_proprio",
    direction: str = "future_to_aux",
    norm_mode: str = "l1",
    sharpness_power: float = 1.0,
    temperature: float = 1.0,
    eps: float = 1e-12,
) -> Any:
    """Extract normalized interaction-sensitivity weights w_s (B, S) from C-JEPA attention.

    Supports single 3D (B, L, L) or list of layer attention matrices in PyTorch, NumPy,
    or pure-Python nested lists. Always normalizes weights to sum to 1.0 across S slots.
    """
    if total_frames <= 0 or num_total_slots <= 0 or num_visual_slots <= 0:
        raise ValueError("Frame and slot counts must be positive.")
    if history_frames <= 0 or history_frames >= total_frames:
        raise ValueError(
            f"history_frames ({history_frames}) must satisfy 0 < history_frames < total_frames ({total_frames})."
        )
    if direction not in ("future_to_aux", "aux_to_visual", "both"):
        raise ValueError(f"Unknown direction '{direction}'. Expected 'future_to_aux', 'aux_to_visual', or 'both'.")

    aux_indices = _select_aux_indices(num_total_slots, num_visual_slots, aux_mode)
    layers = _select_layers(attn_weights, layer_mode)
    expected_len = total_frames * num_total_slots

    if _is_torch_tensor(layers[0]):
        stacked = torch.stack([l.float() for l in layers], dim=0).mean(dim=0)  # (B, L, L)
        if stacked.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, L, L), got shape {tuple(stacked.shape)}.")
        bsz, seq_q, seq_k = stacked.shape
        if seq_q != expected_len or seq_k != expected_len:
            raise ValueError(f"Expected sequence length {expected_len}, got ({seq_q}, {seq_k}).")

        attn_5d = stacked.reshape(bsz, total_frames, num_total_slots, total_frames, num_total_slots)
        aux_idx_t = torch.tensor(aux_indices, device=stacked.device, dtype=torch.long)

        def _f2a() -> Any:
            sl = attn_5d[:, history_frames, :num_visual_slots, :history_frames, :]
            sl = sl.index_select(dim=-1, index=aux_idx_t)  # (B, S, T_hist, n_aux)
            return sl.mean(dim=(-2, -1)).clamp(min=0.0)

        def _a2v() -> Any:
            sl = attn_5d[:, :history_frames, :, : history_frames + 1, :num_visual_slots]
            sl = sl.index_select(dim=2, index=aux_idx_t)  # (B, T_hist, n_aux, T_hist+1, S)
            return sl.mean(dim=(1, 2, 3)).clamp(min=0.0)

        if direction == "future_to_aux":
            raw = _f2a()
        elif direction == "aux_to_visual":
            raw = _a2v()
        else:
            u1 = _normalize_weights_torch(_f2a(), num_visual_slots, "l1", 1.0, 1.0, eps)
            u2 = _normalize_weights_torch(_a2v(), num_visual_slots, "l1", 1.0, 1.0, eps)
            raw = 0.5 * (u1 + u2)

        return _normalize_weights_torch(
            raw, num_visual_slots, norm_mode=norm_mode, sharpness_power=sharpness_power, temperature=temperature, eps=eps
        )

    # Convert NumPy layers (if any) cleanly to nested lists or process in NumPy
    if _is_numpy_array(layers[0]):
        import numpy as np

        arr = np.mean([np.asarray(l, dtype=np.float64) for l in layers], axis=0)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D array (B, L, L), got shape {arr.shape}.")
        bsz, seq_q, seq_k = arr.shape
        if seq_q != expected_len or seq_k != expected_len:
            raise ValueError(f"Expected sequence length {expected_len}, got ({seq_q}, {seq_k}).")
        attn_5d = arr.reshape(bsz, total_frames, num_total_slots, total_frames, num_total_slots)

        def _np_norm_l1(r: Any) -> Any:
            denom = r.sum(axis=-1, keepdims=True)
            uni = np.full_like(r, 1.0 / float(num_visual_slots))
            return np.where(denom > eps, r / np.maximum(denom, eps), uni)

        raw_f2a = np.maximum(
            attn_5d[:, history_frames, :num_visual_slots, :history_frames, :][..., aux_indices].mean(axis=(-2, -1)),
            0.0,
        )
        raw_a2v = np.maximum(
            attn_5d[:, :history_frames, aux_indices, : history_frames + 1, :num_visual_slots].mean(axis=(1, 2, 3)),
            0.0,
        )
        if direction == "future_to_aux":
            raw_np = raw_f2a
        elif direction == "aux_to_visual":
            raw_np = raw_a2v
        else:
            raw_np = 0.5 * (_np_norm_l1(raw_f2a) + _np_norm_l1(raw_a2v))

        pos = np.maximum(raw_np, 0.0)
        if sharpness_power != 1.0:
            pos = np.power(pos, float(sharpness_power))
        if norm_mode == "l1":
            return _np_norm_l1(pos)
        if norm_mode == "softmax":
            temp = max(float(temperature), eps)
            logits = pos / temp
            logits = logits - logits.max(axis=-1, keepdims=True)
            exps = np.exp(logits)
            return exps / np.maximum(exps.sum(axis=-1, keepdims=True), eps)
        raise ValueError(f"Unknown norm_mode '{norm_mode}'. Expected 'l1' or 'softmax'.")

    # Pure-Python nested list path
    bsz = len(layers[0])
    for l in layers:
        if len(l) != bsz:
            raise ValueError("All layers must have identical batch size.")

    raw_f2a_py: list[list[float]] = []
    raw_a2v_py: list[list[float]] = []
    n_layers = float(len(layers))

    for b in range(bsz):
        # Average attention matrix across selected layers
        avg_mat = [[0.0] * expected_len for _ in range(expected_len)]
        for layer in layers:
            mat = layer[b]
            if len(mat) != expected_len:
                raise ValueError(f"Expected sequence length {expected_len}, got {len(mat)}.")
            for r_idx in range(expected_len):
                row_vals = mat[r_idx]
                if len(row_vals) != expected_len:
                    raise ValueError(f"Expected row length {expected_len}, got {len(row_vals)}.")
                dst_row = avg_mat[r_idx]
                for c_idx in range(expected_len):
                    dst_row[c_idx] += float(row_vals[c_idx]) / n_layers

        f2a_b: list[float] = []
        for s in range(num_visual_slots):
            q_flat = history_frames * num_total_slots + s
            q_row = avg_mat[q_flat]
            acc = 0.0
            cnt = 0
            for t_k in range(history_frames):
                base_k = t_k * num_total_slots
                for p_aux in aux_indices:
                    acc += q_row[base_k + p_aux]
                    cnt += 1
            f2a_b.append(max(acc / max(cnt, 1), 0.0))
        raw_f2a_py.append(f2a_b)

        a2v_b: list[float] = []
        for s in range(num_visual_slots):
            acc = 0.0
            cnt = 0
            for t_q in range(history_frames):
                base_q = t_q * num_total_slots
                for p_aux in aux_indices:
                    q_row = avg_mat[base_q + p_aux]
                    for t_k in range(history_frames + 1):
                        acc += q_row[t_k * num_total_slots + s]
                        cnt += 1
            a2v_b.append(max(acc / max(cnt, 1), 0.0))
        raw_a2v_py.append(a2v_b)

    if direction == "future_to_aux":
        raw_py = raw_f2a_py
    elif direction == "aux_to_visual":
        raw_py = raw_a2v_py
    else:
        u1_py = _normalize_weights_py(raw_f2a_py, num_visual_slots, "l1", 1.0, 1.0, eps)
        u2_py = _normalize_weights_py(raw_a2v_py, num_visual_slots, "l1", 1.0, 1.0, eps)
        raw_py = [[0.5 * (a + b) for a, b in zip(r1, r2)] for r1, r2 in zip(u1_py, u2_py)]

    return _normalize_weights_py(
        raw_py, num_visual_slots, norm_mode=norm_mode, sharpness_power=sharpness_power, temperature=temperature, eps=eps
    )


def _py_unaligned_sq_dist(a: list[list[list[float]]], b: list[list[list[float]]], normalize_by_dim: bool) -> list[list[float]]:
    out: list[list[float]] = []
    for batch_a, batch_b in zip(a, b):
        row_out: list[float] = []
        for sa, sb in zip(batch_a, batch_b):
            val = sum((float(x) - float(y)) ** 2 for x, y in zip(sa, sb))
            if normalize_by_dim and len(sa) > 0:
                val /= float(len(sa))
            row_out.append(val)
        out.append(row_out)
    return out


class InteractionSensitiveLatentReward:
    """Computes Interaction-Sensitive Latent Distance Reward (r_IS-dist) and ablations."""

    def __init__(self, config: LatentRewardConfig | None = None):
        self.config = config or LatentRewardConfig()
        if self.config.mode not in ("is_dist", "uniform_dist"):
            raise ValueError(f"Unknown mode '{self.config.mode}'. Expected 'is_dist' or 'uniform_dist'.")

    def _slot_distances(self, z_pred: Any, z_goal: Any) -> Any:
        if self.config.use_hungarian:
            return matched_slot_squared_distances(
                z_pred=z_pred,
                z_goal=z_goal,
                cost_type=self.config.cost_type,
                normalize_by_dim=self.config.normalize_by_dim,
            )
        if _is_torch_tensor(z_pred):
            diff = z_pred.float() - z_goal.float()
            sq = diff * diff
            return sq.mean(dim=-1) if self.config.normalize_by_dim else sq.sum(dim=-1)
        return _py_unaligned_sq_dist(z_pred, z_goal, self.config.normalize_by_dim)

    def _resolve_weights_torch(self, weights: Any, bsz: int, n_slots: int, device: Any) -> Any:
        uniform = torch.full((bsz, n_slots), 1.0 / float(n_slots), device=device, dtype=torch.float32)
        if self.config.mode == "uniform_dist" or weights is None:
            return uniform
        w_f = weights.float().clamp(min=0.0)
        denom = w_f.sum(dim=-1, keepdim=True)
        return torch.where(denom > self.config.eps, w_f / denom.clamp(min=self.config.eps), uniform)

    def _resolve_weights_py(self, weights: Any, bsz: int, n_slots: int) -> list[list[float]]:
        uniform_row = [1.0 / float(n_slots)] * n_slots
        if self.config.mode == "uniform_dist" or weights is None:
            return [list(uniform_row) for _ in range(bsz)]
        out: list[list[float]] = []
        for row in weights:
            pos = [max(float(v), 0.0) for v in row]
            total = sum(pos)
            if total > self.config.eps and math.isfinite(total):
                out.append([v / total for v in pos])
            else:
                out.append(list(uniform_row))
        return out

    def compute_reward_from_weights(
        self,
        z_next: Any,
        z_goal: Any,
        weights: Any = None,
        z_curr: Any = None,
    ) -> dict[str, Any]:
        """Compute step-wise r_IS-dist (or uniform/potential-shaped ablation) given w_s."""
        cfg = self.config

        if _is_torch_tensor(z_next):
            squeeze_batch = z_next.ndim == 2
            z_next_b = z_next.unsqueeze(0) if squeeze_batch else z_next
            z_goal_b = z_goal.unsqueeze(0) if z_goal.ndim == 2 else z_goal
            z_curr_b = (z_curr.unsqueeze(0) if z_curr.ndim == 2 else z_curr) if z_curr is not None else None
            w_b = (weights.unsqueeze(0) if weights.ndim == 1 else weights) if weights is not None else None

            bsz, n_slots, _ = z_next_b.shape
            w_norm = self._resolve_weights_torch(w_b, bsz, n_slots, z_next_b.device)

            if cfg.use_hungarian and cfg.align_next_to_curr and z_curr_b is not None:
                z_next_aligned = align_slots_to_reference(
                    slots=z_next_b,
                    reference=z_curr_b,
                    cost_type=cfg.cost_type,
                )
            else:
                z_next_aligned = z_next_b

            per_slot_sq_dist = self._slot_distances(z_next_aligned, z_goal_b)  # (B, S) float32
            weighted_dist = (w_norm * per_slot_sq_dist).sum(dim=-1)  # (B,)
            phi_next = -float(cfg.reward_scale) * weighted_dist

            result: dict[str, Any] = {
                "weights": w_norm.squeeze(0) if squeeze_batch else w_norm,
                "per_slot_sq_dist": per_slot_sq_dist.squeeze(0) if squeeze_batch else per_slot_sq_dist,
                "weighted_dist": weighted_dist.squeeze(0) if squeeze_batch else weighted_dist,
                "phi_next": phi_next.squeeze(0) if squeeze_batch else phi_next,
            }

            if cfg.potential_shaping:
                if z_curr_b is None:
                    raise ValueError("z_curr must be provided when potential_shaping=True.")
                curr_sq_dist = self._slot_distances(z_curr_b, z_goal_b)
                curr_weighted_dist = (w_norm * curr_sq_dist).sum(dim=-1)
                phi_curr = -float(cfg.reward_scale) * curr_weighted_dist
                reward = float(cfg.gamma) * phi_next - phi_curr
                result["phi_curr"] = phi_curr.squeeze(0) if squeeze_batch else phi_curr
            else:
                reward = phi_next

            result["reward"] = reward.squeeze(0) if squeeze_batch else reward
            return result

        # Pure-Python nested list path
        squeeze_batch = isinstance(z_next[0][0], (int, float))
        z_next_b = [z_next] if squeeze_batch else list(z_next)
        z_goal_b = [z_goal] if isinstance(z_goal[0][0], (int, float)) else list(z_goal)
        z_curr_b = ([z_curr] if isinstance(z_curr[0][0], (int, float)) else list(z_curr)) if z_curr is not None else None
        w_b = ([weights] if (weights is not None and isinstance(weights[0], (int, float))) else weights)

        bsz = len(z_next_b)
        n_slots = len(z_next_b[0])
        w_norm_py = self._resolve_weights_py(w_b, bsz, n_slots)

        if cfg.use_hungarian and cfg.align_next_to_curr and z_curr_b is not None:
            z_next_aligned_py = align_slots_to_reference(
                slots=z_next_b,
                reference=z_curr_b,
                cost_type=cfg.cost_type,
            )
        else:
            z_next_aligned_py = z_next_b

        sq_dist_py = self._slot_distances(z_next_aligned_py, z_goal_b)
        w_dist_py = [sum(wi * di for wi, di in zip(w_row, d_row)) for w_row, d_row in zip(w_norm_py, sq_dist_py)]
        phi_next_py = [-float(cfg.reward_scale) * wd for wd in w_dist_py]

        out_py: dict[str, Any] = {
            "weights": w_norm_py[0] if squeeze_batch else w_norm_py,
            "per_slot_sq_dist": sq_dist_py[0] if squeeze_batch else sq_dist_py,
            "weighted_dist": w_dist_py[0] if squeeze_batch else w_dist_py,
            "phi_next": phi_next_py[0] if squeeze_batch else phi_next_py,
        }
        if cfg.potential_shaping:
            if z_curr_b is None:
                raise ValueError("z_curr must be provided when potential_shaping=True.")
            curr_sq_py = self._slot_distances(z_curr_b, z_goal_b)
            curr_wd_py = [sum(wi * di for wi, di in zip(w_row, d_row)) for w_row, d_row in zip(w_norm_py, curr_sq_py)]
            phi_curr_py = [-float(cfg.reward_scale) * wd for wd in curr_wd_py]
            rew_py = [float(cfg.gamma) * pn - pc for pn, pc in zip(phi_next_py, phi_curr_py)]
            out_py["phi_curr"] = phi_curr_py[0] if squeeze_batch else phi_curr_py
        else:
            rew_py = phi_next_py

        out_py["reward"] = rew_py[0] if squeeze_batch else rew_py
        return out_py

    def compute_interaction_weights_from_model(
        self,
        world_model: Any,
        z_hist: Any,
        proprio_hist: Any,
        action_hist: Any,
        no_grad: bool = True,
    ) -> tuple[Any, Any, list[Any]]:
        """Encode (z_hist, proprio_hist, action_hist) through CausalWM_AP and extract w_s."""
        if not _HAS_TORCH:
            raise RuntimeError("compute_interaction_weights_from_model requires PyTorch.")

        ctx = torch.no_grad() if no_grad else contextlib.nullcontext()
        with ctx:
            embedding = z_hist.float()
            num_visual_slots = int(z_hist.shape[2])

            if getattr(world_model, "proprio_encoder", None) is not None and proprio_hist is not None:
                p_emb = world_model.proprio_encoder(proprio_hist.float())
                embedding = torch.cat([embedding, p_emb.unsqueeze(2)], dim=2)

            if getattr(world_model, "action_encoder", None) is not None and action_hist is not None:
                a_emb = world_model.action_encoder(action_hist.float())
                embedding = torch.cat([embedding, a_emb.unsqueeze(2)], dim=2)

            pred_future, attn_list = predict_with_attention(
                world_model.predictor, embedding, no_grad=no_grad
            )
            t_hist = int(z_hist.shape[1])
            t_total = t_hist + int(world_model.predictor.pred_frames)
            num_total_slots = int(embedding.shape[2])

            weights = compute_interaction_weights(
                attn_list,
                total_frames=t_total,
                num_total_slots=num_total_slots,
                num_visual_slots=num_visual_slots,
                history_frames=t_hist,
                layer_mode=self.config.layer_mode,
                aux_mode=self.config.aux_mode,
                direction=self.config.direction,
                norm_mode=self.config.norm_mode,
                sharpness_power=self.config.sharpness_power,
                temperature=self.config.temperature,
                eps=self.config.eps,
            )
            return weights, pred_future, attn_list

    def compute_reward_with_model(
        self,
        world_model: Any,
        z_hist: Any,
        proprio_hist: Any,
        action_hist: Any,
        z_next: Any,
        z_goal: Any,
        use_predicted_next: bool = False,
    ) -> dict[str, Any]:
        """Compute r_IS-dist end-to-end using CausalWM_AP for interaction weights w_s."""
        num_visual_slots = int(z_hist.shape[2])
        if self.config.mode == "uniform_dist":
            bsz = int(z_hist.shape[0])
            weights = torch.full(
                (bsz, num_visual_slots),
                1.0 / float(num_visual_slots),
                device=z_hist.device,
                dtype=torch.float32,
            )
            pred_next = None
            if use_predicted_next or z_next is None:
                _, pred_future, _ = self.compute_interaction_weights_from_model(
                    world_model, z_hist, proprio_hist, action_hist, no_grad=True
                )
                pred_next = pred_future[:, 0, :num_visual_slots, :]
        else:
            weights, pred_future, _ = self.compute_interaction_weights_from_model(
                world_model, z_hist, proprio_hist, action_hist, no_grad=True
            )
            pred_next = pred_future[:, 0, :num_visual_slots, :]

        z_next_use = pred_next if (use_predicted_next or z_next is None) else z_next
        return self.compute_reward_from_weights(
            z_next=z_next_use,
            z_goal=z_goal,
            weights=weights,
            z_curr=z_hist[:, -1, :, :],
        )
