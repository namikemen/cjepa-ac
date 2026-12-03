#!/usr/bin/env python3
"""Exact vectorized GPU Hungarian slot matching for Causal-JEPA (zero CPU sync for S <= 6).

Provides differentiable PyTorch implementations (with float32 internal math for fp16
autocast safety) and pure-Python nested-list fallbacks so local stdlib unit tests run
without requiring PyTorch/NumPy.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

# Cache permutation tables per (num_slots, device_str) for S <= 6
_PERM_CACHE: dict[tuple[int, str], tuple[Any, Any]] = {}


def _is_torch_tensor(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _get_perm_tables(num_slots: int, device: Any) -> tuple[Any, Any]:
    key = (int(num_slots), str(device))
    if key not in _PERM_CACHE:
        perms_list = list(itertools.permutations(range(num_slots)))
        perms_t = torch.tensor(perms_list, dtype=torch.long, device=device)  # (S!, S)
        rows_t = torch.arange(num_slots, dtype=torch.long, device=device)  # (S,)
        _PERM_CACHE[key] = (perms_t, rows_t)
    return _PERM_CACHE[key]


def _py_cost_matrix_2d(
    slots_a: list[list[float]],
    slots_b: list[list[float]],
    cost_type: str,
) -> list[list[float]]:
    s_a = len(slots_a)
    s_b = len(slots_b)
    if s_a != s_b:
        raise ValueError(f"Slot count mismatch: {s_a} vs {s_b}.")
    mat: list[list[float]] = []
    if cost_type == "mse":
        for i in range(s_a):
            row_a = slots_a[i]
            row_costs: list[float] = []
            for j in range(s_b):
                row_b = slots_b[j]
                if len(row_a) != len(row_b):
                    raise ValueError(f"Slot feature dim mismatch: {len(row_a)} vs {len(row_b)}.")
                acc = 0.0
                for a_val, b_val in zip(row_a, row_b):
                    diff = float(a_val) - float(b_val)
                    acc += diff * diff
                row_costs.append(acc)
            mat.append(row_costs)
        return mat
    if cost_type == "cosine":
        norms_a = [max(math.sqrt(sum(float(v) * float(v) for v in r)), 1e-8) for r in slots_a]
        norms_b = [max(math.sqrt(sum(float(v) * float(v) for v in r)), 1e-8) for r in slots_b]
        for i in range(s_a):
            row_a = slots_a[i]
            na = norms_a[i]
            row_costs = []
            for j in range(s_b):
                row_b = slots_b[j]
                nb = norms_b[j]
                if len(row_a) != len(row_b):
                    raise ValueError(f"Slot feature dim mismatch: {len(row_a)} vs {len(row_b)}.")
                dot = sum((float(a_v) / na) * (float(b_v) / nb) for a_v, b_v in zip(row_a, row_b))
                row_costs.append(1.0 - dot)
            mat.append(row_costs)
        return mat
    raise ValueError(f"Unknown cost_type '{cost_type}'. Expected 'mse' or 'cosine'.")


def _py_is_2d_matrix(x: Any) -> bool:
    return (
        isinstance(x, (list, tuple))
        and len(x) > 0
        and isinstance(x[0], (list, tuple))
        and (len(x[0]) == 0 or not isinstance(x[0][0], (list, tuple)))
    )


def _py_pairwise_cost_rec(a: Any, b: Any, cost_type: str) -> Any:
    if _py_is_2d_matrix(a):
        return _py_cost_matrix_2d(a, b, cost_type=cost_type)
    if len(a) != len(b):
        raise ValueError(f"Batch shape mismatch: {len(a)} vs {len(b)}.")
    return [_py_pairwise_cost_rec(sub_a, sub_b, cost_type) for sub_a, sub_b in zip(a, b)]


def pairwise_slot_cost_matrix(slots_a: Any, slots_b: Any, cost_type: str = "mse") -> Any:
    """Compute pairwise slot assignment cost matrix (..., S, S) for slots_a vs slots_b.

    Matches cjepa's hungarian.py cost definition:
      - "mse": sum of squared differences along slot feature dim D
      - "cosine": 1 - cosine_similarity
    """
    if _is_torch_tensor(slots_a) or _is_torch_tensor(slots_b):
        if not (_is_torch_tensor(slots_a) and _is_torch_tensor(slots_b)):
            raise TypeError("slots_a and slots_b must both be torch.Tensor when using PyTorch.")
        if slots_a.shape != slots_b.shape:
            raise ValueError(f"Shape mismatch: slots_a {tuple(slots_a.shape)} vs slots_b {tuple(slots_b.shape)}.")
        if slots_a.ndim < 2:
            raise ValueError(f"Expected >= 2D tensor (..., S, D), got shape {tuple(slots_a.shape)}.")

        a_f = slots_a.float()
        b_f = slots_b.float()
        if cost_type == "mse":
            diff = a_f.unsqueeze(-2) - b_f.unsqueeze(-3)  # (..., S, S, D)
            return (diff * diff).sum(dim=-1)
        if cost_type == "cosine":
            a_norm = F.normalize(a_f, dim=-1, eps=1e-8)
            b_norm = F.normalize(b_f, dim=-1, eps=1e-8)
            return 1.0 - torch.matmul(a_norm, b_norm.transpose(-1, -2))
        raise ValueError(f"Unknown cost_type '{cost_type}'. Expected 'mse' or 'cosine'.")

    return _py_pairwise_cost_rec(slots_a, slots_b, cost_type=cost_type)


def _py_hungarian_2d(mat: list[list[float]]) -> list[int]:
    s = len(mat)
    if s == 0:
        return []
    best_cost = float("inf")
    best_perm: tuple[int, ...] = tuple(range(s))
    for perm in itertools.permutations(range(s)):
        total = 0.0
        for row_i, col_j in enumerate(perm):
            total += float(mat[row_i][col_j])
        if total < best_cost:
            best_cost = total
            best_perm = perm
    return list(best_perm)


def _py_hungarian_rec(cost_matrix: Any) -> Any:
    if _py_is_2d_matrix(cost_matrix):
        return _py_hungarian_2d(cost_matrix)
    return [_py_hungarian_rec(sub) for sub in cost_matrix]


def exact_hungarian_assignment(cost_matrix: Any) -> Any:
    """Return optimal column assignment col_ind (..., S) minimizing sum_i cost[..., i, col_ind[..., i]].

    Uses exact vectorized permutation enumeration on device for S <= 6 (zero CPU sync),
    falling back to scipy.optimize.linear_sum_assignment when S > 6.
    """
    if _is_torch_tensor(cost_matrix):
        if cost_matrix.ndim < 2 or cost_matrix.shape[-1] != cost_matrix.shape[-2]:
            raise ValueError(
                f"Expected square cost_matrix (..., S, S), got shape {tuple(cost_matrix.shape)}."
            )
        num_slots = int(cost_matrix.shape[-1])
        cost_det = cost_matrix.detach().float()

        if num_slots <= 6:
            perms, rows = _get_perm_tables(num_slots, cost_det.device)  # (P, S), (S,)
            perm_costs = cost_det[..., rows.unsqueeze(0), perms].sum(dim=-1)  # (..., P)
            best_perm_idx = perm_costs.argmin(dim=-1)  # (...)
            return perms[best_perm_idx]  # (..., S)

        # Fallback for S > 6
        from scipy.optimize import linear_sum_assignment

        lead_shape = cost_det.shape[:-2]
        flat = cost_det.reshape(-1, num_slots, num_slots).cpu().numpy()
        out_cols = []
        for idx in range(flat.shape[0]):
            _, col_ind = linear_sum_assignment(flat[idx])
            out_cols.append(col_ind)
        import numpy as np

        col_t = torch.from_numpy(np.asarray(out_cols, dtype=np.int64)).to(cost_matrix.device)
        return col_t.reshape(*lead_shape, num_slots)

    return _py_hungarian_rec(cost_matrix)


def _py_gather_slots_rec(slots: Any, col_ind: Any) -> Any:
    if _py_is_2d_matrix(slots):
        return [list(slots[idx]) for idx in col_ind]
    return [_py_gather_slots_rec(s_sub, c_sub) for s_sub, c_sub in zip(slots, col_ind)]


def align_slots_to_reference(
    slots: Any,
    reference: Any,
    cost_type: str = "mse",
    return_indices: bool = False,
) -> Any:
    """Reorder `slots` along the slot axis (-2) so `aligned[..., i, :]` matches `reference[..., i, :]`.

    Preserves gradients back through `slots` via torch.gather.
    """
    cost = pairwise_slot_cost_matrix(reference, slots, cost_type=cost_type)
    col_ind = exact_hungarian_assignment(cost)

    if _is_torch_tensor(slots):
        gather_idx = col_ind.unsqueeze(-1).expand_as(slots)
        aligned = torch.gather(slots, dim=-2, index=gather_idx)
    else:
        aligned = _py_gather_slots_rec(slots, col_ind)

    if return_indices:
        return aligned, col_ind
    return aligned


def _py_sq_dist_rec(a: Any, b: Any, normalize_by_dim: bool) -> Any:
    if _py_is_2d_matrix(a):
        out: list[float] = []
        for row_a, row_b in zip(a, b):
            s = sum((float(x) - float(y)) ** 2 for x, y in zip(row_a, row_b))
            if normalize_by_dim and len(row_a) > 0:
                s /= float(len(row_a))
            out.append(s)
        return out
    return [_py_sq_dist_rec(sa, sb, normalize_by_dim) for sa, sb in zip(a, b)]


def matched_slot_squared_distances(
    z_pred: Any,
    z_goal: Any,
    cost_type: str = "mse",
    normalize_by_dim: bool = False,
    return_indices: bool = False,
) -> Any:
    """Compute per-slot squared L2 distance ||z_pred[..., s, :] - z_goal[..., pi(s), :]||_2^2.

    Returns shape (..., S) matching the slot ordering of `z_pred`.
    When `normalize_by_dim=True`, divides by feature dimension D (mean per coordinate).
    """
    aligned_goal, col_ind = align_slots_to_reference(
        slots=z_goal,
        reference=z_pred,
        cost_type=cost_type,
        return_indices=True,
    )
    if _is_torch_tensor(z_pred):
        diff = z_pred.float() - aligned_goal.float()
        sq = diff * diff
        sq_dist = sq.mean(dim=-1) if normalize_by_dim else sq.sum(dim=-1)
    else:
        sq_dist = _py_sq_dist_rec(z_pred, aligned_goal, normalize_by_dim=normalize_by_dim)

    if return_indices:
        return sq_dist, col_ind
    return sq_dist
