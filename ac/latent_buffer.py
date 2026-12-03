#!/usr/bin/env python3
"""Offline Latent Replay Buffer with Hindsight Experience Relabeling (HER) for PushT_AC.

Supports:
  1. Zero-copy mmap loading from staged `.npy` arrays (`train/`, `val/` + `norm_stats.json`)
  2. In-memory loading via `from_episodes()` (NumPy arrays or pure-Python nested lists)
  3. Strict anti-leakage guards: rejects all ground-truth simulator keys (`state`,
     `goal_state`, `block_pose`, `coverage`, `coverage_pct`) in inputs and sampled batches.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


FORBIDDEN_GT_KEYS = frozenset(
    {"state", "states", "goal_state", "block_pose", "coverage", "coverage_pct"}
)


@dataclass
class HERConfig:
    """Configuration for offline latent replay sampling and HER goal relabeling."""

    history_frames: int = 1
    action_block: int = 5
    min_goal_offset: int = 5
    max_goal_offset: int = 40
    future_goal_prob: float = 0.8
    final_goal_prob: float = 0.1
    random_goal_prob: float = 0.1
    include_goal_proprio: bool = True
    normalize: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.history_frames <= 0:
            raise ValueError(f"history_frames must be >= 1, got {self.history_frames}.")
        if self.action_block <= 0:
            raise ValueError(f"action_block must be >= 1, got {self.action_block}.")
        if self.min_goal_offset <= 0:
            raise ValueError(f"min_goal_offset must be >= 1, got {self.min_goal_offset}.")
        if self.max_goal_offset < self.min_goal_offset:
            raise ValueError(
                f"max_goal_offset ({self.max_goal_offset}) must be >= min_goal_offset ({self.min_goal_offset})."
            )
        probs = (self.future_goal_prob, self.final_goal_prob, self.random_goal_prob)
        if any(p < 0.0 for p in probs) or sum(probs) <= 0.0:
            raise ValueError(f"HER goal probabilities must be non-negative with positive sum, got {probs}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_no_forbidden_keys(mapping: Mapping[str, Any], context: str) -> None:
    bad = sorted(k for k in mapping.keys() if k in FORBIDDEN_GT_KEYS)
    if bad:
        raise ValueError(f"Anti-leakage violation in {context}: forbidden ground-truth key(s) {bad} present.")


def _py_shape(x: Any) -> tuple[int, ...]:
    if _HAS_NUMPY and isinstance(x, np.ndarray):
        return tuple(int(d) for d in x.shape)
    dims: list[int] = []
    cur = x
    while isinstance(cur, (list, tuple)):
        dims.append(len(cur))
        cur = cur[0] if cur else []
    return tuple(dims)


def _to_py_nested(x: Any) -> Any:
    if _HAS_NUMPY and isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [_to_py_nested(v) for v in x]
    return float(x)


def _compute_norm_stats_from_py(
    episodes: Sequence[dict[str, Any]],
    eps: float,
) -> dict[str, list[float]]:
    act_dim = len(episodes[0]["actions"][0])
    prop_dim = len(episodes[0]["proprios"][0])

    act_sum = [0.0] * act_dim
    act_sq = [0.0] * act_dim
    act_cnt = 0

    prop_sum = [0.0] * prop_dim
    prop_sq = [0.0] * prop_dim
    prop_cnt = 0

    for ep in episodes:
        for row in ep["actions"]:
            for j, val in enumerate(row):
                f = float(val)
                if math.isfinite(f):
                    act_sum[j] += f
                    act_sq[j] += f * f
            act_cnt += 1
        for row in ep["proprios"]:
            for j, val in enumerate(row):
                f = float(val)
                if math.isfinite(f):
                    prop_sum[j] += f
                    prop_sq[j] += f * f
            prop_cnt += 1

    act_mean = [s / max(act_cnt, 1) for s in act_sum]
    act_std = [
        max(math.sqrt(max(sq / max(act_cnt, 1) - m * m, 0.0)), eps)
        for m, sq in zip(act_mean, act_sq)
    ]
    prop_mean = [s / max(prop_cnt, 1) for s in prop_sum]
    prop_std = [
        max(math.sqrt(max(sq / max(prop_cnt, 1) - m * m, 0.0)), eps)
        for m, sq in zip(prop_mean, prop_sq)
    ]
    return {
        "action_mean": act_mean,
        "action_std": act_std,
        "proprio_mean": prop_mean,
        "proprio_std": prop_std,
    }


def _compute_norm_stats_from_numpy(
    actions_flat: Any,
    proprios_flat: Any,
    eps: float,
) -> dict[str, list[float]]:
    act_arr = np.asarray(actions_flat, dtype=np.float64)
    prop_arr = np.asarray(proprios_flat, dtype=np.float64)
    act_mean = np.nan_to_num(np.nanmean(act_arr, axis=0), nan=0.0)
    act_std = np.maximum(np.nan_to_num(np.nanstd(act_arr, axis=0), nan=1.0), eps)
    prop_mean = np.nan_to_num(np.nanmean(prop_arr, axis=0), nan=0.0)
    prop_std = np.maximum(np.nan_to_num(np.nanstd(prop_arr, axis=0), nan=1.0), eps)
    return {
        "action_mean": act_mean.astype(np.float64).tolist(),
        "action_std": act_std.astype(np.float64).tolist(),
        "proprio_mean": prop_mean.astype(np.float64).tolist(),
        "proprio_std": prop_std.astype(np.float64).tolist(),
    }


class OfflineLatentReplayBuffer:
    """Offline latent replay buffer with Hindsight Experience Relabeling (HER) and anti-leak checks."""

    def __init__(
        self,
        *,
        backend: str,
        config: HERConfig,
        norm_stats: dict[str, list[float]],
        slots_arr: Any = None,
        actions_arr: Any = None,
        proprios_arr: Any = None,
        ep_starts: Sequence[int] = (),
        ep_lengths: Sequence[int] = (),
        py_episodes: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.backend = backend
        self.config = config
        self.norm_stats = {
            "action_mean": [float(v) for v in norm_stats["action_mean"]],
            "action_std": [max(float(v), config.eps) for v in norm_stats["action_std"]],
            "proprio_mean": [float(v) for v in norm_stats["proprio_mean"]],
            "proprio_std": [max(float(v), config.eps) for v in norm_stats["proprio_std"]],
        }
        self._slots_arr = slots_arr
        self._actions_arr = actions_arr
        self._proprios_arr = proprios_arr
        self._ep_starts = [int(s) for s in ep_starts]
        self._ep_lengths = [int(l) for l in ep_lengths]
        self._py_episodes = list(py_episodes)

        if backend == "numpy":
            self._ep_starts_np = np.asarray(self._ep_starts, dtype=np.int64)
            self._ep_lengths_np = np.asarray(self._ep_lengths, dtype=np.int64)
            self._act_mean_chunk = np.tile(
                np.asarray(self.norm_stats["action_mean"], dtype=np.float32), config.action_block
            )
            self._act_std_chunk = np.tile(
                np.asarray(self.norm_stats["action_std"], dtype=np.float32), config.action_block
            )
            self._prop_mean_np = np.asarray(self.norm_stats["proprio_mean"], dtype=np.float32)
            self._prop_std_np = np.asarray(self.norm_stats["proprio_std"], dtype=np.float32)

        self._valid_ep_indices, self._valid_t_indices = self._build_transition_index()
        if len(self._valid_t_indices) == 0:
            raise ValueError(
                "No valid transitions found for configured history_frames="
                f"{config.history_frames} and action_block={config.action_block}."
            )

    @property
    def num_episodes(self) -> int:
        return len(self._ep_lengths) if self.backend == "numpy" else len(self._py_episodes)

    @property
    def num_transitions(self) -> int:
        return len(self._valid_t_indices)

    def _build_transition_index(self) -> tuple[Any, Any]:
        cfg = self.config
        min_t = (cfg.history_frames - 1) * cfg.action_block
        ep_list: list[int] = []
        t_list: list[int] = []
        lengths = self._ep_lengths if self.backend == "numpy" else [len(ep["slots"]) for ep in self._py_episodes]
        for ep_idx, ep_len in enumerate(lengths):
            max_t = ep_len - 1 - cfg.action_block
            if max_t < min_t:
                continue
            for t in range(min_t, max_t + 1):
                ep_list.append(ep_idx)
                t_list.append(t)

        if self.backend == "numpy" and _HAS_NUMPY:
            return np.asarray(ep_list, dtype=np.int64), np.asarray(t_list, dtype=np.int64)
        return ep_list, t_list

    @classmethod
    def from_mmap_dir(
        cls,
        split_dir: str | Path,
        norm_stats_path: str | Path | None = None,
        config: HERConfig | None = None,
        mmap: bool = True,
    ) -> "OfflineLatentReplayBuffer":
        """Load packed `(slots, actions, proprios, ep_starts, ep_lengths)` from disk."""
        if not _HAS_NUMPY:
            raise RuntimeError("from_mmap_dir requires NumPy.")

        sdir = Path(split_dir)
        if not sdir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {sdir}")
        for forbidden in ("state.npy", "states.npy", "goal_state.npy"):
            if (sdir / forbidden).exists():
                raise ValueError(f"Anti-leakage violation: forbidden file {forbidden} inside {sdir}.")

        mmap_mode = "r" if mmap else None
        slots_arr = np.load(sdir / "slots.npy", mmap_mode=mmap_mode)
        actions_arr = np.load(sdir / "actions.npy", mmap_mode=mmap_mode)
        proprios_arr = np.load(sdir / "proprios.npy", mmap_mode=mmap_mode)
        ep_starts = np.load(sdir / "ep_starts.npy")
        ep_lengths = np.load(sdir / "ep_lengths.npy")

        cfg = config or HERConfig()
        stats_path = Path(norm_stats_path) if norm_stats_path is not None else (sdir.parent / "norm_stats.json")
        if stats_path.exists():
            norm_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        else:
            norm_stats = _compute_norm_stats_from_numpy(actions_arr, proprios_arr, cfg.eps)

        return cls(
            backend="numpy",
            config=cfg,
            norm_stats=norm_stats,
            slots_arr=slots_arr,
            actions_arr=actions_arr,
            proprios_arr=proprios_arr,
            ep_starts=ep_starts.tolist(),
            ep_lengths=ep_lengths.tolist(),
        )

    @classmethod
    def from_episodes(
        cls,
        episodes: Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]],
        config: HERConfig | None = None,
        norm_stats: dict[str, list[float]] | None = None,
    ) -> "OfflineLatentReplayBuffer":
        """Construct buffer from in-memory episode mappings of `{slots, actions, proprios}`."""
        cfg = config or HERConfig()
        ep_seq = list(episodes.values()) if isinstance(episodes, Mapping) else list(episodes)
        if not ep_seq:
            raise ValueError("episodes must not be empty.")

        cleaned_eps: list[dict[str, Any]] = []
        for idx, ep in enumerate(ep_seq):
            _check_no_forbidden_keys(ep, f"episode[{idx}]")
            for req in ("slots", "actions", "proprios"):
                if req not in ep:
                    raise ValueError(f"episode[{idx}] missing required key '{req}'.")
            s_shape = _py_shape(ep["slots"])
            a_shape = _py_shape(ep["actions"])
            p_shape = _py_shape(ep["proprios"])
            if len(s_shape) != 3 or len(a_shape) != 2 or len(p_shape) != 2:
                raise ValueError(
                    f"episode[{idx}] bad shapes: slots={s_shape}, actions={a_shape}, proprios={p_shape}."
                )
            if not (s_shape[0] == a_shape[0] == p_shape[0]):
                raise ValueError(
                    f"episode[{idx}] length mismatch: slots={s_shape[0]}, actions={a_shape[0]}, proprios={p_shape[0]}."
                )
            cleaned_eps.append(
                {
                    "slots": ep["slots"],
                    "actions": ep["actions"],
                    "proprios": ep["proprios"],
                }
            )

        if _HAS_NUMPY:
            slots_cat = np.concatenate([np.asarray(e["slots"], dtype=np.float32) for e in cleaned_eps], axis=0)
            actions_cat = np.nan_to_num(
                np.concatenate([np.asarray(e["actions"], dtype=np.float32) for e in cleaned_eps], axis=0),
                nan=0.0,
            )
            proprios_cat = np.nan_to_num(
                np.concatenate([np.asarray(e["proprios"], dtype=np.float32) for e in cleaned_eps], axis=0),
                nan=0.0,
            )
            starts: list[int] = []
            lengths: list[int] = []
            cursor = 0
            for e in cleaned_eps:
                t_len = int(_py_shape(e["slots"])[0])
                starts.append(cursor)
                lengths.append(t_len)
                cursor += t_len
            stats = norm_stats or _compute_norm_stats_from_numpy(actions_cat, proprios_cat, cfg.eps)
            return cls(
                backend="numpy",
                config=cfg,
                norm_stats=stats,
                slots_arr=slots_cat,
                actions_arr=actions_cat,
                proprios_arr=proprios_cat,
                ep_starts=starts,
                ep_lengths=lengths,
            )

        py_eps = [
            {
                "slots": _to_py_nested(e["slots"]),
                "actions": _to_py_nested(e["actions"]),
                "proprios": _to_py_nested(e["proprios"]),
            }
            for e in cleaned_eps
        ]
        stats = norm_stats or _compute_norm_stats_from_py(py_eps, cfg.eps)
        return cls(backend="python", config=cfg, norm_stats=stats, py_episodes=py_eps)

    def _choose_her_goal(
        self,
        ep_idx: int,
        local_t: int,
        ep_len: int,
        rng: random.Random,
    ) -> tuple[int, int, float, int]:
        """Select `(goal_ep_idx, goal_local_t, done, goal_offset)` for a transition."""
        cfg = self.config
        total_p = cfg.future_goal_prob + cfg.final_goal_prob + cfg.random_goal_prob
        u = rng.random() * total_p

        if u < cfg.future_goal_prob:
            lo = local_t + cfg.min_goal_offset
            hi = min(ep_len - 1, local_t + cfg.max_goal_offset)
            goal_t = (ep_len - 1) if lo > hi else rng.randint(lo, hi)
            done = 1.0 if (local_t + cfg.action_block >= goal_t) else 0.0
            return ep_idx, goal_t, done, goal_t - local_t

        if u < cfg.future_goal_prob + cfg.final_goal_prob or self.num_episodes <= 1:
            goal_t = ep_len - 1
            done = 1.0 if (local_t + cfg.action_block >= goal_t) else 0.0
            return ep_idx, goal_t, done, goal_t - local_t

        # Cross-episode random goal
        other_ep = rng.randrange(self.num_episodes - 1)
        if other_ep >= ep_idx:
            other_ep += 1
        other_len = (
            self._ep_lengths[other_ep] if self.backend == "numpy" else len(self._py_episodes[other_ep]["slots"])
        )
        goal_t = rng.randrange(other_len)
        return other_ep, goal_t, 0.0, -1

    def sample_batch(
        self,
        batch_size: int,
        rng: Any = None,
        as_torch: bool = False,
        device: Any = None,
    ) -> dict[str, Any]:
        """Sample a HER-relabeled transition batch cleanly free of ground-truth state."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        cfg = self.config
        py_rng = rng if isinstance(rng, random.Random) else random.Random(
            int(rng) if isinstance(rng, int) else None
        )

        n_trans = self.num_transitions
        h_frames = cfg.history_frames
        act_blk = cfg.action_block

        if self.backend == "numpy" and _HAS_NUMPY:
            act_chunk_dim = act_blk * int(self._actions_arr.shape[1])

            if isinstance(rng, np.random.Generator):
                np_rng = rng
            elif isinstance(rng, random.Random):
                np_rng = np.random.default_rng(rng.randrange(2**31 - 1))
            elif isinstance(rng, int):
                np_rng = np.random.default_rng(rng)
            else:
                np_rng = np.random.default_rng()

            sample_ids = np_rng.integers(0, n_trans, size=batch_size)
            ep_idx = self._valid_ep_indices[sample_ids]
            local_t = self._valid_t_indices[sample_ids]
            ep_start = self._ep_starts_np[ep_idx]
            ep_len = self._ep_lengths_np[ep_idx]

            frame_offsets = -np.arange(h_frames - 1, -1, -1, dtype=np.int64) * act_blk
            g_indices = ep_start[:, None] + local_t[:, None] + frame_offsets[None, :]
            a_offsets = np.arange(act_blk, dtype=np.int64)[None, None, :]
            a_indices = g_indices[:, :, None] + a_offsets

            z_hist = np.asarray(self._slots_arr[g_indices], dtype=np.float32)
            p_hist = np.asarray(self._proprios_arr[g_indices], dtype=np.float32)
            a_hist = np.asarray(self._actions_arr[a_indices], dtype=np.float32).reshape(
                batch_size, h_frames, act_chunk_dim
            )

            next_g_idx = ep_start + local_t + act_blk
            z_next = np.asarray(self._slots_arr[next_g_idx], dtype=np.float32)
            p_next = np.asarray(self._proprios_arr[next_g_idx], dtype=np.float32)

            total_p = cfg.future_goal_prob + cfg.final_goal_prob + cfg.random_goal_prob
            u = np_rng.random(batch_size) * total_p
            is_future = u < cfg.future_goal_prob
            is_final = (~is_future) & (
                (u < cfg.future_goal_prob + cfg.final_goal_prob) | (self.num_episodes <= 1)
            )
            is_random = ~(is_future | is_final)

            lo = local_t + cfg.min_goal_offset
            hi = np.minimum(ep_len - 1, local_t + cfg.max_goal_offset)
            span = np.maximum(hi - lo + 1, 1)
            rand_off = np.minimum((np_rng.random(batch_size) * span).astype(np.int64), span - 1)
            fut_t = np.where(lo > hi, ep_len - 1, lo + rand_off)

            if self.num_episodes > 1:
                raw_other = np_rng.integers(0, self.num_episodes - 1, size=batch_size)
                other_ep = np.where(raw_other >= ep_idx, raw_other + 1, raw_other)
                other_len = self._ep_lengths_np[other_ep]
                rand_t = np.minimum(
                    (np_rng.random(batch_size) * other_len).astype(np.int64),
                    np.maximum(other_len - 1, 0),
                )
            else:
                other_ep = ep_idx
                rand_t = ep_len - 1

            g_ep = np.where(is_random, other_ep, ep_idx)
            g_local_t = np.where(is_future, fut_t, np.where(is_final, ep_len - 1, rand_t))
            goal_g_idx = self._ep_starts_np[g_ep] + g_local_t

            z_goal = np.asarray(self._slots_arr[goal_g_idx], dtype=np.float32)
            p_goal = (
                np.asarray(self._proprios_arr[goal_g_idx], dtype=np.float32)
                if cfg.include_goal_proprio
                else None
            )
            done = np.where(
                is_random, 0.0, np.where(local_t + act_blk >= g_local_t, 1.0, 0.0)
            ).astype(np.float32)
            goal_offset = np.where(is_random, -1, g_local_t - local_t).astype(np.int64)

            if cfg.normalize:
                p_hist = (p_hist - self._prop_mean_np) / self._prop_std_np
                p_next = (p_next - self._prop_mean_np) / self._prop_std_np
                a_hist = (a_hist - self._act_mean_chunk) / self._act_std_chunk
                if p_goal is not None:
                    p_goal = (p_goal - self._prop_mean_np) / self._prop_std_np

            batch: dict[str, Any] = {
                "z_hist": z_hist,
                "z_t": z_hist[:, -1],
                "p_hist": p_hist,
                "p_t": p_hist[:, -1],
                "a_hist": a_hist,
                "a_t": a_hist[:, -1],
                "z_next": z_next,
                "p_next": p_next,
                "z_goal": z_goal,
                "done": done,
                "goal_offset": goal_offset,
            }
            if p_goal is not None:
                batch["p_goal"] = p_goal

            _check_no_forbidden_keys(batch, "sample_batch")

            if as_torch:
                if not _HAS_TORCH:
                    raise RuntimeError("as_torch=True requires PyTorch.")
                return {
                    k: torch.as_tensor(v, device=device)
                    for k, v in batch.items()
                }
            return batch

        # Pure-Python backend
        z_hist_py: list[Any] = []
        p_hist_py: list[Any] = []
        a_hist_py: list[Any] = []
        z_next_py: list[Any] = []
        p_next_py: list[Any] = []
        z_goal_py: list[Any] = []
        p_goal_py: list[Any] = []
        done_py: list[float] = []
        offset_py: list[int] = []

        act_mean = self.norm_stats["action_mean"] * act_blk
        act_std = self.norm_stats["action_std"] * act_blk
        prop_mean = self.norm_stats["proprio_mean"]
        prop_std = self.norm_stats["proprio_std"]

        def _norm_vec(vec: list[float], mean: list[float], std: list[float]) -> list[float]:
            if not cfg.normalize:
                return [float(x) for x in vec]
            return [(float(x) - m) / s for x, m, s in zip(vec, mean, std)]

        for _ in range(batch_size):
            trans_idx = py_rng.randrange(n_trans)
            ep_idx = int(self._valid_ep_indices[trans_idx])
            local_t = int(self._valid_t_indices[trans_idx])
            ep = self._py_episodes[ep_idx]
            ep_len = len(ep["slots"])

            zh_item = []
            ph_item = []
            ah_item = []
            for k in range(h_frames):
                f_t = local_t - (h_frames - 1 - k) * act_blk
                zh_item.append(ep["slots"][f_t])
                ph_item.append(_norm_vec(ep["proprios"][f_t], prop_mean, prop_std))
                chunk: list[float] = []
                for step_a in ep["actions"][f_t : f_t + act_blk]:
                    chunk.extend(float(v) for v in step_a)
                ah_item.append(_norm_vec(chunk, act_mean, act_std))

            z_hist_py.append(zh_item)
            p_hist_py.append(ph_item)
            a_hist_py.append(ah_item)
            z_next_py.append(ep["slots"][local_t + act_blk])
            p_next_py.append(_norm_vec(ep["proprios"][local_t + act_blk], prop_mean, prop_std))

            g_ep, g_t, done_val, g_off = self._choose_her_goal(ep_idx, local_t, ep_len, py_rng)
            g_ep_data = self._py_episodes[g_ep]
            z_goal_py.append(g_ep_data["slots"][g_t])
            if cfg.include_goal_proprio:
                p_goal_py.append(_norm_vec(g_ep_data["proprios"][g_t], prop_mean, prop_std))
            done_py.append(done_val)
            offset_py.append(g_off)

        batch_py: dict[str, Any] = {
            "z_hist": z_hist_py,
            "z_t": [item[-1] for item in z_hist_py],
            "p_hist": p_hist_py,
            "p_t": [item[-1] for item in p_hist_py],
            "a_hist": a_hist_py,
            "a_t": [item[-1] for item in a_hist_py],
            "z_next": z_next_py,
            "p_next": p_next_py,
            "z_goal": z_goal_py,
            "done": done_py,
            "goal_offset": offset_py,
        }
        if cfg.include_goal_proprio:
            batch_py["p_goal"] = p_goal_py

        _check_no_forbidden_keys(batch_py, "sample_batch")
        if as_torch:
            if not _HAS_TORCH:
                raise RuntimeError("as_torch=True requires PyTorch.")
            return {k: torch.as_tensor(v, device=device) for k, v in batch_py.items()}
        return batch_py
