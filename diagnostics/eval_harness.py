#!/usr/bin/env python3
"""Unified 5-metric evaluation harness for Push-T (PushT_CEM and PushT_AC).

Provides:
  1. Exact Push-T block polygon overlap coverage (%) vs. goal_state.
  2. Fair CUDA-synchronized per-step and per-decision latency measurement.
  3. Mini-batched evaluation over arbitrary num_eval episodes (works when
     len(episodes_idx) != world.num_envs, unlike stable_worldmodel's built-in
     evaluate_from_dataset).
  4. Consistent logging/serialization of all 5 mandatory Group G23 metrics:
       - success_rate
       - coverage_pct
       - steps_to_success
       - inference_time_ms
       - returned_reward_history
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from shapely.geometry import Polygon as ShapelyPolygon
    from shapely.ops import unary_union as shapely_unary_union

    _HAS_SHAPELY = True
except ImportError:  # pragma: no cover
    ShapelyPolygon = None  # type: ignore[assignment]
    shapely_unary_union = None  # type: ignore[assignment]
    _HAS_SHAPELY = False


# ==============================================================================
# 1. Exact 2D Polygon Geometry & Push-T Coverage (%)
# ==============================================================================


def transform_polygon_2d(
    vertices: Sequence[Sequence[float]],
    cur_pos: Sequence[float],
    cur_angle: float,
    goal_pos: Sequence[float],
    goal_angle: float,
) -> list[tuple[float, float]]:
    """Apply exact rigid 2D transform from current block pose to goal block pose.

    p_goal = goal_pos + R(goal_angle - cur_angle) @ (p_cur - cur_pos)
    """
    d_theta = float(goal_angle) - float(cur_angle)
    cos_t = math.cos(d_theta)
    sin_t = math.sin(d_theta)
    cx, cy = float(cur_pos[0]), float(cur_pos[1])
    gx, gy = float(goal_pos[0]), float(goal_pos[1])

    transformed: list[tuple[float, float]] = []
    for pt in vertices:
        dx = float(pt[0]) - cx
        dy = float(pt[1]) - cy
        nx = gx + cos_t * dx - sin_t * dy
        ny = gy + sin_t * dx + cos_t * dy
        transformed.append((nx, ny))
    return transformed


def _polygon_signed_area(poly: Sequence[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _ensure_ccw(poly: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if _polygon_signed_area(pts) < 0.0:
        pts.reverse()
    return pts


def _clip_convex_polygons(
    subject_poly: Sequence[tuple[float, float]],
    clip_poly: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman polygon clipping for two CCW convex polygons."""
    output = _ensure_ccw(subject_poly)
    clip = _ensure_ccw(clip_poly)
    if len(output) < 3 or len(clip) < 3:
        return []

    def is_inside(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

    def line_intersection(
        p1: tuple[float, float],
        p2: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> tuple[float, float]:
        dc_x, dc_y = a[0] - b[0], a[1] - b[1]
        dp_x, dp_y = p1[0] - p2[0], p1[1] - p2[1]
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = p1[0] * p2[1] - p1[1] * p2[0]
        denom = dc_x * dp_y - dc_y * dp_x
        if abs(denom) < 1e-15:
            return p2
        return ((n1 * dp_x - n2 * dc_x) / denom, (n1 * dp_y - n2 * dc_y) / denom)

    n_clip = len(clip)
    for i in range(n_clip):
        a = clip[i]
        b = clip[(i + 1) % n_clip]
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if is_inside(e, a, b):
                if not is_inside(s, a, b):
                    output.append(line_intersection(s, e, a, b))
                output.append(e)
            elif is_inside(s, a, b):
                output.append(line_intersection(s, e, a, b))
            s = e
    return output


def _convex_union_area_exact(polys: Sequence[Sequence[tuple[float, float]]]) -> float:
    """Exact area of union of a small collection of convex polygons via inclusion-exclusion."""
    cleaned = [_ensure_ccw(p) for p in polys if len(p) >= 3 and abs(_polygon_signed_area([(float(x), float(y)) for x, y in p])) > 1e-12]
    k = len(cleaned)
    if k == 0:
        return 0.0
    if k == 1:
        return abs(_polygon_signed_area(cleaned[0]))

    total_area = 0.0
    for mask in range(1, 1 << k):
        bits = [idx for idx in range(k) if (mask >> idx) & 1]
        inter = cleaned[bits[0]]
        for idx in bits[1:]:
            inter = _clip_convex_polygons(inter, cleaned[idx])
            if len(inter) < 3:
                inter = []
                break
        if len(inter) >= 3:
            area = abs(_polygon_signed_area(inter))
            if len(bits) % 2 == 1:
                total_area += area
            else:
                total_area -= area
    return max(0.0, total_area)


def compute_polygon_union_coverage_pct(
    cur_polys: Sequence[Sequence[Sequence[float]]],
    goal_polys: Sequence[Sequence[Sequence[float]]],
) -> float:
    """Compute percentage of goal union area covered by current polygon union (0..100)."""
    if not cur_polys or not goal_polys:
        return 0.0

    if _HAS_SHAPELY:
        cur_geom_list = []
        for pts in cur_polys:
            if len(pts) >= 3:
                poly = ShapelyPolygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.area > 0:
                    cur_geom_list.append(poly)

        goal_geom_list = []
        for pts in goal_polys:
            if len(pts) >= 3:
                poly = ShapelyPolygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.area > 0:
                    goal_geom_list.append(poly)

        if not cur_geom_list or not goal_geom_list:
            return 0.0

        cur_union = shapely_unary_union(cur_geom_list)
        goal_union = shapely_unary_union(goal_geom_list)
        if goal_union.area <= 1e-12:
            return 0.0
        cov = 100.0 * float(cur_union.intersection(goal_union).area) / float(goal_union.area)
        return float(min(100.0, max(0.0, cov)))

    # Pure-Python exact fallback for unions of convex polygons (e.g., Push-T shapes)
    cur_ccw = [_ensure_ccw(p) for p in cur_polys if len(p) >= 3]
    goal_ccw = [_ensure_ccw(p) for p in goal_polys if len(p) >= 3]
    goal_area = _convex_union_area_exact(goal_ccw)
    if goal_area <= 1e-12:
        return 0.0

    inter_pieces: list[list[tuple[float, float]]] = []
    for c_poly in cur_ccw:
        for g_poly in goal_ccw:
            clipped = _clip_convex_polygons(c_poly, g_poly)
            if len(clipped) >= 3 and abs(_polygon_signed_area(clipped)) > 1e-12:
                inter_pieces.append(clipped)

    if not inter_pieces:
        return 0.0
    if len(inter_pieces) > 8:  # Defensive cap against 2^k blowup if non-PushT multi-shape
        raise RuntimeError("Install shapely to compute union area of >8 intersection polygons.")

    inter_area = _convex_union_area_exact(inter_pieces)
    cov = 100.0 * inter_area / goal_area
    return float(min(100.0, max(0.0, cov)))


def _circle_to_polygon(center: Sequence[float], radius: float, n_sides: int = 32) -> list[tuple[float, float]]:
    cx, cy = float(center[0]), float(center[1])
    return [
        (
            cx + float(radius) * math.cos(2.0 * math.pi * k / n_sides),
            cy + float(radius) * math.sin(2.0 * math.pi * k / n_sides),
        )
        for k in range(n_sides)
    ]


def compute_pusht_coverage_pct(env: Any) -> float:
    """Compute exact Push-T block coverage (%) against env.goal_state[2:5]."""
    block = getattr(env, "block", None)
    goal_state = getattr(env, "goal_state", None)
    if block is None or goal_state is None:
        return 0.0

    pos = getattr(block, "position", None)
    if pos is None:
        return 0.0
    cur_pos = (float(pos[0]), float(pos[1])) if not hasattr(pos, "x") else (float(pos.x), float(pos.y))
    cur_angle = float(getattr(block, "angle", 0.0))
    goal_pos = (float(goal_state[2]), float(goal_state[3]))
    goal_angle = float(goal_state[4])

    cur_polys: list[list[tuple[float, float]]] = []
    goal_polys: list[list[tuple[float, float]]] = []

    for shape in getattr(block, "shapes", []):
        if hasattr(shape, "get_vertices"):
            raw_verts = shape.get_vertices()
            if hasattr(block, "local_to_world"):
                world_verts = []
                for v in raw_verts:
                    wv = block.local_to_world(v)
                    world_verts.append((float(wv[0]), float(wv[1])) if not hasattr(wv, "x") else (float(wv.x), float(wv.y)))
            else:
                world_verts = transform_polygon_2d(raw_verts, (0.0, 0.0), 0.0, cur_pos, cur_angle)
            cur_polys.append(world_verts)
            goal_polys.append(transform_polygon_2d(world_verts, cur_pos, cur_angle, goal_pos, goal_angle))
        elif hasattr(shape, "radius"):
            offset = getattr(shape, "offset", (0.0, 0.0))
            if hasattr(block, "local_to_world"):
                wc = block.local_to_world(offset)
                center = (float(wc[0]), float(wc[1])) if not hasattr(wc, "x") else (float(wc.x), float(wc.y))
            else:
                center = transform_polygon_2d([offset], (0.0, 0.0), 0.0, cur_pos, cur_angle)[0]
            poly = _circle_to_polygon(center, float(shape.radius))
            cur_polys.append(poly)
            goal_polys.append(transform_polygon_2d(poly, cur_pos, cur_angle, goal_pos, goal_angle))

    return compute_polygon_union_coverage_pct(cur_polys, goal_polys)


# ==============================================================================
# 2. Fair Latency & Batch-Reset Policy Wrapper
# ==============================================================================


def _sync_cuda_if_available() -> None:
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


class TimedPolicyWrapper:
    """Wrap any world-model / actor-critic policy to measure fair inference latency
    and cleanly isolate state between mini-batches.
    """

    def __init__(self, policy: Any):
        self.policy = policy
        self.env: Any = getattr(policy, "env", None)
        self.batch_step_latencies_ms: list[float] = []
        self.env_step_latencies_ms: list[float] = []
        self.decision_latencies_ms: list[float] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.policy, name)

    def set_env(self, env: Any) -> None:
        self.env = env
        self.policy.set_env(env)

    def set_seed(self, seed: int) -> None:
        if hasattr(self.policy, "set_seed"):
            self.policy.set_seed(seed)

    def reset_timing(self) -> None:
        self.batch_step_latencies_ms.clear()
        self.env_step_latencies_ms.clear()
        self.decision_latencies_ms.clear()

    def reset_policy_state(self) -> None:
        """Clear action buffers, warm-starts, and per-episode rollout caches between batches."""
        action_buf = getattr(self.policy, "_action_buffer", None)
        if action_buf is not None and hasattr(action_buf, "clear"):
            action_buf.clear()

        if hasattr(self.policy, "_next_init"):
            self.policy._next_init = None

        if hasattr(self.policy, "reset") and callable(self.policy.reset):
            self.policy.reset()

        candidate_models = [
            getattr(getattr(self.policy, "solver", None), "model", None),
            getattr(self.policy, "model", None),
        ]
        for model in candidate_models:
            if model is None:
                continue
            for cache_attr in ("_init_cached_info", "_goal_cached_info"):
                if hasattr(model, cache_attr):
                    delattr(model, cache_attr)

    def _is_decision_step(self) -> bool:
        if hasattr(self.policy, "_action_buffer"):
            buf = getattr(self.policy, "_action_buffer")
            if buf is not None:
                return len(buf) == 0
        return True

    def get_action(self, obs_or_info: dict[str, Any], **kwargs: Any) -> Any:
        is_decision = self._is_decision_step()
        num_envs = max(1, int(getattr(self.env, "num_envs", 1)))

        _sync_cuda_if_available()
        t0 = time.perf_counter()
        actions = self.policy.get_action(obs_or_info, **kwargs)
        _sync_cuda_if_available()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.batch_step_latencies_ms.append(elapsed_ms)
        self.env_step_latencies_ms.append(elapsed_ms / float(num_envs))
        if is_decision:
            self.decision_latencies_ms.append(elapsed_ms)
        return actions

    def get_timing_summary(self) -> dict[str, float | int]:
        n_steps = len(self.batch_step_latencies_ms)
        n_decisions = len(self.decision_latencies_ms)
        return {
            "per_env_step_ms": statistics.fmean(self.env_step_latencies_ms) if n_steps > 0 else 0.0,
            "per_batch_step_ms": statistics.fmean(self.batch_step_latencies_ms) if n_steps > 0 else 0.0,
            "per_decision_ms_mean": statistics.fmean(self.decision_latencies_ms) if n_decisions > 0 else 0.0,
            "per_decision_ms_std": statistics.pstdev(self.decision_latencies_ms) if n_decisions > 1 else 0.0,
            "num_decisions": n_decisions,
            "num_steps": n_steps,
            "total_policy_time_sec": sum(self.batch_step_latencies_ms) / 1000.0,
        }


# ==============================================================================
# 3. Mini-Batched Unified Evaluator & Serialization
# ==============================================================================


def _to_numpy_or_array(val: Any) -> Any:
    if torch is not None and isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy()
    return val


def _stack_batch(items: list[Any]) -> Any:
    if np is not None:
        return np.stack(items)
    return list(items)


def _broadcast_to_shape(val: Any, target_shape: tuple[int, ...]) -> Any:
    if np is not None:
        arr = np.asarray(val)
        if arr.shape == tuple(target_shape):
            return arr
        return np.broadcast_to(arr[:, None, ...], target_shape)
    # Pure-Python fallback: broadcast (B, ...) -> (B, T, ...)
    t_dim = target_shape[1] if len(target_shape) > 1 else 1
    return [[deepcopy(item) for _ in range(t_dim)] for item in val]


def _unwrap_sub_envs(world: Any) -> list[Any]:
    envs_container = getattr(world, "envs", None)
    if envs_container is None:
        return []
    unwrapped_container = getattr(envs_container, "unwrapped", envs_container)
    sub_envs = getattr(unwrapped_container, "envs", None)
    if sub_envs is None:
        return []
    return [getattr(e, "unwrapped", e) for e in sub_envs]


def _mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    vals = [float(v) for v in values]
    mean_v = statistics.fmean(vals)
    std_v = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return float(mean_v), float(std_v)


def _prepare_batch_init_and_goal(
    dataset: Any,
    batch_episodes: Sequence[int],
    batch_starts: Sequence[int],
    goal_offset_steps: int,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    if np is not None:
        ep_arg: Any = np.asarray(batch_episodes)
        start_arg: Any = np.asarray(batch_starts)
        end_arg: Any = start_arg + int(goal_offset_steps)
    else:
        ep_arg = list(batch_episodes)
        start_arg = list(batch_starts)
        end_arg = [int(s) + int(goal_offset_steps) for s in batch_starts]

    data = dataset.load_chunk(ep_arg, start_arg, end_arg)
    columns = list(dataset.dataset.column_names)

    init_per_env: dict[str, list[Any]] = {c: [] for c in columns if not c.startswith("goal")}
    goal_per_env: dict[str, list[Any]] = {c: [] for c in columns if not c.startswith("goal")}

    for ep in data:
        for col in columns:
            if col.startswith("goal"):
                continue
            val = ep[col]
            if col.startswith("pixels") and hasattr(val, "permute") and getattr(val, "ndim", 0) == 4:
                val = val.permute(0, 2, 3, 1)
            init_item = _to_numpy_or_array(val[0])
            goal_item = _to_numpy_or_array(val[-1])
            init_per_env[col].append(init_item)
            goal_per_env[col].append(goal_item)

    init_step = {k: _stack_batch(v) for k, v in deepcopy(init_per_env).items()}
    goal_step = {
        ("goal" if k == "pixels" else f"goal_{k}"): _stack_batch(v)
        for k, v in deepcopy(goal_per_env).items()
    }
    return init_step, goal_step, columns


def evaluate_pusht_unified(
    world: Any,
    dataset: Any,
    episodes_idx: Sequence[int],
    start_steps: Sequence[int],
    goal_offset_steps: int,
    eval_budget: int,
    callables: dict[str, str] | None = None,
    latent_reward_fn: Callable[[dict[str, Any], dict[str, Any], int, int], float] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate any policy in mini-batches of world.num_envs and return all 5 metrics."""
    episodes_list = [int(x) for x in episodes_idx]
    starts_list = [int(x) for x in start_steps]
    if len(episodes_list) != len(starts_list):
        raise ValueError("episodes_idx and start_steps must have the same length.")
    if len(episodes_list) == 0:
        raise ValueError("episodes_idx must not be empty.")

    num_envs = int(world.num_envs)
    if num_envs <= 0:
        raise ValueError(f"world.num_envs must be positive, got {num_envs}.")

    if not isinstance(getattr(world, "policy", None), TimedPolicyWrapper):
        if getattr(world, "policy", None) is None:
            raise ValueError("world.set_policy(policy) must be called before evaluate_pusht_unified.")
        wrapped = TimedPolicyWrapper(world.policy)
        wrapped.env = getattr(world, "envs", None)
        world.policy = wrapped
    timed_policy: TimedPolicyWrapper = world.policy
    timed_policy.reset_timing()

    callables = {"_set_state": "state", "_set_goal_state": "goal_state"} if callables is None else callables

    all_successes: list[int] = []
    all_final_cov: list[float] = []
    all_max_cov: list[float] = []
    all_steps_to_success: list[int | None] = []
    all_env_returns: list[float] = []
    all_latent_returns: list[float] = []
    all_seeds: list[Any] = []
    all_episode_ids: list[int] = []
    all_start_steps: list[int] = []

    env_reward_curves: list[list[float]] = []
    coverage_curves: list[list[float]] = []
    latent_reward_curves: list[list[float]] = []

    eval_t0 = time.perf_counter()

    for batch_start in range(0, len(episodes_list), num_envs):
        chunk_eps = episodes_list[batch_start : batch_start + num_envs]
        chunk_starts = starts_list[batch_start : batch_start + num_envs]
        valid_count = len(chunk_eps)

        batch_eps = list(chunk_eps)
        batch_starts = list(chunk_starts)
        while len(batch_eps) < num_envs:
            batch_eps.append(batch_eps[-1])
            batch_starts.append(batch_starts[-1])

        init_step, goal_step, columns = _prepare_batch_init_and_goal(
            dataset=dataset,
            batch_episodes=batch_eps,
            batch_starts=batch_starts,
            goal_offset_steps=goal_offset_steps,
        )

        seeds = init_step.get("seed")
        variations = [col.removeprefix("variation.") for col in columns if col.startswith("variation.")]
        options = {"variations": variations or None}

        init_step.update(deepcopy(goal_step))
        seed_arg = seeds.tolist() if hasattr(seeds, "tolist") else seeds
        world.reset(seed=seed_arg, options=options)

        init_filtered = {k: v for k, v in init_step.items() if k in world.infos}
        goal_filtered = {k: v for k, v in goal_step.items() if k in world.infos}

        sub_envs = _unwrap_sub_envs(world)
        for env_i, sub_env in enumerate(sub_envs):
            for method_name, col_name in callables.items():
                if hasattr(sub_env, method_name) and col_name in init_filtered:
                    getattr(sub_env, method_name)(deepcopy(init_filtered[col_name][env_i]))

        init_broadcast = {
            k: (_broadcast_to_shape(v, world.infos[k].shape) if hasattr(world.infos[k], "shape") else v)
            for k, v in init_filtered.items()
        }
        goal_broadcast = {
            k: (_broadcast_to_shape(v, world.infos[k].shape) if hasattr(world.infos[k], "shape") else v)
            for k, v in goal_filtered.items()
        }
        world.infos.update(deepcopy(init_broadcast))
        world.infos.update(deepcopy(goal_broadcast))

        timed_policy.reset_policy_state()

        batch_ep_success = [False] * valid_count
        batch_first_success: list[int | None] = [None] * valid_count
        batch_cov_hist: list[list[float]] = [[] for _ in range(valid_count)]
        batch_rew_hist: list[list[float]] = [[] for _ in range(valid_count)]
        batch_lat_hist: list[list[float]] = [[] for _ in range(valid_count)]

        for step_t in range(int(eval_budget)):
            pre_infos = deepcopy(world.infos) if latent_reward_fn is not None else None
            world.infos.update(deepcopy(goal_broadcast))
            world.step()

            autoreset = getattr(getattr(world.envs, "unwrapped", world.envs), "_autoreset_envs", None)
            if autoreset is not None:
                if np is not None and isinstance(autoreset, np.ndarray):
                    world.envs.unwrapped._autoreset_envs = np.zeros((num_envs,))
                else:
                    for idx in range(len(autoreset)):
                        autoreset[idx] = 0

            for i in range(valid_count):
                term_i = bool(world.terminateds[i])
                rew_i = float(world.rewards[i])
                sub_env = sub_envs[i] if i < len(sub_envs) else None
                cov_i = compute_pusht_coverage_pct(sub_env) if sub_env is not None else 0.0

                if term_i:
                    batch_ep_success[i] = True
                    if batch_first_success[i] is None:
                        batch_first_success[i] = step_t + 1

                batch_rew_hist[i].append(rew_i)
                batch_cov_hist[i].append(cov_i)

                if latent_reward_fn is not None and pre_infos is not None:
                    lat_r = float(latent_reward_fn(pre_infos, world.infos, step_t, i))
                    batch_lat_hist[i].append(lat_r)

        for i in range(valid_count):
            all_episode_ids.append(chunk_eps[i])
            all_start_steps.append(chunk_starts[i])
            if seeds is not None:
                seed_val = seeds[i]
                all_seeds.append(int(seed_val) if hasattr(seed_val, "__int__") else seed_val)
            all_successes.append(1 if batch_ep_success[i] else 0)
            all_steps_to_success.append(batch_first_success[i])
            all_final_cov.append(batch_cov_hist[i][-1] if batch_cov_hist[i] else 0.0)
            all_max_cov.append(max(batch_cov_hist[i]) if batch_cov_hist[i] else 0.0)
            all_env_returns.append(float(sum(batch_rew_hist[i])))
            env_reward_curves.append(batch_rew_hist[i])
            coverage_curves.append(batch_cov_hist[i])
            if latent_reward_fn is not None:
                all_latent_returns.append(float(sum(batch_lat_hist[i])))
                latent_reward_curves.append(batch_lat_hist[i])

    total_wall_time = time.perf_counter() - eval_t0
    n_episodes = len(all_successes)
    success_rate = 100.0 * float(sum(all_successes)) / float(n_episodes)

    final_cov_mean, final_cov_std = _mean_and_std(all_final_cov)
    max_cov_mean, max_cov_std = _mean_and_std(all_max_cov)

    solved_steps = [float(s) for s in all_steps_to_success if s is not None]
    capped_steps = [float(s if s is not None else eval_budget) for s in all_steps_to_success]

    env_reward_mean_curve = [
        statistics.fmean([ep_curve[t] for ep_curve in env_reward_curves])
        for t in range(int(eval_budget))
    ]
    coverage_pct_mean_curve = [
        statistics.fmean([ep_curve[t] for ep_curve in coverage_curves])
        for t in range(int(eval_budget))
    ]
    env_return_mean, env_return_std = _mean_and_std(all_env_returns)

    timing_summary = timed_policy.get_timing_summary()
    timing_summary["total_eval_wall_time_sec"] = float(total_wall_time)

    returned_reward_history: dict[str, Any] = {
        "env_reward_mean_curve": env_reward_mean_curve,
        "coverage_pct_mean_curve": coverage_pct_mean_curve,
        "env_return_mean": env_return_mean,
        "env_return_std": env_return_std,
        "env_return_per_episode": all_env_returns,
    }
    if latent_reward_fn is not None:
        lat_return_mean, lat_return_std = _mean_and_std(all_latent_returns)
        returned_reward_history.update(
            {
                "latent_reward_mean_curve": [
                    statistics.fmean([ep_curve[t] for ep_curve in latent_reward_curves])
                    for t in range(int(eval_budget))
                ],
                "latent_return_mean": lat_return_mean,
                "latent_return_std": lat_return_std,
                "latent_return_per_episode": all_latent_returns,
            }
        )

    results: dict[str, Any] = {
        "metadata": dict(metadata or {}),
        "num_episodes": n_episodes,
        "eval_budget": int(eval_budget),
        "goal_offset_steps": int(goal_offset_steps),
        "episodes_idx": all_episode_ids,
        "start_steps": all_start_steps,
        "seeds": all_seeds,
        "success_rate": float(success_rate),
        "episode_successes": all_successes,
        "coverage_pct": {
            "final_mean": final_cov_mean,
            "final_std": final_cov_std,
            "max_mean": max_cov_mean,
            "max_std": max_cov_std,
            "final_per_episode": all_final_cov,
            "max_per_episode": all_max_cov,
        },
        "steps_to_success": {
            "mean_solved": statistics.fmean(solved_steps) if solved_steps else None,
            "median_solved": statistics.median(solved_steps) if solved_steps else None,
            "mean_all_capped": statistics.fmean(capped_steps),
            "num_solved": len(solved_steps),
            "per_episode": all_steps_to_success,
        },
        "inference_time_ms": timing_summary,
        "returned_reward_history": returned_reward_history,
    }
    return results


def save_eval_results(
    results: dict[str, Any],
    output_json_path: str | Path,
    summary_csv_path: str | Path | None = None,
) -> None:
    """Save full 5-metric evaluation payload as JSON and append a flat CSV summary row."""
    json_path = Path(output_json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    if summary_csv_path is not None:
        csv_path = Path(summary_csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        meta = results.get("metadata", {})
        cov = results["coverage_pct"]
        sts = results["steps_to_success"]
        timing = results["inference_time_ms"]
        rew = results["returned_reward_history"]

        row = {
            "run_name": meta.get("run_name", json_path.stem),
            "method": meta.get("method", ""),
            "policy": meta.get("policy", ""),
            "reward_tag": meta.get("reward_tag", ""),
            "seed": meta.get("seed", ""),
            "num_episodes": results["num_episodes"],
            "success_rate": f"{results['success_rate']:.4f}",
            "coverage_final_mean": f"{cov['final_mean']:.4f}",
            "coverage_max_mean": f"{cov['max_mean']:.4f}",
            "steps_to_success_mean_solved": (
                f"{sts['mean_solved']:.4f}" if sts["mean_solved"] is not None else ""
            ),
            "steps_to_success_mean_capped": f"{sts['mean_all_capped']:.4f}",
            "inference_per_env_step_ms": f"{timing['per_env_step_ms']:.4f}",
            "inference_per_decision_ms": f"{timing['per_decision_ms_mean']:.4f}",
            "env_return_mean": f"{rew['env_return_mean']:.4f}",
            "latent_return_mean": (
                f"{rew['latent_return_mean']:.4f}" if "latent_return_mean" in rew else ""
            ),
            "total_eval_wall_time_sec": f"{timing['total_eval_wall_time_sec']:.2f}",
        }
        with csv_path.open("a+", newline="", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.seek(0, os.SEEK_END)
                is_empty = f.tell() == 0
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if is_empty:
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
