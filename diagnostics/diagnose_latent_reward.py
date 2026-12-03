#!/usr/bin/env python3
"""Week 2 Gate W2 Diagnostics for Group G23 (Causal-JEPA Push-T).

Performs all 4 required Gate W2 verification checks:
  1. GPU-vectorized Hungarian vs upstream CPU cjepa hungarian equivalence & speedup.
  2. Quantitative Spearman rho & Pearson r correlation of r_IS-dist variants vs r_uniform
     vs unaligned L2 against exact ground-truth Push-T coverage_pct, pose error, & progress.
  3. Qualitative VideoSAUR spatial mask + interaction weight w_s visualization (PNG).
  4. Staged mmap OfflineLatentReplayBuffer + HER anti-leakage & sampling throughput check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ac.hungarian_gpu import align_slots_to_reference, matched_slot_squared_distances
from ac.latent_buffer import FORBIDDEN_GT_KEYS, HERConfig, OfflineLatentReplayBuffer
from ac.latent_reward import (
    InteractionSensitiveLatentReward,
    LatentRewardConfig,
    compute_interaction_weights,
    predict_with_attention,
)
from diagnostics.audit_cjepa_ckpt import add_cjepa_paths, patch_unpickled_hf_configs
from diagnostics.eval_harness import compute_polygon_union_coverage_pct, transform_polygon_2d


def _auto_find_dir_with_file(
    filename: str,
    roots: list[Path],
    required_subpath: str | None = None,
) -> Path | None:
    def _valid(parent: Path) -> bool:
        return True if required_subpath is None else (parent / required_subpath).exists()

    for root in roots:
        if not root.exists():
            continue
        if (root / filename).is_file() and _valid(root):
            return root
        for hit in root.rglob(filename):
            if hit.is_file() and _valid(hit.parent):
                return hit.parent
    return None


def _bootstrap_ci_mean(vals: list[float], n_boot: int = 2000, rng_seed: int = 42) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    rng = random.Random(rng_seed)
    n = len(vals)
    boots = sorted(
        statistics.fmean(vals[rng.randrange(n)] for _ in range(n))
        for _ in range(n_boot)
    )
    lo = boots[max(0, int(0.025 * n_boot))]
    hi = boots[min(n_boot - 1, int(0.975 * (n_boot - 1)))]
    return [float(lo), float(hi)]


def _extract_pusht_block_canonical_polys(seed: int = 0) -> list[list[tuple[float, float]]]:
    """Instantiate swm/PushT-v1 once to extract exact T-block canonical polygon geometry."""
    import stable_worldmodel as swm

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        render_mode="rgb_array",
        history_size=1,
        frame_skip=1,
        max_episode_steps=10,
    )
    try:
        world.reset(seed=[seed])
        sub_env = getattr(world.envs, "unwrapped", world.envs).envs[0].unwrapped
        block = sub_env.block
        polys: list[list[tuple[float, float]]] = []
        for shape in block.shapes:
            if hasattr(shape, "get_vertices"):
                verts = [(float(v[0]), float(v[1])) for v in shape.get_vertices()]
                polys.append(verts)
        if not polys:
            raise RuntimeError("Failed to extract Push-T block polygon vertices.")
        return polys
    finally:
        if hasattr(world, "close"):
            world.close()


def _coverage_from_poses(
    canonical_polys: list[list[tuple[float, float]]],
    cur_pose: Any,
    goal_pose: Any,
) -> float:
    cx, cy, ca = float(cur_pose[0]), float(cur_pose[1]), float(cur_pose[2])
    gx, gy, ga = float(goal_pose[0]), float(goal_pose[1]), float(goal_pose[2])
    cur_polys = [transform_polygon_2d(p, (0.0, 0.0), 0.0, (cx, cy), ca) for p in canonical_polys]
    goal_polys = [transform_polygon_2d(p, (0.0, 0.0), 0.0, (gx, gy), ga) for p in canonical_polys]
    return compute_polygon_union_coverage_pct(cur_polys, goal_polys)


def _neg_pose_distance(cur_pose: Any, goal_pose: Any) -> float:
    dx = (float(cur_pose[0]) - float(goal_pose[0])) / 512.0
    dy = (float(cur_pose[1]) - float(goal_pose[1])) / 512.0
    da = math.atan2(
        math.sin(float(cur_pose[2]) - float(goal_pose[2])),
        math.cos(float(cur_pose[2]) - float(goal_pose[2])),
    ) / math.pi
    return -math.sqrt(dx * dx + dy * dy + 0.5 * da * da)


def _safe_corr(xs: list[float], ys: list[float]) -> tuple[float, float]:
    import numpy as np
    from scipy.stats import pearsonr, spearmanr

    ax = np.asarray(xs, dtype=np.float64)
    ay = np.asarray(ys, dtype=np.float64)
    if ax.size < 3 or np.std(ax) < 1e-12 or np.std(ay) < 1e-12:
        return 0.0, 0.0
    sp = float(spearmanr(ax, ay).statistic)
    pr = float(pearsonr(ax, ay).statistic)
    return (0.0 if not math.isfinite(sp) else sp), (0.0 if not math.isfinite(pr) else pr)


def _run_hungarian_benchmark(device: str) -> dict[str, Any]:
    import torch
    from src.custom_codes.hungarian import hungarian_cost, reorder_slots_to_match_AP

    gen = torch.Generator(device="cpu").manual_seed(42)
    bsz, n_slots, dim = 300, 4, 128
    z_pred = torch.randn(bsz, n_slots, dim, generator=gen, device="cpu").to(device)
    z_goal = torch.randn(bsz, n_slots, dim, generator=gen, device="cpu").to(device)
    # Rollout tensor (B, T=5, S+2=6, D) mimicking dinowm_causal_AP_node.rollout
    z_roll = torch.randn(bsz, 5, 6, dim, generator=gen, device="cpu").to(device)
    z_ref = torch.randn(bsz, n_slots, dim, generator=gen, device="cpu").to(device)

    with torch.no_grad():
        cpu_c = hungarian_cost(z_pred[:, None], z_goal[:, None], cost_type="mse", pixels_dim=None).squeeze(1)
        gpu_c = matched_slot_squared_distances(z_pred, z_goal, cost_type="mse", normalize_by_dim=True).mean(dim=-1)
        max_cost_diff = float((cpu_c.float() - gpu_c.float()).abs().max().item())

        cpu_r = reorder_slots_to_match_AP(z_roll, z_ref, cost_type="mse", slot_dim=4)[:, :, :4, :]
        _, col_ind_check = align_slots_to_reference(z_roll[:, 0, :4, :], z_ref, cost_type="mse", return_indices=True)
        gpu_r = torch.gather(
            z_roll[:, :, :4, :],
            dim=2,
            index=col_ind_check[:, None, :, None].expand(-1, 5, -1, dim),
        )
        max_reorder_diff = float((cpu_r.float() - gpu_r.float()).abs().max().item())

        def _sync() -> None:
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()

        # Warmup
        _ = hungarian_cost(z_pred[:, None], z_goal[:, None], cost_type="mse")
        _ = matched_slot_squared_distances(z_pred, z_goal, cost_type="mse", normalize_by_dim=True).mean(dim=-1)
        _sync()

        cpu_times = []
        for _ in range(5):
            _sync()
            t0 = time.perf_counter()
            for _step in range(5):
                _ = reorder_slots_to_match_AP(z_roll, z_ref, cost_type="mse", slot_dim=4)
            _ = hungarian_cost(z_pred[:, None], z_goal[:, None], cost_type="mse")
            _sync()
            cpu_times.append((time.perf_counter() - t0) * 1000.0)

        gpu_times = []
        for _ in range(5):
            _sync()
            t0 = time.perf_counter()
            for _step in range(5):
                # Align frame 0 to z_ref and permute all frames
                aligned_0, col_ind = align_slots_to_reference(z_roll[:, 0, :4, :], z_ref, cost_type="mse", return_indices=True)
                idx_t = col_ind[:, None, :, None].expand(-1, 5, -1, dim)
                _ = torch.gather(z_roll[:, :, :4, :], dim=2, index=idx_t)
            _ = matched_slot_squared_distances(z_pred, z_goal, cost_type="mse", normalize_by_dim=True).mean(dim=-1)
            _sync()
            gpu_times.append((time.perf_counter() - t0) * 1000.0)

    cpu_ms = statistics.fmean(cpu_times)
    gpu_ms = statistics.fmean(gpu_times)
    return {
        "batch_size": bsz,
        "num_slots": n_slots,
        "slot_dim": dim,
        "max_abs_cost_diff": max_cost_diff,
        "max_abs_reorder_diff": max_reorder_diff,
        "upstream_cpu_1_cem_step_ms": cpu_ms,
        "vectorized_gpu_1_cem_step_ms": gpu_ms,
        "speedup_x": float(cpu_ms / max(gpu_ms, 1e-6)),
    }


def _run_correlation_diagnostics(
    world_model: Any,
    slots_dir: Path,
    canonical_polys: list[list[tuple[float, float]]],
    device: str,
    max_episodes: int,
    history_frames: int,
    action_block: int,
) -> dict[str, Any]:
    import numpy as np
    import torch

    norm_stats = json.loads((slots_dir / "norm_stats.json").read_text(encoding="utf-8"))
    act_mean = np.tile(np.asarray(norm_stats["action_mean"], dtype=np.float32), action_block)
    act_std = np.tile(np.maximum(np.asarray(norm_stats["action_std"], dtype=np.float32), 1e-6), action_block)
    prop_mean = np.asarray(norm_stats["proprio_mean"], dtype=np.float32)
    prop_std = np.maximum(np.asarray(norm_stats["proprio_std"], dtype=np.float32), 1e-6)

    val_dir = slots_dir / "val"
    val_slots = np.load(val_dir / "slots.npy", mmap_mode="r")
    val_actions = np.load(val_dir / "actions.npy", mmap_mode="r")
    val_proprios = np.load(val_dir / "proprios.npy", mmap_mode="r")
    ep_starts = np.load(val_dir / "ep_starts.npy")
    ep_lengths = np.load(val_dir / "ep_lengths.npy")
    val_states = np.load(slots_dir / "diagnostics_states" / "val_states.npy", mmap_mode="r")

    variant_configs: dict[str, LatentRewardConfig] = {
        "uniform_dist": LatentRewardConfig(mode="uniform_dist", use_hungarian=True),
        "is_dist_last_ap": LatentRewardConfig(
            mode="is_dist", layer_mode="last", aux_mode="action_proprio", direction="future_to_aux", norm_mode="l1"
        ),
        "is_dist_all_ap": LatentRewardConfig(
            mode="is_dist", layer_mode="mean_all", aux_mode="action_proprio", direction="future_to_aux", norm_mode="l1"
        ),
        "is_dist_last_action": LatentRewardConfig(
            mode="is_dist", layer_mode="last", aux_mode="action_only", direction="future_to_aux", norm_mode="l1"
        ),
        "is_dist_all_both": LatentRewardConfig(
            mode="is_dist", layer_mode="mean_all", aux_mode="action_proprio", direction="both", norm_mode="l1"
        ),
        "is_dist_sharp2": LatentRewardConfig(
            mode="is_dist",
            layer_mode="mean_all",
            aux_mode="action_proprio",
            direction="future_to_aux",
            norm_mode="l1",
            sharpness_power=2.0,
        ),
        "unaligned_uniform": LatentRewardConfig(mode="uniform_dist", use_hungarian=False),
        "is_dist_potential": LatentRewardConfig(
            mode="is_dist",
            layer_mode="mean_all",
            aux_mode="action_proprio",
            direction="future_to_aux",
            potential_shaping=True,
            gamma=0.99,
        ),
    }
    reward_objs = {k: InteractionSensitiveLatentReward(v) for k, v in variant_configs.items()}

    n_eps = min(len(ep_lengths), int(max_episodes))
    min_t = (history_frames - 1) * action_block

    pooled_cov: list[float] = []
    pooled_delta_cov: list[float] = []
    pooled_neg_pose: list[float] = []
    pooled_progress: list[float] = []
    pooled_rew: dict[str, list[float]] = {k: [] for k in variant_configs}

    ep_spearman_cov: dict[str, list[float]] = {k: [] for k in variant_configs}
    ep_pearson_cov: dict[str, list[float]] = {k: [] for k in variant_configs}
    weight_entropies: dict[str, list[float]] = {k: [] for k in variant_configs if variant_configs[k].mode == "is_dist"}
    weight_maxes: dict[str, list[float]] = {k: [] for k in variant_configs if variant_configs[k].mode == "is_dist"}
    weight_mins: dict[str, list[float]] = {k: [] for k in variant_configs if variant_configs[k].mode == "is_dist"}

    n_transitions_eval = 0
    for ep_i in range(n_eps):
        start = int(ep_starts[ep_i])
        ep_len = int(ep_lengths[ep_i])
        goal_t = ep_len - 1
        t_vals = list(range(min_t, goal_t - action_block + 1, action_block))
        if len(t_vals) < 4:
            continue

        b_ep = len(t_vals)
        zh = np.empty((b_ep, history_frames, 4, 128), dtype=np.float32)
        ph = np.empty((b_ep, history_frames, 4), dtype=np.float32)
        ah = np.empty((b_ep, history_frames, 2 * action_block), dtype=np.float32)
        zn = np.empty((b_ep, 4, 128), dtype=np.float32)
        zg = np.repeat(np.asarray(val_slots[start + goal_t : start + goal_t + 1], dtype=np.float32), b_ep, axis=0)

        ep_cov: list[float] = []
        ep_dcov: list[float] = []
        ep_npose: list[float] = []
        ep_prog: list[float] = []
        goal_pose = val_states[start + goal_t, 2:5]

        for bi, t in enumerate(t_vals):
            for hk in range(history_frames):
                ft = t - (history_frames - 1 - hk) * action_block
                gi = start + ft
                zh[bi, hk] = val_slots[gi]
                ph[bi, hk] = (np.asarray(val_proprios[gi], dtype=np.float32) - prop_mean) / prop_std
                ah[bi, hk] = (
                    np.asarray(val_actions[gi : gi + action_block], dtype=np.float32).reshape(2 * action_block) - act_mean
                ) / act_std
            zn[bi] = val_slots[start + t + action_block]

            cov_curr = _coverage_from_poses(canonical_polys, val_states[start + t, 2:5], goal_pose)
            cov_next = _coverage_from_poses(canonical_polys, val_states[start + t + action_block, 2:5], goal_pose)
            npose = _neg_pose_distance(val_states[start + t + action_block, 2:5], goal_pose)
            ep_cov.append(cov_next)
            ep_dcov.append(cov_next - cov_curr)
            ep_npose.append(npose)
            ep_prog.append(-float(goal_t - (t + action_block)))

        n_transitions_eval += b_ep
        pooled_cov.extend(ep_cov)
        pooled_delta_cov.extend(ep_dcov)
        pooled_neg_pose.extend(ep_npose)
        pooled_progress.extend(ep_prog)

        zh_t = torch.from_numpy(zh).to(device)
        ph_t = torch.from_numpy(ph).to(device)
        ah_t = torch.from_numpy(ah).to(device)
        zn_t = torch.from_numpy(zn).to(device)
        zg_t = torch.from_numpy(zg).to(device)

        with torch.no_grad():
            p_emb = world_model.proprio_encoder(ph_t)
            a_emb = world_model.action_encoder(ah_t)
            full_emb = torch.cat([zh_t, p_emb.unsqueeze(2), a_emb.unsqueeze(2)], dim=2)
            _, attn_list = predict_with_attention(world_model.predictor, full_emb, no_grad=True)
            t_total = history_frames + int(world_model.predictor.pred_frames)

            for name, cfg in variant_configs.items():
                if cfg.mode == "is_dist":
                    w = compute_interaction_weights(
                        attn_list,
                        total_frames=t_total,
                        num_total_slots=6,
                        num_visual_slots=4,
                        history_frames=history_frames,
                        layer_mode=cfg.layer_mode,
                        aux_mode=cfg.aux_mode,
                        direction=cfg.direction,
                        norm_mode=cfg.norm_mode,
                        sharpness_power=cfg.sharpness_power,
                        temperature=cfg.temperature,
                    )
                    w_clamped = w.clamp(min=1e-12)
                    ent = float((-(w_clamped * w_clamped.log()).sum(dim=-1)).mean().item())
                    weight_entropies[name].append(ent)
                    weight_maxes[name].append(float(w.max(dim=-1).values.mean().item()))
                    weight_mins[name].append(float(w.min(dim=-1).values.mean().item()))
                else:
                    w = None

                out = reward_objs[name].compute_reward_from_weights(
                    z_next=zn_t, z_goal=zg_t, weights=w, z_curr=zh_t[:, -1, :, :]
                )
                r_list = [float(x) for x in out["reward"].detach().cpu().tolist()]
                pooled_rew[name].extend(r_list)
                target_ep = ep_dcov if cfg.potential_shaping else ep_cov
                sp, pr = _safe_corr(r_list, target_ep)
                ep_spearman_cov[name].append(sp)
                ep_pearson_cov[name].append(pr)

    summary_variants: dict[str, Any] = {}
    for name, cfg in variant_configs.items():
        r_all = pooled_rew[name]
        cov_tgt = pooled_delta_cov if cfg.potential_shaping else pooled_cov
        p_sp_cov, p_pr_cov = _safe_corr(r_all, cov_tgt)
        p_sp_pose, p_pr_pose = _safe_corr(r_all, pooled_neg_pose)
        p_sp_prog, p_pr_prog = _safe_corr(r_all, pooled_progress)

        entry: dict[str, Any] = {
            "config": cfg.to_dict(),
            "target": "delta_coverage_pct" if cfg.potential_shaping else "coverage_pct",
            "pooled_spearman_cov": p_sp_cov,
            "pooled_pearson_cov": p_pr_cov,
            "pooled_spearman_neg_pose": p_sp_pose,
            "pooled_pearson_neg_pose": p_pr_pose,
            "pooled_spearman_progress": p_sp_prog,
            "pooled_pearson_progress": p_pr_prog,
            "within_ep_spearman_mean": statistics.fmean(ep_spearman_cov[name]),
            "within_ep_spearman_ci95": _bootstrap_ci_mean(ep_spearman_cov[name]),
            "within_ep_pearson_mean": statistics.fmean(ep_pearson_cov[name]),
            "within_ep_pearson_ci95": _bootstrap_ci_mean(ep_pearson_cov[name]),
            "reward_mean": statistics.fmean(r_all),
            "reward_std": statistics.pstdev(r_all),
        }
        if name in weight_entropies:
            entry["weight_stats"] = {
                "mean_entropy_nats": statistics.fmean(weight_entropies[name]),
                "uniform_entropy_nats": math.log(4.0),
                "mean_max_w": statistics.fmean(weight_maxes[name]),
                "mean_min_w": statistics.fmean(weight_mins[name]),
            }
        summary_variants[name] = entry

    return {
        "num_val_episodes_evaluated": len(ep_spearman_cov["uniform_dist"]),
        "num_transitions_evaluated": n_transitions_eval,
        "variants": summary_variants,
    }


def _run_qualitative_mask_viz(
    world_model: Any,
    cache_dir: Path,
    slots_dir: Path,
    out_png_path: Path,
    device: str,
    history_frames: int = 3,
    action_block: int = 5,
    best_cfg: LatentRewardConfig | None = None,
) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import stable_pretraining as spt
    import stable_worldmodel as swm
    import torch
    import torch.nn.functional as F
    from torchvision.transforms import v2 as transforms

    ds_dir = cache_dir / "pusht_expert_train"
    videos_dir = ds_dir / "videos"
    if not videos_dir.exists():
        return {"skipped": True, "reason": f"No videos dir at {videos_dir}"}

    avail_eps = sorted(int(p.name.split("_")[0]) for p in videos_dir.glob("*_pixels.mp4") if p.stat().st_size > 0)
    if not avail_eps:
        return {"skipped": True, "reason": "No local .mp4 videos found for qualitative viz."}

    train_ep_ids = json.loads((slots_dir / "train" / "ep_ids.json").read_text(encoding="utf-8"))
    ep_id_to_idx = {str(eid): idx for idx, eid in enumerate(train_ep_ids)}

    chosen_eps = []
    for ep_num in avail_eps:
        ep_key = f"{ep_num}_pixels.mp4"
        if ep_key in ep_id_to_idx or str(ep_num) in ep_id_to_idx:
            chosen_eps.append((ep_num, ep_key if ep_key in ep_id_to_idx else str(ep_num)))
        if len(chosen_eps) >= 3:
            break
    if not chosen_eps:
        return {"skipped": True, "reason": "No overlap between local videos and staged train ep_ids."}

    norm_stats = json.loads((slots_dir / "norm_stats.json").read_text(encoding="utf-8"))
    act_mean = np.tile(np.asarray(norm_stats["action_mean"], dtype=np.float32), action_block)
    act_std = np.tile(np.maximum(np.asarray(norm_stats["action_std"], dtype=np.float32), 1e-6), action_block)
    prop_mean = np.asarray(norm_stats["proprio_mean"], dtype=np.float32)
    prop_std = np.maximum(np.asarray(norm_stats["proprio_std"], dtype=np.float32), 1e-6)

    train_slots = np.load(slots_dir / "train" / "slots.npy", mmap_mode="r")
    train_actions = np.load(slots_dir / "train" / "actions.npy", mmap_mode="r")
    train_proprios = np.load(slots_dir / "train" / "proprios.npy", mmap_mode="r")
    ep_starts = np.load(slots_dir / "train" / "ep_starts.npy")
    ep_lengths = np.load(slots_dir / "train" / "ep_lengths.npy")

    video_ds = swm.data.VideoDataset("pusht_expert_train", cache_dir=str(cache_dir))
    img_tf = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=196),
            transforms.CenterCrop(size=196),
        ]
    )

    cfg = best_cfg or LatentRewardConfig(mode="is_dist", layer_mode="mean_all", aux_mode="action_proprio")
    rows_count = len(chosen_eps)
    fig, axes = plt.subplots(rows_count, 5, figsize=(16, 3.3 * rows_count))
    if rows_count == 1:
        axes = np.expand_dims(axes, axis=0)

    viz_records = []
    for row_i, (ep_num, ep_key) in enumerate(chosen_eps):
        ep_idx = ep_id_to_idx[ep_key]
        start = int(ep_starts[ep_idx])
        ep_len = int(ep_lengths[ep_idx])
        t_step = min(max(history_frames * action_block, ep_len // 2), ep_len - action_block - 1)
        frame_indices = [t_step - (history_frames - 1 - k) * action_block for k in range(history_frames)]

        chunk_start = frame_indices[0]
        chunk_end = min(ep_len - 1, frame_indices[-1] + 1)
        chunk = video_ds.load_chunk(np.asarray([ep_num]), np.asarray([chunk_start]), np.asarray([chunk_end]))[0]
        raw_frames = chunk["pixels"]  # (T_chunk, C, H, W)
        rel_indices = [min(len(raw_frames) - 1, fi - chunk_start) for fi in frame_indices]
        sel_frames = raw_frames[rel_indices]  # (H, C, H_img, W_img)
        rgb_display = sel_frames[-1].permute(1, 2, 0).detach().cpu().numpy()
        if rgb_display.max() > 1.0:
            rgb_display = np.clip(rgb_display / 255.0, 0.0, 1.0)

        tf_frames = torch.stack([img_tf(fr) for fr in sel_frames], dim=0).unsqueeze(0).to(device)  # (1, H, 3, 196, 196)
        with torch.no_grad():
            feats = world_model.encoder(tf_frames.float())["features"]
            slots_init = world_model.initializer(batch_size=1)
            proc_out = world_model.slot_attention(slots_init, feats)
            reenc_slots = proc_out["state"][:, -1, :, :]  # (1, 4, 128)
            masks_flat = proc_out["corrector"]["masks"][:, -1, :, :]  # (1, 4, 196)
            side = int(math.sqrt(masks_flat.shape[-1]))
            masks_2d = masks_flat.reshape(1, 4, side, side)

            # Extract w_s using staged slots for exact consistency with Check 2
            zh = torch.stack([torch.from_numpy(np.array(train_slots[start + fi])) for fi in frame_indices], dim=0).unsqueeze(0).to(device)
            ph = torch.stack(
                [torch.from_numpy((np.array(train_proprios[start + fi]) - prop_mean) / prop_std) for fi in frame_indices],
                dim=0,
            ).unsqueeze(0).to(device)
            ah = torch.stack(
                [
                    torch.from_numpy(
                        (np.array(train_actions[start + fi : start + fi + action_block]).reshape(2 * action_block) - act_mean)
                        / act_std
                    )
                    for fi in frame_indices
                ],
                dim=0,
            ).unsqueeze(0).to(device)

            p_emb = world_model.proprio_encoder(ph.float())
            a_emb = world_model.action_encoder(ah.float())
            full_emb = torch.cat([zh.float(), p_emb.unsqueeze(2), a_emb.unsqueeze(2)], dim=2)
            _, attn_list = predict_with_attention(world_model.predictor, full_emb, no_grad=True)
            ws = compute_interaction_weights(
                attn_list,
                total_frames=history_frames + int(world_model.predictor.pred_frames),
                num_total_slots=6,
                num_visual_slots=4,
                history_frames=history_frames,
                layer_mode=cfg.layer_mode,
                aux_mode=cfg.aux_mode,
                direction=cfg.direction,
                norm_mode=cfg.norm_mode,
            )[0]

            # Align re-encoded masks to staged z_t slot ordering
            _, col_ind = align_slots_to_reference(
                slots=reenc_slots, reference=zh[:, -1, :, :], cost_type="mse", return_indices=True
            )
            aligned_masks = masks_2d[0, col_ind[0]]  # (4, 14, 14)
            masks_up = F.interpolate(
                aligned_masks.unsqueeze(0), size=(rgb_display.shape[0], rgb_display.shape[1]), mode="bilinear", align_corners=False
            )[0].detach().cpu().numpy()

        ws_list = [float(x) for x in ws.detach().cpu().tolist()]
        mask_cover_fracs = [float((aligned_masks[s] > 0.25).float().mean().item()) for s in range(4)]

        axes[row_i, 0].imshow(rgb_display)
        axes[row_i, 0].set_title(f"ep={ep_num}, t={t_step}", fontsize=10)
        axes[row_i, 0].axis("off")

        for s in range(4):
            ax = axes[row_i, s + 1]
            ax.imshow(rgb_display)
            ax.imshow(masks_up[s], cmap="jet", alpha=0.55, vmin=0.0, vmax=float(max(masks_up[s].max(), 1e-3)))
            ax.set_title(f"Slot {s} | w={ws_list[s]:.3f}", fontsize=10, fontweight="bold" if ws_list[s] == max(ws_list) else "normal")
            ax.axis("off")

        viz_records.append(
            {
                "episode": ep_num,
                "step": t_step,
                "weights": ws_list,
                "mask_area_gt_025": mask_cover_fracs,
            }
        )

    fig.suptitle(
        f"VideoSAUR Spatial Slot Masks & C-JEPA Interaction Weights w_s ({cfg.layer_mode}, {cfg.aux_mode})",
        fontsize=12,
        y=0.99,
    )
    plt.tight_layout()
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"skipped": False, "png_path": str(out_png_path), "samples": viz_records}


def _run_buffer_benchmark(slots_dir: Path, device: str) -> dict[str, Any]:
    import numpy as np
    import torch

    out: dict[str, Any] = {}
    for split in ("train", "val"):
        cfg = HERConfig(history_frames=3, action_block=5, min_goal_offset=5, max_goal_offset=40)
        buf = OfflineLatentReplayBuffer.from_mmap_dir(
            slots_dir / split, norm_stats_path=slots_dir / "norm_stats.json", config=cfg, mmap=True
        )
        t0 = time.perf_counter()
        done_rates = []
        n_batches = 50 if split == "train" else 20
        for step in range(n_batches):
            batch = buf.sample_batch(256, rng=step, as_torch=True, device=device)
            for k in FORBIDDEN_GT_KEYS:
                assert k not in batch
            assert bool(torch.isfinite(batch["z_hist"]).all().item())
            assert bool(torch.isfinite(batch["z_next"]).all().item())
            done_rates.append(float(batch["done"].mean().item()))
        dt = max(time.perf_counter() - t0, 1e-6)
        out[split] = {
            "num_episodes": buf.num_episodes,
            "num_transitions": buf.num_transitions,
            "batch_size": 256,
            "batches_benchmarked": n_batches,
            "batches_per_sec": float(n_batches / dt),
            "mean_her_done_rate": statistics.fmean(done_rates),
        }
    return out


def _format_correlation_markdown(report: dict[str, Any]) -> str:
    hb = report["hungarian_benchmark"]
    corr = report["correlation_diagnostics"]
    buf = report["buffer_benchmark"]

    lines = [
        "# Week 2 Gate W2 Diagnostics — Push-T Latent Reward & Offline Buffer",
        "",
        f"- **Device:** `{report['device']}` | **Checkpoint:** `{report['policy']}` | **Val Episodes Evaluated:** {corr['num_val_episodes_evaluated']} (`{corr['num_transitions_evaluated']}` transitions)",
        f"- **GPU vs CPU Hungarian (`B={hb['batch_size']}, 5x reorder + cost`):** CPU={hb['upstream_cpu_1_cem_step_ms']:.2f} ms vs GPU={hb['vectorized_gpu_1_cem_step_ms']:.3f} ms (**{hb['speedup_x']:.1f}x speedup**, max diff cost=`{hb['max_abs_cost_diff']:.2e}`, reorder=`{hb['max_abs_reorder_diff']:.2e}`)",
        "",
        "## (a) Reward Correlation Against Push-T Ground-Truth `coverage_pct`",
        "",
        "| Variant | Mode / Weighting | Target | Within-Ep Spearman ρ [95% CI] | Within-Ep Pearson r [95% CI] | Pooled ρ | Pooled r (Pose) | Weight Entropy / Max |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]

    for name, info in corr["variants"].items():
        cfg = info["config"]
        mode_desc = f"{cfg['mode']}" + (
            f" ({cfg['layer_mode']}, {cfg['aux_mode']}, {cfg['direction']}, p={cfg['sharpness_power']})"
            if cfg["mode"] == "is_dist"
            else (" (unaligned)" if not cfg["use_hungarian"] else " (1/S)")
        )
        sp_m = info["within_ep_spearman_mean"]
        sp_ci = info["within_ep_spearman_ci95"]
        pr_m = info["within_ep_pearson_mean"]
        pr_ci = info["within_ep_pearson_ci95"]
        ws = info.get("weight_stats")
        ws_str = f"H={ws['mean_entropy_nats']:.3f} / max={ws['mean_max_w']:.3f}" if ws else "H=1.386 / max=0.250"
        lines.append(
            f"| `{name}` | {mode_desc} | `{info['target']}` "
            f"| {sp_m:.4f} [{sp_ci[0]:.4f}, {sp_ci[1]:.4f}] "
            f"| {pr_m:.4f} [{pr_ci[0]:.4f}, {pr_ci[1]:.4f}] "
            f"| {info['pooled_spearman_cov']:.4f} "
            f"| {info['pooled_pearson_neg_pose']:.4f} "
            f"| {ws_str} |"
        )

    lines.extend(
        [
            "",
            "## (b) Staged Offline Latent Replay Buffer (`mmap=True`, `B=256`)",
            "",
        ]
    )
    for split, binfo in buf.items():
        lines.append(
            f"- **`{split}`:** {binfo['num_episodes']} episodes, {binfo['num_transitions']} valid transitions | throughput `{binfo['batches_per_sec']:.1f} batches/s` | HER `done` rate `{binfo['mean_her_done_rate']:.3f}`"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Week 2 Gate W2 diagnostics on Kaggle.")
    parser.add_argument("--policy", default="pusht_videosaur_1_epoch_30")
    parser.add_argument("--cache-dir", default=None, help="Directory with *_object.ckpt & pusht_expert_train")
    parser.add_argument("--slots-dir", default=None, help="Directory containing staged pusht_slots_mmap manifest.json")
    parser.add_argument("--repo-dir", default="/kaggle/working/cjepa")
    parser.add_argument("--output-dir", default="/kaggle/working/results/week2")
    parser.add_argument("--max-episodes", type=int, default=200)
    parser.add_argument("--history-frames", type=int, default=3)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    add_cjepa_paths(args.repo_dir)
    import stable_worldmodel as swm
    import torch

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)

    cache_roots = [Path(args.cache_dir)] if args.cache_dir else []
    cache_roots.extend([Path("/kaggle/working/swm_cache"), Path("/kaggle/input")])
    resolved_cache = _auto_find_dir_with_file(f"{args.policy}_object.ckpt", cache_roots)
    if resolved_cache is None:
        raise FileNotFoundError(f"Could not find {args.policy}_object.ckpt in {cache_roots}.")

    slots_roots = [Path(args.slots_dir)] if args.slots_dir else []
    slots_roots.extend([Path("/kaggle/working/pusht_slots_mmap"), Path("/kaggle/input")])
    resolved_slots = _auto_find_dir_with_file("manifest.json", slots_roots, required_subpath="train/slots.npy")
    if resolved_slots is None:
        raise FileNotFoundError(f"Could not find staged slots manifest.json in {slots_roots}.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["STABLEWM_HOME"] = str(resolved_cache)

    print(f"[Week 2] Device={device} | cache_dir={resolved_cache} | slots_dir={resolved_slots}")
    model = swm.policy.AutoCostModel(args.policy, str(resolved_cache))
    hf_patched = patch_unpickled_hf_configs(model)
    model = model.to(device).eval()
    model.requires_grad_(False)
    print(f"[Week 2] Loaded CausalWM_AP (hf_configs_patched={hf_patched})")

    print("[1/4] Benchmarking GPU-vectorized Hungarian vs upstream CPU hungarian.py...")
    hungarian_bench = _run_hungarian_benchmark(device=device)

    print("[2/4] Computing Spearman/Pearson correlation vs exact Push-T coverage_pct...")
    canonical_polys = _extract_pusht_block_canonical_polys(seed=0)
    corr_diag = _run_correlation_diagnostics(
        world_model=model,
        slots_dir=resolved_slots,
        canonical_polys=canonical_polys,
        device=device,
        max_episodes=args.max_episodes,
        history_frames=args.history_frames,
        action_block=args.action_block,
    )

    # Pick highest within-episode Spearman non-potential is_dist config for qualitative viz
    is_candidates = [
        (name, info)
        for name, info in corr_diag["variants"].items()
        if info["config"]["mode"] == "is_dist" and not info["config"]["potential_shaping"]
    ]
    best_name, best_info = max(is_candidates, key=lambda kv: kv[1]["within_ep_spearman_mean"])
    best_cfg = LatentRewardConfig(**best_info["config"])

    print(f"[3/4] Rendering qualitative VideoSAUR mask + w_s figure (best readout={best_name})...")
    viz_info = _run_qualitative_mask_viz(
        world_model=model,
        cache_dir=resolved_cache,
        slots_dir=resolved_slots,
        out_png_path=out_dir / "ws_slot_masks_viz.png",
        device=device,
        history_frames=args.history_frames,
        action_block=args.action_block,
        best_cfg=best_cfg,
    )

    print("[4/4] Benchmarking OfflineLatentReplayBuffer + HER across train/val mmap splits...")
    buffer_bench = _run_buffer_benchmark(resolved_slots, device=device)

    slots_manifest = json.loads((resolved_slots / "manifest.json").read_text(encoding="utf-8"))
    (out_dir / "slots_manifest.json").write_text(json.dumps(slots_manifest, indent=2) + "\n", encoding="utf-8")

    report = {
        "policy": args.policy,
        "device": device,
        "hf_configs_patched": hf_patched,
        "resolved_cache_dir": str(resolved_cache),
        "resolved_slots_dir": str(resolved_slots),
        "recommended_is_dist_variant": best_name,
        "hungarian_benchmark": hungarian_bench,
        "correlation_diagnostics": corr_diag,
        "qualitative_viz": viz_info,
        "buffer_benchmark": buffer_bench,
    }

    json_path = out_dir / "week2_diagnostics.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_text = _format_correlation_markdown(report)
    md_path = out_dir / "week2_correlation_table.md"
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"[OK] Week 2 diagnostics written to {out_dir}")


if __name__ == "__main__":
    main()
