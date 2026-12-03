#!/usr/bin/env python3
"""GPU Deep Diagnostics Suite for Group G23 Week 5 (Causal-JEPA Push-T).

Implements all 4 Week 5 GPU diagnostics using exact swm.World(history_size=1, frame_skip=1)
parity with eval_pusht_unified.py and torch.no_grad() everywhere:
  1. temporal_ws      : Live closed-loop PushT_AC rollouts capturing VideoSAUR masks
                        and C-JEPA interaction weights w_s(t) across t=0..49, with
                        post-hoc diagnostic-only Pusher/T-Block/BG slot attribution
                        -> temporal_ws_traces.json + fig6_temporal_ws_masks.{png,pdf}
  2. compare_rollouts : Synchronized PushT_CEM vs AC (r_IS-dist) vs AC (uniform)
                        rollouts on curated paired episodes (wins, losses, outliers)
                        -> rollout_trajectories_detail.json + 4-panel GIF/MP4 videos
                        + fig7_qualitative_filmstrip_comparison.{png,pdf}
  3. imag_audit       : Autoregressive C-JEPA imagination audit on 21 staged val
                        episodes across horizons h=1..5 (expert vs AC policies)
                        -> imagination_audit.json + fig8_imagination_error_and_ws_shift.{png,pdf}
  4. latency          : CUDA-synchronized component micro-benchmark on Tesla T4
                        -> latency_breakdown.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Any

# Ensure headless SDL rendering before importing stable_worldmodel/pygame
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

from ac.hungarian_gpu import align_slots_to_reference, matched_slot_squared_distances
from ac.imagination import ProprioEmbedDecoder
from ac.latent_reward import (
    InteractionSensitiveLatentReward,
    LatentRewardConfig,
    compute_interaction_weights,
    predict_with_attention,
)
from ac.policy import load_ac_policy_from_checkpoint, load_paired_eval_episodes
from diagnostics.audit_cjepa_ckpt import add_cjepa_paths, patch_unpickled_hf_configs
from diagnostics.eval_harness import (
    TimedPolicyWrapper,
    _broadcast_to_shape,
    _prepare_batch_init_and_goal,
    _unwrap_sub_envs,
    compute_pusht_coverage_pct,
)
from diagnostics.record_pusht_rollout import save_video_frames, to_uint8_hwc
from scripts.eval_pusht_unified import _build_img_transform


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


def find_ac_checkpoint(run_name: str, search_roots: list[Path]) -> Path:
    """Recursively locate `best.pt` for a named PushT_AC run across Kaggle/local roots."""
    candidates: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for hit in root.rglob("best.pt"):
            if hit.is_file() and hit.parent.name == run_name:
                candidates.append(hit)
    if not candidates:
        raise FileNotFoundError(
            f"Could not find best.pt for run '{run_name}' under search roots: {[str(r) for r in search_roots]}"
        )

    def _priority(p: Path) -> tuple[int, str]:
        s = str(p)
        if "outputs/checkpoints/" in s:
            return (0, s)
        if "/checkpoints/" in s:
            return (1, s)
        return (2, s)

    candidates.sort(key=_priority)
    return candidates[0]


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_dir / f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(str(out_dir / f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def _extract_xy(obj: Any) -> tuple[float, float] | None:
    if obj is None:
        return None
    if hasattr(obj, "x") and hasattr(obj, "y"):
        return (float(obj.x), float(obj.y))
    if hasattr(obj, "__len__") and len(obj) >= 2:
        return (float(obj[0]), float(obj[1]))
    return None


def _wrapped_angle_deg(a: float, b: float) -> float:
    diff = math.atan2(math.sin(float(a) - float(b)), math.cos(float(a) - float(b)))
    return abs(math.degrees(diff))


def _extract_kinematics(sub_env: Any, infos: dict[str, Any]) -> dict[str, float]:
    """Extract post-hoc simulator pose metrics for diagnostic error analysis (never fed to policy)."""
    block = getattr(sub_env, "block", None)
    goal_state = getattr(sub_env, "goal_state", None)
    agent = getattr(sub_env, "agent", None)

    b_xy = _extract_xy(getattr(block, "position", None))
    a_xy = _extract_xy(getattr(agent, "position", None))
    if a_xy is None and "proprio" in infos:
        p_arr = infos["proprio"]
        try:
            a_xy = (float(p_arr[0, -1, 0]), float(p_arr[0, -1, 1]))
        except Exception:
            a_xy = None

    b_ang = float(getattr(block, "angle", 0.0)) if block is not None else 0.0
    if goal_state is not None and len(goal_state) >= 5 and b_xy is not None:
        gx, gy, ga = float(goal_state[2]), float(goal_state[3]), float(goal_state[4])
        pos_err = math.hypot(b_xy[0] - gx, b_xy[1] - gy)
        ang_err = _wrapped_angle_deg(b_ang, ga)
    else:
        pos_err, ang_err = 0.0, 0.0

    pusher_dist = math.hypot(a_xy[0] - b_xy[0], a_xy[1] - b_xy[1]) if (a_xy is not None and b_xy is not None) else 0.0
    return {
        "agent_x": a_xy[0] if a_xy is not None else 0.0,
        "agent_y": a_xy[1] if a_xy is not None else 0.0,
        "block_x": b_xy[0] if b_xy is not None else 0.0,
        "block_y": b_xy[1] if b_xy is not None else 0.0,
        "block_pos_err_px": float(pos_err),
        "block_angle_err_deg": float(ang_err),
        "pusher_to_block_dist_px": float(pusher_dist),
    }


def _attribute_slots_to_entities(
    masks_2d: Any,
    agent_xy: tuple[float, float],
    block_xy: tuple[float, float],
    arena_size: float = 512.0,
) -> dict[str, Any]:
    """Post-hoc diagnostic attribution of 4 VideoSAUR masks to Pusher vs T-Block vs BG."""
    import numpy as np

    n_slots, gh, gw = masks_2d.shape

    def _patch_scores(xy: tuple[float, float]) -> list[float]:
        col = int(round(min(max(xy[0] / arena_size, 0.0), 0.999) * (gw - 1)))
        row = int(round(min(max(xy[1] / arena_size, 0.0), 0.999) * (gh - 1)))
        r0, r1 = max(0, row - 1), min(gh, row + 2)
        c0, c1 = max(0, col - 1), min(gw, col + 2)
        return [float(masks_2d[s, r0:r1, c0:c1].sum()) for s in range(n_slots)]

    p_scores = _patch_scores(agent_xy)
    b_scores = _patch_scores(block_xy)
    areas = [float((masks_2d[s] > 0.25).mean()) for s in range(n_slots)]

    pusher_slot = int(np.argmax(p_scores))
    # Prefer distinct slot for T-block if second highest is strongly active on block
    b_order = sorted(range(n_slots), key=lambda s: b_scores[s], reverse=True)
    tblock_slot = b_order[0] if b_order[0] != pusher_slot or b_scores[b_order[1]] < 0.2 else b_order[1]
    bg_slots = [s for s in range(n_slots) if s not in (pusher_slot, tblock_slot)]
    return {
        "pusher_slot": pusher_slot,
        "tblock_slot": tblock_slot,
        "bg_slots": bg_slots,
        "pusher_patch_scores": p_scores,
        "block_patch_scores": b_scores,
        "mask_area_gt_025": areas,
    }


def _init_world_paired_episode(
    world: Any,
    eval_dataset: Any,
    ep_id: int,
    start_step: int,
    goal_offset_steps: int,
) -> tuple[Any, dict[str, Any]]:
    init_step, goal_step, columns = _prepare_batch_init_and_goal(
        dataset=eval_dataset,
        batch_episodes=[ep_id],
        batch_starts=[start_step],
        goal_offset_steps=goal_offset_steps,
    )
    seeds = init_step.get("seed")
    variations = [col.removeprefix("variation.") for col in columns if col.startswith("variation.")]
    init_step.update(deepcopy(goal_step))
    world.reset(
        seed=(seeds.tolist() if hasattr(seeds, "tolist") else seeds),
        options={"variations": variations or None},
    )

    init_filtered = {k: v for k, v in init_step.items() if k in world.infos}
    goal_filtered = {k: v for k, v in goal_step.items() if k in world.infos}
    sub_envs = _unwrap_sub_envs(world)
    callables = {"_set_state": "state", "_set_goal_state": "goal_state"}
    for method_name, col_name in callables.items():
        if hasattr(sub_envs[0], method_name) and col_name in init_filtered:
            getattr(sub_envs[0], method_name)(deepcopy(init_filtered[col_name][0]))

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
    return sub_envs[0], goal_broadcast


def _clear_autoreset(world: Any) -> None:
    import numpy as np

    autoreset = getattr(getattr(world.envs, "unwrapped", world.envs), "_autoreset_envs", None)
    if autoreset is not None:
        if isinstance(autoreset, np.ndarray):
            world.envs.unwrapped._autoreset_envs = np.zeros((1,))
        else:
            for idx in range(len(autoreset)):
                autoreset[idx] = 0


def _compute_step_latent_metrics(
    *,
    world_model: Any,
    is_reward_fn: InteractionSensitiveLatentReward,
    uni_reward_fn: InteractionSensitiveLatentReward,
    z_hist: Any,
    p_hist: Any,
    a_hist: Any,
    z_next: Any,
    z_goal: Any,
) -> tuple[list[float], float, float]:
    import torch

    with torch.no_grad():
        weights, _, _ = is_reward_fn.compute_interaction_weights_from_model(
            world_model=world_model,
            z_hist=z_hist,
            proprio_hist=p_hist,
            action_hist=a_hist,
            no_grad=True,
        )
        out_is = is_reward_fn.compute_reward_from_weights(
            z_next=z_next,
            z_goal=z_goal,
            weights=weights,
            z_curr=z_hist[:, -1, :, :],
        )
        out_uni = uni_reward_fn.compute_reward_from_weights(
            z_next=z_next,
            z_goal=z_goal,
            weights=None,
            z_curr=z_hist[:, -1, :, :],
        )
        w_list = [float(x) for x in weights[0].detach().cpu().tolist()]
        r_is = float(out_is["reward"][0].item())
        r_uni = float(out_uni["reward"][0].item())
    return w_list, r_is, r_uni


def run_temporal_ws_diagnostics(
    *,
    world_model: Any,
    eval_dataset: Any,
    img_tf: Any,
    results_root: Path,
    ckpt_search_roots: list[Path],
    candidates: dict[str, Any],
    output_dir: Path,
    figures_dir: Path,
    device: str,
    eval_budget: int = 50,
    goal_offset_steps: int = 25,
    history_frames: int = 3,
    action_block: int = 5,
) -> dict[str, Any]:
    """Diagnostic 1: Live closed-loop PushT_AC w_s(t) + VideoSAUR mask attribution."""
    import numpy as np
    import stable_worldmodel as swm
    import torch
    import torch.nn.functional as F

    is_cfg = LatentRewardConfig(
        mode="is_dist",
        layer_mode="mean_all",
        aux_mode="action_proprio",
        direction="both",
        norm_mode="l1",
        sharpness_power=1.0,
        potential_shaping=False,
    )
    uni_cfg = LatentRewardConfig(mode="uniform_dist", use_hungarian=True)
    is_reward_fn = InteractionSensitiveLatentReward(is_cfg)
    uni_reward_fn = InteractionSensitiveLatentReward(uni_cfg)

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        render_mode="rgb_array",
        history_size=1,
        frame_skip=1,
        max_episode_steps=2 * eval_budget,
    )

    captured_calls: list[dict[str, torch.Tensor]] = []

    def _slot_hook(_mod: Any, _inp: Any, out: dict[str, Any]) -> None:
        masks = out["corrector"]["masks"][:, -1, :, :].detach().float().cpu()
        state = out["state"][:, -1, :, :].detach().float().cpu()
        captured_calls.append({"masks": masks, "state": state})

    hook_handle = world_model.slot_attention.register_forward_hook(_slot_hook)
    ep_reports: list[dict[str, Any]] = []
    fig_episodes: list[dict[str, Any]] = []

    try:
        for spec in candidates["temporal_ws_episodes"]:
            seed = int(spec["seed"])
            eval_pos = int(spec["eval_pos"])
            run_name = str(spec["run_name"])
            role = str(spec["role"])

            paired_json = results_root / "week1" / f"cjepa_cem_pusht_l2_s{seed}.json"
            paired_eps, paired_starts, _ = load_paired_eval_episodes(paired_json)
            ep_id = int(paired_eps[eval_pos])
            start_step = int(paired_starts[eval_pos])

            ckpt_path = find_ac_checkpoint(run_name, ckpt_search_roots)
            ac_policy, _ = load_ac_policy_from_checkpoint(
                ckpt_path=ckpt_path,
                world_model=world_model,
                img_transform=img_tf,
                device=device,
                exec_steps=1,
            )
            timed_policy = TimedPolicyWrapper(ac_policy)
            world.set_policy(timed_policy)

            sub_env, goal_broadcast = _init_world_paired_episode(
                world, eval_dataset, ep_id, start_step, goal_offset_steps
            )
            timed_policy.reset_policy_state()

            prop_mean_t = ac_policy._prop_mean_t
            prop_std_t = ac_policy._prop_std_t
            z_ring: deque[torch.Tensor] = deque(maxlen=history_frames)
            p_ring: deque[torch.Tensor] = deque(maxlen=history_frames)
            a_ring: deque[torch.Tensor] = deque(maxlen=history_frames)

            z0_anchor: torch.Tensor | None = None
            key_steps = {0, 10, 20, 30, 45}
            captured_keyframes: dict[int, dict[str, Any]] = {}
            trace_steps: list[dict[str, Any]] = []
            solved = False
            first_success: int | None = None

            for step_t in range(int(eval_budget)):
                captured_calls.clear()
                pre_obs_rgb = to_uint8_hwc(world.infos["pixels"][0])
                pre_kin = _extract_kinematics(sub_env, world.infos)
                pre_cov = compute_pusht_coverage_pct(sub_env)
                p_raw = torch.as_tensor(world.infos["proprio"][0, -1, :], device=device, dtype=torch.float32)
                p_norm = ((p_raw - prop_mean_t) / prop_std_t).unsqueeze(0)

                world.infos.update(deepcopy(goal_broadcast))
                world.step()
                _clear_autoreset(world)

                if bool(world.terminateds[0]):
                    solved = True
                    if first_success is None:
                        first_success = step_t + 1

                # captured_calls[0] is always the live observation encode inside PushTACPolicy
                obs_cap = captured_calls[0]
                z_curr = obs_cap["state"].to(device)  # (1, 4, 128)
                masks_flat = obs_cap["masks"][0]  # (4, 196)
                side = int(round(math.sqrt(masks_flat.shape[-1])))
                masks_2d = masks_flat.reshape(4, side, side).numpy()

                if z0_anchor is None:
                    z0_anchor = z_curr.detach().clone()

                _, col_ind_t = align_slots_to_reference(
                    slots=z_curr, reference=z0_anchor, cost_type="mse", return_indices=True
                )
                perm = [int(x) for x in col_ind_t[0].tolist()]

                lat = ac_policy._last_eval_latents
                a_curr = lat["a_chunk_norm"].to(device=device, dtype=torch.float32)
                z_goal = lat["z_goal"].to(device=device, dtype=torch.float32)

                z_ring.append(z_curr)
                p_ring.append(p_norm)
                a_ring.append(a_curr)
                z_list, p_list, a_list = list(z_ring), list(p_ring), list(a_ring)
                while len(z_list) < history_frames:
                    z_list.insert(0, z_list[0])
                    p_list.insert(0, p_list[0])
                    a_list.insert(0, a_list[0])

                # Encode post-step frame cleanly for next latent reward
                post_obs_rgb = to_uint8_hwc(world.infos["pixels"][0])
                post_cov = compute_pusht_coverage_pct(sub_env)
                env_rew = float(world.rewards[0])

                with torch.no_grad():
                    from ac.policy import _encode_single_frame_slots

                    z_next = _encode_single_frame_slots(
                        world_model=world_model,
                        frames_batch=world.infos["pixels"],
                        img_transform=img_tf,
                        device=device,
                        prev_slot=z_curr,
                        use_amp=False,
                    )

                w_raw, r_is, r_uni = _compute_step_latent_metrics(
                    world_model=world_model,
                    is_reward_fn=is_reward_fn,
                    uni_reward_fn=uni_reward_fn,
                    z_hist=torch.stack(z_list, dim=1),
                    p_hist=torch.stack(p_list, dim=1),
                    a_hist=torch.stack(a_list, dim=1),
                    z_next=z_next,
                    z_goal=z_goal,
                )
                w_aligned = [w_raw[perm[s]] for s in range(4)]

                attr = _attribute_slots_to_entities(
                    masks_2d,
                    agent_xy=(pre_kin["agent_x"], pre_kin["agent_y"]),
                    block_xy=(pre_kin["block_x"], pre_kin["block_y"]),
                )
                p_slot = attr["pusher_slot"]
                b_slot = attr["tblock_slot"]
                bg_slots = attr["bg_slots"]

                top_raw_slot = int(np.argmax(w_raw))
                top_role = (
                    "Pusher"
                    if top_raw_slot == p_slot
                    else ("T-Block" if top_raw_slot == b_slot else "BG")
                )

                trace_steps.append(
                    {
                        "step": step_t,
                        "pre_cov_pct": round(pre_cov, 3),
                        "post_cov_pct": round(post_cov, 3),
                        "env_reward": round(env_rew, 3),
                        "r_is_dist": round(r_is, 4),
                        "r_uniform": round(r_uni, 4),
                        "w_raw": [round(x, 5) for x in w_raw],
                        "w_aligned": [round(x, 5) for x in w_aligned],
                        "perm_to_anchor": perm,
                        "pusher_slot_raw": p_slot,
                        "tblock_slot_raw": b_slot,
                        "w_pusher": round(w_raw[p_slot], 5),
                        "w_tblock": round(w_raw[b_slot], 5),
                        "w_bg_mean": round(statistics.fmean(w_raw[s] for s in bg_slots), 5),
                        "top_w_slot_raw": top_raw_slot,
                        "top_w_role": top_role,
                        "block_angle_err_deg": round(pre_kin["block_angle_err_deg"], 2),
                        "pusher_to_block_dist_px": round(pre_kin["pusher_to_block_dist_px"], 2),
                    }
                )

                if step_t in key_steps:
                    mask_t = torch.from_numpy(masks_2d[top_raw_slot])[None, None, :, :]
                    mask_up = F.interpolate(
                        mask_t, size=(pre_obs_rgb.shape[0], pre_obs_rgb.shape[1]), mode="bilinear", align_corners=False
                    )[0, 0].numpy()
                    captured_keyframes[step_t] = {
                        "rgb": pre_obs_rgb,
                        "mask_up": mask_up,
                        "cov": pre_cov,
                        "w_max": w_raw[top_raw_slot],
                        "top_role": top_role,
                        "top_slot": top_raw_slot,
                    }

            summary_ep = {
                "role": role,
                "run_name": run_name,
                "seed": seed,
                "eval_pos": eval_pos,
                "episode_idx": ep_id,
                "start_step": start_step,
                "solved": solved,
                "steps_to_success": first_success,
                "final_cov_pct": trace_steps[-1]["post_cov_pct"],
                "max_cov_pct": max(r["post_cov_pct"] for r in trace_steps),
                "env_return": round(sum(r["env_reward"] for r in trace_steps), 2),
                "w_pusher_mean": round(statistics.fmean(r["w_pusher"] for r in trace_steps), 4),
                "w_tblock_mean": round(statistics.fmean(r["w_tblock"] for r in trace_steps), 4),
                "w_bg_mean": round(statistics.fmean(r["w_bg_mean"] for r in trace_steps), 4),
                "frac_top_w_on_pusher": round(
                    sum(1 for r in trace_steps if r["top_w_role"] == "Pusher") / float(len(trace_steps)), 4
                ),
                "frac_top_w_on_tblock": round(
                    sum(1 for r in trace_steps if r["top_w_role"] == "T-Block") / float(len(trace_steps)), 4
                ),
                "steps": trace_steps,
            }
            ep_reports.append(summary_ep)
            fig_episodes.append({"summary": summary_ep, "keyframes": captured_keyframes})
    finally:
        hook_handle.remove()
        if hasattr(world, "close"):
            world.close()

    # Plot Fig 6: Temporal w_s + VideoSAUR masks across all 3 episodes
    fig = plt.figure(figsize=(16.5, 14.2))
    gs = gridspec.GridSpec(6, 5, figure=fig, height_ratios=[1.12, 0.92, 1.12, 0.92, 1.12, 0.92], hspace=0.48, wspace=0.25)
    key_list = [0, 10, 20, 30, 45]
    slot_colors = ["#D55E00", "#0072B2", "#009E73", "#CC79A7"]

    for ep_i, item in enumerate(fig_episodes):
        ep_sum = item["summary"]
        kfs = item["keyframes"]
        tr = ep_sum["steps"]
        t_axis = [r["step"] for r in tr]

        # Filmstrip row
        for col_i, kt in enumerate(key_list):
            ax = fig.add_subplot(gs[2 * ep_i, col_i])
            kf = kfs[kt]
            ax.imshow(kf["rgb"])
            ax.imshow(kf["mask_up"], cmap="jet", alpha=0.52, vmin=0.0, vmax=max(float(kf["mask_up"].max()), 1e-3))
            ax.set_title(
                f"t={kt} | cov={kf['cov']:.1f}%\nw_max={kf['w_max']:.3f} ({kf['top_role']})",
                fontsize=8.6,
            )
            ax.axis("off")
            if col_i == 0:
                ax.text(
                    -0.14,
                    0.5,
                    f"{ep_sum['role']}\ns{ep_sum['seed']} ep={ep_sum['episode_idx']} t0={ep_sum['start_step']}\n"
                    f"Final={ep_sum['final_cov_pct']:.1f}% ({'SOLVED' if ep_sum['solved'] else 'FAIL'})",
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=8.8,
                    fontweight="bold",
                )

        # Left time series: w_s(t) (aligned to anchor slot 0..3)
        ax_w = fig.add_subplot(gs[2 * ep_i + 1, 0:3])
        for s in range(4):
            ys = [r["w_aligned"][s] for r in tr]
            ax_w.plot(t_axis, ys, color=slot_colors[s], lw=1.8, label=f"Slot {s} (mean={statistics.fmean(ys):.3f})")
        ax_w.plot(t_axis, [r["w_pusher"] for r in tr], color="black", ls="--", lw=1.5, label=f"Attributed Pusher (mean={ep_sum['w_pusher_mean']:.3f})")
        ax_w.plot(t_axis, [r["w_tblock"] for r in tr], color="#555555", ls=":", lw=1.6, label=f"Attributed T-Block (mean={ep_sum['w_tblock_mean']:.3f})")
        ax_w.set_xlim(0, eval_budget - 1)
        ax_w.set_ylim(0.12, 0.42)
        ax_w.set_ylabel("Interaction Weight w_s")
        ax_w.set_title(
            f"Temporal w_s Dynamics — Pusher={ep_sum['w_pusher_mean']:.3f} vs T-Block={ep_sum['w_tblock_mean']:.3f} vs BG={ep_sum['w_bg_mean']:.3f}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_w.grid(True, alpha=0.25, ls="--")
        ax_w.legend(loc="upper right", ncol=3, fontsize=7.5, frameon=True, framealpha=0.9)
        if ep_i == len(fig_episodes) - 1:
            ax_w.set_xlabel("Evaluation Step t")

        # Right time series: coverage_pct(t) & r_IS-dist(t) vs r_uniform(t)
        ax_c = fig.add_subplot(gs[2 * ep_i + 1, 3:5])
        ax_r = ax_c.twinx()
        ax_c.plot(t_axis, [r["post_cov_pct"] for r in tr], color="#0072B2", lw=2.2, label="Coverage %")
        ax_r.plot(t_axis, [r["r_is_dist"] for r in tr], color="#D55E00", ls="-", lw=1.7, label="r_IS-dist")
        ax_r.plot(t_axis, [r["r_uniform"] for r in tr], color="#009E73", ls="--", lw=1.6, label="r_uniform")
        ax_c.set_xlim(0, eval_budget - 1)
        ax_c.set_ylim(0, 102)
        ax_c.set_ylabel("Coverage (%)", color="#0072B2")
        ax_r.set_ylabel("Step Latent Reward", color="#D55E00")
        ax_c.set_title(f"Coverage vs. Latent Rewards (envR={ep_sum['env_return']:.0f})", fontsize=9.5, fontweight="bold")
        ax_c.grid(True, alpha=0.25, ls="--")
        h1, l1 = ax_c.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax_c.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.8, frameon=True, framealpha=0.9)
        if ep_i == len(fig_episodes) - 1:
            ax_c.set_xlabel("Evaluation Step t")

    fig.suptitle(
        "Temporal Interaction Weights w_s(t) Overlaid on VideoSAUR Masks (Closed-Loop PushT_AC, is_dist H=3)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    _save_fig(fig, figures_dir, "fig6_temporal_ws_masks")

    out_payload = {"episodes": ep_reports}
    (output_dir / "temporal_ws_traces.json").write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Diagnostic 1 written: temporal_ws_traces.json + fig6_temporal_ws_masks")
    return out_payload


def _compose_4panel_frame(
    cem_rgb: Any,
    is_rgb: Any,
    uni_rgb: Any,
    goal_rgb: Any,
    title_text: str,
    panel_labels: tuple[str, str, str, str],
) -> Any:
    import numpy as np
    from PIL import Image, ImageDraw

    imgs = [Image.fromarray(to_uint8_hwc(x)) for x in (cem_rgb, is_rgb, uni_rgb)]
    w, h = imgs[0].size
    goal_img = Image.fromarray(to_uint8_hwc(goal_rgb)).resize((w, h), Image.Resampling.BILINEAR)
    imgs.append(goal_img)

    header_h = 28
    sub_h = 22
    sep = 4
    total_w = 4 * w + 3 * sep
    total_h = header_h + sub_h + h
    canvas = Image.new("RGB", (total_w, total_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title_text, fill=(245, 245, 250))

    for i, (im, lbl) in enumerate(zip(imgs, panel_labels)):
        x0 = i * (w + sep)
        canvas.paste(im, (x0, header_h + sub_h))
        col = (60, 210, 120) if i == 3 else (230, 235, 245)
        draw.text((x0 + 6, header_h + 4), lbl, fill=col)
        if i > 0:
            draw.rectangle([(x0 - sep, header_h), (x0 - 1, total_h - 1)], fill=(85, 85, 95))
    return np.asarray(canvas, dtype=np.uint8)


def _run_single_policy_rollout(
    *,
    world: Any,
    eval_dataset: Any,
    ep_id: int,
    start_step: int,
    goal_offset_steps: int,
    eval_budget: int,
    goal_broadcast: dict[str, Any],
    sub_env: Any,
    timed_policy: TimedPolicyWrapper,
) -> dict[str, Any]:
    timed_policy.reset_policy_state()
    frames = [to_uint8_hwc(world.infos["pixels"][0])]
    goal_rgb = to_uint8_hwc(world.infos["goal"][0])

    init_cov = compute_pusht_coverage_pct(sub_env)
    init_kin = _extract_kinematics(sub_env, world.infos)
    step_records: list[dict[str, Any]] = [
        {
            "step": 0,
            "cov_pct": init_cov,
            "env_reward": 0.0,
            "solved_so_far": False,
            **init_kin,
        }
    ]

    solved = False
    first_success: int | None = None
    total_env_rew = 0.0

    for step_t in range(int(eval_budget)):
        world.infos.update(deepcopy(goal_broadcast))
        world.step()
        _clear_autoreset(world)

        if bool(world.terminateds[0]):
            solved = True
            if first_success is None:
                first_success = step_t + 1

        cov = compute_pusht_coverage_pct(sub_env)
        rew = float(world.rewards[0])
        total_env_rew += rew
        kin = _extract_kinematics(sub_env, world.infos)
        frames.append(to_uint8_hwc(world.infos["pixels"][0]))
        step_records.append(
            {
                "step": step_t + 1,
                "cov_pct": cov,
                "env_reward": rew,
                "solved_so_far": solved,
                **kin,
            }
        )

    return {
        "frames": frames,
        "goal_rgb": goal_rgb,
        "solved": solved,
        "steps_to_success": first_success,
        "final_cov_pct": step_records[-1]["cov_pct"],
        "max_cov_pct": max(r["cov_pct"] for r in step_records),
        "env_return": total_env_rew,
        "steps": step_records,
    }


def run_three_way_rollout_comparison(
    *,
    world_model: Any,
    cache_dir: Path,
    dataset_name: str,
    eval_dataset: Any,
    img_tf: Any,
    results_root: Path,
    ckpt_search_roots: list[Path],
    candidates: dict[str, Any],
    output_dir: Path,
    figures_dir: Path,
    device: str,
    eval_budget: int = 50,
    goal_offset_steps: int = 25,
    action_block: int = 5,
    fps: int = 6,
) -> dict[str, Any]:
    """Diagnostic 2: 3-way synchronized PushT_CEM vs AC_IS vs AC_UNI videos & trajectories."""
    import datasets
    import numpy as np
    import stable_worldmodel as swm
    from sklearn import preprocessing

    raw_dataset = datasets.load_from_disk(str(cache_dir / dataset_name)).with_format("numpy")
    action_process = preprocessing.StandardScaler().fit(raw_dataset["action"][:])
    proprio_process = preprocessing.StandardScaler().fit(raw_dataset["proprio"][:])
    process = {"action": action_process, "proprio": proprio_process, "goal_proprio": proprio_process}
    transform = {"pixels": img_tf, "goal": img_tf}

    plan_cfg = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=action_block)
    solver = swm.solver.CEMSolver(
        model=world_model,
        batch_size=1,
        num_samples=300,
        var_scale=1.0,
        n_steps=30,
        topk=30,
        device=device,
        seed=0,
    )
    cem_policy = TimedPolicyWrapper(
        swm.policy.WorldModelPolicy(solver=solver, config=plan_cfg, process=process, transform=transform)
    )

    ckpt_is = find_ac_checkpoint("cjepa_ac_pusht_isdist_s0", ckpt_search_roots)
    ckpt_uni = find_ac_checkpoint("cjepa_ac_pusht_uniform_s0", ckpt_search_roots)
    ac_is_policy, _ = load_ac_policy_from_checkpoint(ckpt_is, world_model, img_tf, device=device, exec_steps=1)
    ac_uni_policy, _ = load_ac_policy_from_checkpoint(ckpt_uni, world_model, img_tf, device=device, exec_steps=1)
    timed_is = TimedPolicyWrapper(ac_is_policy)
    timed_uni = TimedPolicyWrapper(ac_uni_policy)

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        render_mode="rgb_array",
        history_size=1,
        frame_skip=1,
        max_episode_steps=2 * eval_budget,
    )

    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    ep_details: list[dict[str, Any]] = []
    filmstrip_rows: list[dict[str, Any]] = []

    try:
        for spec in candidates["compare_rollouts_episodes"]:
            seed = int(spec["seed"])
            eval_pos = int(spec["eval_pos"])
            role = str(spec["role"])

            paired_json = results_root / "week1" / f"cjepa_cem_pusht_l2_s{seed}.json"
            paired_eps, paired_starts, _ = load_paired_eval_episodes(paired_json)
            ep_id = int(paired_eps[eval_pos])
            start_step = int(paired_starts[eval_pos])

            method_runs: dict[str, dict[str, Any]] = {}
            for mkey, pol in (("cem", cem_policy), ("ac_is", timed_is), ("ac_uni", timed_uni)):
                world.set_policy(pol)
                sub_env, goal_bcast = _init_world_paired_episode(
                    world, eval_dataset, ep_id, start_step, goal_offset_steps
                )
                print(f"[Compare] Running {mkey} on {role} (s{seed} idx={eval_pos} ep={ep_id} t0={start_step})...")
                method_runs[mkey] = _run_single_policy_rollout(
                    world=world,
                    eval_dataset=eval_dataset,
                    ep_id=ep_id,
                    start_step=start_step,
                    goal_offset_steps=goal_offset_steps,
                    eval_budget=eval_budget,
                    goal_broadcast=goal_bcast,
                    sub_env=sub_env,
                    timed_policy=pol,
                )

            # Compose 4-panel synchronized GIF + MP4
            goal_rgb = method_runs["cem"]["goal_rgb"]
            comp_frames = []
            for t in range(eval_budget + 1):
                c_s = method_runs["cem"]["steps"][t]
                i_s = method_runs["ac_is"]["steps"][t]
                u_s = method_runs["ac_uni"]["steps"][t]
                comp_frames.append(
                    _compose_4panel_frame(
                        cem_rgb=method_runs["cem"]["frames"][t],
                        is_rgb=method_runs["ac_is"]["frames"][t],
                        uni_rgb=method_runs["ac_uni"]["frames"][t],
                        goal_rgb=goal_rgb,
                        title_text=f"{role} | s{seed} idx={eval_pos} (ep={ep_id}, t0={start_step}) | step={t}/{eval_budget}",
                        panel_labels=(
                            f"CEM cov={c_s['cov_pct']:.1f}%",
                            f"AC r_IS cov={i_s['cov_pct']:.1f}%",
                            f"AC Unif cov={u_s['cov_pct']:.1f}%",
                            "GOAL POSE",
                        ),
                    )
                )
            stem = videos_dir / f"compare_{role}_s{seed}_idx{eval_pos}_ep{ep_id}_t{start_step}"
            saved_vid_paths = save_video_frames(comp_frames, out_stem=stem, fmt="both", fps=fps)

            rec = {
                "role": role,
                "seed": seed,
                "eval_pos": eval_pos,
                "episode_idx": ep_id,
                "start_step": start_step,
                "video_files": [Path(p).name for p in saved_vid_paths],
                "methods": {
                    k: {
                        "solved": v["solved"],
                        "steps_to_success": v["steps_to_success"],
                        "final_cov_pct": round(v["final_cov_pct"], 2),
                        "max_cov_pct": round(v["max_cov_pct"], 2),
                        "env_return": round(v["env_return"], 2),
                        "steps": [
                            {sk: (round(sv, 3) if isinstance(sv, float) else sv) for sk, sv in srec.items()}
                            for srec in v["steps"]
                        ],
                    }
                    for k, v in method_runs.items()
                },
            }
            ep_details.append(rec)
            filmstrip_rows.append(
                {
                    "rec": rec,
                    "goal_rgb": goal_rgb,
                    "init_rgb": method_runs["cem"]["frames"][0],
                    "cem_final": method_runs["cem"]["frames"][-1],
                    "is_final": method_runs["ac_is"]["frames"][-1],
                    "uni_final": method_runs["ac_uni"]["frames"][-1],
                }
            )
    finally:
        if hasattr(world, "close"):
            world.close()

    # Plot Fig 7: 4-row qualitative final-pose + trajectory comparison
    fig = plt.figure(figsize=(16.2, 12.8))
    gs = gridspec.GridSpec(4, 6, figure=fig, width_ratios=[1, 1, 1, 1, 1.35, 1.35], hspace=0.42, wspace=0.26)
    colors = {"cem": "#0072B2", "ac_is": "#D55E00", "ac_uni": "#009E73"}
    labels = {"cem": "CEM (L2)", "ac_is": "AC r_IS (H=3)", "ac_uni": "AC Unif (H=3)"}

    for row_i, row in enumerate(filmstrip_rows):
        rec = row["rec"]
        panels = [
            (row["goal_rgb"], f"Goal Pose\n(ep={rec['episode_idx']}, t0={rec['start_step']})"),
            (row["cem_final"], f"CEM @ t=50\nFinal={rec['methods']['cem']['final_cov_pct']:.1f}%"),
            (row["is_final"], f"AC r_IS @ t=50\nFinal={rec['methods']['ac_is']['final_cov_pct']:.1f}%"),
            (row["uni_final"], f"AC Unif @ t=50\nFinal={rec['methods']['ac_uni']['final_cov_pct']:.1f}%"),
        ]
        for ci, (im, ttl) in enumerate(panels):
            ax = fig.add_subplot(gs[row_i, ci])
            ax.imshow(im)
            ax.set_title(ttl, fontsize=8.8, fontweight="bold")
            ax.axis("off")
            if ci == 0:
                ax.text(
                    -0.16,
                    0.5,
                    rec["role"].replace("_", "\n"),
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=9,
                    fontweight="bold",
                )

        # Coverage trajectory panel (col 4)
        ax_cov = fig.add_subplot(gs[row_i, 4])
        for mk in ("cem", "ac_is", "ac_uni"):
            steps = rec["methods"][mk]["steps"]
            ts = [s["step"] for s in steps]
            cs = [s["cov_pct"] for s in steps]
            ax_cov.plot(ts, cs, color=colors[mk], lw=2.0, label=labels[mk])
            st_ok = rec["methods"][mk]["steps_to_success"]
            if st_ok is not None:
                ax_cov.scatter([st_ok], [steps[st_ok]["cov_pct"]], color=colors[mk], marker="*", s=85, zorder=5)
        ax_cov.set_xlim(0, eval_budget)
        ax_cov.set_ylim(0, 102)
        ax_cov.set_ylabel("Block Coverage (%)")
        ax_cov.set_title("Coverage(t) (* = Solved)", fontsize=9.2, fontweight="bold")
        ax_cov.grid(True, alpha=0.25, ls="--")
        if row_i == 0:
            ax_cov.legend(loc="lower right", fontsize=7.5, frameon=True)
        if row_i == 3:
            ax_cov.set_xlabel("Step t")

        # Angle Error & Pusher-Block Distance panel (col 5)
        ax_ang = fig.add_subplot(gs[row_i, 5])
        for mk in ("cem", "ac_is", "ac_uni"):
            steps = rec["methods"][mk]["steps"]
            ts = [s["step"] for s in steps]
            angs = [s["block_angle_err_deg"] for s in steps]
            ax_ang.plot(ts, angs, color=colors[mk], lw=1.9, label=f"{labels[mk]} (final={angs[-1]:.0f}°)")
        ax_ang.set_xlim(0, eval_budget)
        ax_ang.set_ylim(0, 185)
        ax_ang.set_ylabel("Block Angle Error (°)")
        ax_ang.set_title("Orientation Error (°)", fontsize=9.2, fontweight="bold")
        ax_ang.grid(True, alpha=0.25, ls="--")
        ax_ang.legend(loc="upper right", fontsize=7.2, frameon=True)
        if row_i == 3:
            ax_ang.set_xlabel("Step t")

    fig.suptitle(
        "Qualitative 3-Way Comparison on Curated Paired Episodes (PushT_CEM vs. AC r_IS-dist vs. AC uniform)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    _save_fig(fig, figures_dir, "fig7_qualitative_filmstrip_comparison")

    out_payload = {"episodes": ep_details}
    (output_dir / "rollout_trajectories_detail.json").write_text(
        json.dumps(out_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[OK] Diagnostic 2 written: rollout_trajectories_detail.json + fig7 + {len(ep_details)} 4-panel videos")
    return out_payload


def run_imagination_and_ws_audit(
    *,
    world_model: Any,
    slots_dir: Path,
    ckpt_search_roots: list[Path],
    output_dir: Path,
    figures_dir: Path,
    device: str,
    history_frames: int = 3,
    action_block: int = 5,
    max_horizon: int = 5,
) -> dict[str, Any]:
    """Diagnostic 3: Compounding C-JEPA imagination error & w_s shift across h=1..5 on val split."""
    import numpy as np
    import torch

    val_dir = slots_dir / "val"
    norm_stats = json.loads((slots_dir / "norm_stats.json").read_text(encoding="utf-8"))
    act_mean = np.tile(np.asarray(norm_stats["action_mean"], dtype=np.float32), action_block)
    act_std = np.tile(np.maximum(np.asarray(norm_stats["action_std"], dtype=np.float32), 1e-6), action_block)
    prop_mean = np.asarray(norm_stats["proprio_mean"], dtype=np.float32)
    prop_std = np.maximum(np.asarray(norm_stats["proprio_std"], dtype=np.float32), 1e-6)

    val_slots = np.load(val_dir / "slots.npy", mmap_mode="r")
    val_actions = np.load(val_dir / "actions.npy", mmap_mode="r")
    val_proprios = np.load(val_dir / "proprios.npy", mmap_mode="r")
    ep_starts = np.load(val_dir / "ep_starts.npy")
    ep_lengths = np.load(val_dir / "ep_lengths.npy")

    min_t = (history_frames - 1) * action_block
    zh_list, ph_list, ah_list = [], [], []
    z_goal_list, p_goal_list = [], []
    gt_z_future: list[list[Any]] = [[] for _ in range(max_horizon)]
    gt_a_future: list[list[Any]] = [[] for _ in range(max_horizon)]

    for ep_i, ep_len_raw in enumerate(ep_lengths):
        start = int(ep_starts[ep_i])
        ep_len = int(ep_len_raw)
        goal_t = ep_len - 1
        max_t = goal_t - max_horizon * action_block
        if max_t <= min_t:
            continue
        zg = np.asarray(val_slots[start + goal_t], dtype=np.float32)
        pg = (np.asarray(val_proprios[start + goal_t], dtype=np.float32) - prop_mean) / prop_std

        for t in range(min_t, max_t + 1, action_block):
            zh = np.stack([val_slots[start + t - (history_frames - 1 - hk) * action_block] for hk in range(history_frames)], axis=0).astype(np.float32)
            ph = np.stack(
                [
                    (np.asarray(val_proprios[start + t - (history_frames - 1 - hk) * action_block], dtype=np.float32) - prop_mean) / prop_std
                    for hk in range(history_frames)
                ],
                axis=0,
            )
            ah = np.stack(
                [
                    (
                        np.asarray(
                            val_actions[start + t - (history_frames - 1 - hk) * action_block : start + t - (history_frames - 1 - hk) * action_block + action_block],
                            dtype=np.float32,
                        ).reshape(2 * action_block)
                        - act_mean
                    )
                    / act_std
                    for hk in range(history_frames)
                ],
                axis=0,
            )
            zh_list.append(zh)
            ph_list.append(ph)
            ah_list.append(ah)
            z_goal_list.append(zg)
            p_goal_list.append(pg)
            for h in range(max_horizon):
                t_act = start + t + h * action_block
                t_next = start + t + (h + 1) * action_block
                gt_a_future[h].append(
                    (np.asarray(val_actions[t_act : t_act + action_block], dtype=np.float32).reshape(2 * action_block) - act_mean)
                    / act_std
                )
                gt_z_future[h].append(np.asarray(val_slots[t_next], dtype=np.float32))

    zh_t = torch.from_numpy(np.stack(zh_list, axis=0)).to(device)
    ph_t = torch.from_numpy(np.stack(ph_list, axis=0)).to(device)
    ah_t = torch.from_numpy(np.stack(ah_list, axis=0)).to(device)
    zg_t = torch.from_numpy(np.stack(z_goal_list, axis=0)).to(device)
    pg_t = torch.from_numpy(np.stack(p_goal_list, axis=0)).to(device)
    gt_z_t = [torch.from_numpy(np.stack(arr, axis=0)).to(device) for arr in gt_z_future]
    gt_a_t = [torch.from_numpy(np.stack(arr, axis=0)).to(device) for arr in gt_a_future]

    ckpt_is = find_ac_checkpoint("cjepa_ac_pusht_isdist_s0", ckpt_search_roots)
    ckpt_uni = find_ac_checkpoint("cjepa_ac_pusht_uniform_s0", ckpt_search_roots)
    pol_is, meta_is = load_ac_policy_from_checkpoint(ckpt_is, world_model, None, device=device, exec_steps=1)
    pol_uni, _ = load_ac_policy_from_checkpoint(ckpt_uni, world_model, None, device=device, exec_steps=1)
    max_act_norm = float(meta_is["ac_config"].get("max_action_norm", 5.0))
    proprio_decoder = ProprioEmbedDecoder(world_model.proprio_encoder)

    regimes = [
        ("expert", None, 0.0),
        ("ac_is_clean", pol_is.actor, 0.0),
        ("ac_is_noisy", pol_is.actor, 0.15),
        ("ac_uni_clean", pol_uni.actor, 0.0),
        ("ac_uni_noisy", pol_uni.actor, 0.15),
    ]

    t_total = history_frames + int(world_model.predictor.pred_frames)
    audit_results: dict[str, Any] = {
        "num_val_episodes": int(len(ep_lengths)),
        "num_val_windows": int(zh_t.shape[0]),
        "max_horizon": int(max_horizon),
        "regimes": {},
    }

    expert_ws_by_h: list[torch.Tensor] = []
    expert_z_by_h: list[torch.Tensor] = []

    gen = torch.Generator(device=device).manual_seed(42)

    with torch.no_grad():
        p_emb_init = world_model.proprio_encoder(ph_t).float()
        a_emb_init = world_model.action_encoder(ah_t).float()
        emb_hist_init = torch.cat([zh_t, p_emb_init.unsqueeze(2), a_emb_init.unsqueeze(2)], dim=2)
        num_total_slots = int(emb_hist_init.shape[2])

        for rname, actor, noise_std in regimes:
            emb_hist = emb_hist_init.clone()
            z_curr = zh_t[:, -1].clone()
            p_curr = ph_t[:, -1].clone()
            per_h_stats: list[dict[str, float]] = []

            for h in range(max_horizon):
                if actor is None:
                    a_step = gt_a_t[h]
                else:
                    a_step = actor(z_curr, zg_t, p_curr, pg_t).float()
                    if noise_std > 0.0:
                        noise = torch.randn(a_step.shape, generator=gen, device=device, dtype=a_step.dtype) * noise_std
                        a_step = a_step + noise
                    a_step = a_step.clamp(-max_act_norm, max_act_norm)

                a_emb = world_model.action_encoder(a_step.unsqueeze(1)).float()
                step_emb = emb_hist.clone()
                step_emb[:, -1, -1, :] = a_emb[:, 0, :]

                pred_future, attn_list = predict_with_attention(world_model.predictor, step_emb, no_grad=True)
                z_next_raw = pred_future[:, 0, :4, :].float()
                z_next = align_slots_to_reference(slots=z_next_raw, reference=z_curr, cost_type="mse")
                p_next_emb = pred_future[:, 0, 4:5, :].float()
                p_next = proprio_decoder.decode(p_next_emb[:, 0, :], clip=8.0)

                w_s = compute_interaction_weights(
                    attn_list,
                    total_frames=t_total,
                    num_total_slots=num_total_slots,
                    num_visual_slots=4,
                    history_frames=history_frames,
                    layer_mode="mean_all",
                    aux_mode="action_proprio",
                    direction="both",
                    norm_mode="l1",
                )
                w_clamped = w_s.clamp(min=1e-12)
                entropy = float((-(w_clamped * w_clamped.log()).sum(dim=-1)).mean().item())
                w_max = float(w_s.max(dim=-1).values.mean().item())
                mse_vs_gt = float(
                    matched_slot_squared_distances(z_next, gt_z_t[h], cost_type="mse", normalize_by_dim=True)
                    .mean()
                    .item()
                )
                act_l2 = float((a_step - gt_a_t[h]).pow(2).sum(dim=-1).sqrt().mean().item())

                if rname == "expert":
                    expert_ws_by_h.append(w_s.detach().clone())
                    expert_z_by_h.append(z_next.detach().clone())
                    div_vs_exp = 0.0
                    ws_l1_shift = 0.0
                else:
                    div_vs_exp = float(
                        matched_slot_squared_distances(z_next, expert_z_by_h[h], cost_type="mse", normalize_by_dim=True)
                        .mean()
                        .item()
                    )
                    ws_l1_shift = float((w_s - expert_ws_by_h[h]).abs().sum(dim=-1).mean().item())

                per_h_stats.append(
                    {
                        "horizon": h + 1,
                        "slot_mse_vs_gt": round(mse_vs_gt, 6),
                        "slot_div_vs_expert": round(div_vs_exp, 6),
                        "action_l2_vs_expert": round(act_l2, 5),
                        "ws_entropy_nats": round(entropy, 5),
                        "ws_max_mean": round(w_max, 5),
                        "ws_l1_shift_vs_expert": round(ws_l1_shift, 5),
                    }
                )

                if h + 1 < max_horizon:
                    next_frame = torch.cat([z_next, p_next_emb, a_emb], dim=1)
                    emb_hist = torch.cat([emb_hist[:, 1:], next_frame.unsqueeze(1)], dim=1)
                    z_curr = z_next
                    p_curr = p_next

            audit_results["regimes"][rname] = per_h_stats

    # Plot Fig 8: Compounding Error & w_s Shift across Horizon h=1..5
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    hs = list(range(1, max_horizon + 1))
    reg_styles = [
        ("expert", "Expert Val Actions", "#222222", "-", "s"),
        ("ac_is_clean", "AC r_IS (clean)", "#D55E00", "-", "o"),
        ("ac_is_noisy", "AC r_IS (noise=0.15)", "#E69F00", "--", "o"),
        ("ac_uni_clean", "AC Unif (clean)", "#009E73", "-", "^"),
        ("ac_uni_noisy", "AC Unif (noise=0.15)", "#56B4E9", "--", "^"),
    ]

    for rname, lbl, col, ls, mk in reg_styles:
        recs = audit_results["regimes"][rname]
        axes[0].plot(hs, [r["slot_mse_vs_gt"] for r in recs], color=col, ls=ls, marker=mk, lw=2.0, label=lbl)
        axes[1].plot(hs, [r["ws_max_mean"] for r in recs], color=col, ls=ls, marker=mk, lw=2.0, label=lbl)
        if rname != "expert":
            axes[2].plot(hs, [r["ws_l1_shift_vs_expert"] for r in recs], color=col, ls=ls, marker=mk, lw=2.0, label=lbl)

    axes[0].axvline(3, color="#666666", ls=":", lw=1.4)
    axes[0].set_title("(a) Compounding World-Model Slot MSE vs. GT")
    axes[0].set_xlabel("Autoregressive Imagination Horizon h")
    axes[0].set_ylabel("Matched Slot MSE (normalized)")
    axes[0].set_xticks(hs)

    axes[1].axhline(0.25, color="#888888", ls=":", lw=1.2, label="Uniform (0.25)")
    axes[1].set_title("(b) Mean Peak Interaction Weight max(w_s)")
    axes[1].set_xlabel("Imagination Horizon h")
    axes[1].set_ylabel("Mean max_s w_s")
    axes[1].set_xticks(hs)

    axes[2].axvline(3, color="#666666", ls=":", lw=1.4)
    axes[2].set_title("(c) Policy-Induced Attention Shift ||w_pi - w_exp||_1")
    axes[2].set_xlabel("Imagination Horizon h")
    axes[2].set_ylabel("L1 Weight Shift vs. Expert")
    axes[2].set_xticks(hs)

    for ax in axes:
        ax.grid(True, alpha=0.25, ls="--")
    handles, lbls = axes[1].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=3, frameon=True)
    fig.suptitle(
        f"C-JEPA Imagination Rollout Audit on Held-Out Val Set (N={audit_results['num_val_windows']} Windows, 21 Episodes)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.80])
    _save_fig(fig, figures_dir, "fig8_imagination_error_and_ws_shift")

    (output_dir / "imagination_audit.json").write_text(json.dumps(audit_results, indent=2) + "\n", encoding="utf-8")
    print("[OK] Diagnostic 3 written: imagination_audit.json + fig8_imagination_error_and_ws_shift")
    return audit_results


def run_latency_breakdown(
    *,
    world_model: Any,
    cache_dir: Path,
    dataset_name: str,
    eval_dataset: Any,
    results_root: Path,
    img_tf: Any,
    ckpt_search_roots: list[Path],
    output_dir: Path,
    device: str,
    goal_offset_steps: int = 25,
    action_block: int = 5,
) -> dict[str, Any]:
    """Diagnostic 4a: CUDA-synchronized component latency micro-benchmark on Tesla T4."""
    import datasets
    import numpy as np
    import stable_worldmodel as swm
    import torch
    from sklearn import preprocessing
    from src.custom_codes.hungarian import hungarian_cost, reorder_slots_to_match_AP
    from ac.policy import _encode_single_frame_slots

    def _sync() -> None:
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _bench(fn: Any, n_warmup: int = 5, n_iters: int = 30) -> dict[str, float]:
        for _ in range(n_warmup):
            fn()
        _sync()
        times_ms = []
        for _ in range(n_iters):
            _sync()
            t0 = time.perf_counter()
            fn()
            _sync()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return {
            "mean_ms": round(statistics.fmean(times_ms), 4),
            "std_ms": round(statistics.pstdev(times_ms), 4),
            "median_ms": round(statistics.median(times_ms), 4),
        }

    ckpt_is = find_ac_checkpoint("cjepa_ac_pusht_isdist_s0", ckpt_search_roots)
    ac_policy, _ = load_ac_policy_from_checkpoint(ckpt_is, world_model, img_tf, device=device, exec_steps=1)

    raw_dataset = datasets.load_from_disk(str(cache_dir / dataset_name)).with_format("numpy")
    action_process = preprocessing.StandardScaler().fit(raw_dataset["action"][:])
    proprio_process = preprocessing.StandardScaler().fit(raw_dataset["proprio"][:])
    process = {"action": action_process, "proprio": proprio_process, "goal_proprio": proprio_process}
    transform = {"pixels": img_tf, "goal": img_tf}

    breakdown: dict[str, Any] = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ac_components": {},
        "cem_components": {},
    }

    with torch.no_grad():
        for bsz in (1, 4):
            fake_rgb = np.random.randint(0, 255, size=(bsz, 1, 224, 224, 3), dtype=np.uint8)
            z_t = torch.randn(bsz, 4, 128, device=device, dtype=torch.float32)
            z_g = torch.randn(bsz, 4, 128, device=device, dtype=torch.float32)
            p_t = torch.randn(bsz, 4, device=device, dtype=torch.float32)
            p_g = torch.randn(bsz, 4, device=device, dtype=torch.float32)

            enc_stats = _bench(
                lambda: _encode_single_frame_slots(world_model, fake_rgb, img_tf, torch.device(device), prev_slot=z_t),
                n_warmup=5,
                n_iters=25,
            )
            act_stats = _bench(lambda: ac_policy.actor(z_t, z_g, p_t, p_g), n_warmup=10, n_iters=50)

            info_dict = {
                "pixels": fake_rgb,
                "goal": fake_rgb,
                "proprio": np.zeros((bsz, 1, 4), dtype=np.float32),
                "goal_proprio": np.zeros((bsz, 1, 4), dtype=np.float32),
            }

            def _ac_decision() -> None:
                ac_policy.reset()
                # Pre-warm goal cache so steady-state closed-loop step matches eval loop
                ac_policy._cached_z_goal = z_g
                ac_policy._cached_p_goal = p_g
                ac_policy.get_action(info_dict)

            e2e_stats = _bench(_ac_decision, n_warmup=5, n_iters=25)
            breakdown["ac_components"][f"batch_{bsz}"] = {
                "videosaur_encode": enc_stats,
                "actor_forward": act_stats,
                "e2e_ac_decision": e2e_stats,
                "per_env_step_ms": round(e2e_stats["mean_ms"] / float(bsz), 4),
            }

        # CEM components (B=300 sample batch)
        z_pred_300 = torch.randn(300, 4, 128, device=device)
        z_goal_300 = torch.randn(300, 4, 128, device=device)
        z_roll_300 = torch.randn(300, 5, 6, 128, device=device)
        emb_300 = torch.randn(300, 3, 6, 128, device=device)

        breakdown["cem_components"]["predictor_1step_b300"] = _bench(
            lambda: world_model.predictor.inference(emb_300) if hasattr(world_model.predictor, "inference") else predict_with_attention(world_model.predictor, emb_300, no_grad=True),
            n_warmup=3,
            n_iters=15,
        )
        breakdown["cem_components"]["cpu_hungarian_5steps_b300"] = _bench(
            lambda: (
                [reorder_slots_to_match_AP(z_roll_300, z_goal_300, cost_type="mse", slot_dim=4) for _ in range(5)],
                hungarian_cost(z_pred_300[:, None], z_goal_300[:, None], cost_type="mse"),
            ),
            n_warmup=2,
            n_iters=5,
        )
        breakdown["cem_components"]["gpu_hungarian_5steps_b300"] = _bench(
            lambda: (
                [align_slots_to_reference(z_roll_300[:, 0, :4, :], z_goal_300, cost_type="mse") for _ in range(5)],
                matched_slot_squared_distances(z_pred_300, z_goal_300, cost_type="mse", normalize_by_dim=True),
            ),
            n_warmup=5,
            n_iters=25,
        )

        # Full single-env CEM decision (1 warmup + 2 timed calls)
        plan_cfg = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=action_block)
        cem_solver = swm.solver.CEMSolver(
            model=world_model,
            batch_size=1,
            num_samples=300,
            var_scale=1.0,
            n_steps=30,
            topk=30,
            device=device,
            seed=0,
        )
        cem_pol = swm.policy.WorldModelPolicy(solver=cem_solver, config=plan_cfg, process=process, transform=transform)
        cem_world = swm.World(
            env_name="swm/PushT-v1",
            num_envs=1,
            image_shape=(224, 224),
            render_mode="rgb_array",
            history_size=1,
            frame_skip=1,
            max_episode_steps=10,
        )
        try:
            cem_world.set_policy(cem_pol)
            paired_eps, paired_starts, _ = load_paired_eval_episodes(
                results_root / "week1" / "cjepa_cem_pusht_l2_s0.json"
            )
            _init_world_paired_episode(
                cem_world,
                eval_dataset,
                ep_id=int(paired_eps[0]),
                start_step=int(paired_starts[0]),
                goal_offset_steps=goal_offset_steps,
            )
            cem_info = deepcopy(cem_world.infos)

            def _one_cem_decision() -> None:
                if hasattr(cem_pol, "_action_buffer") and cem_pol._action_buffer is not None:
                    cem_pol._action_buffer.clear()
                if hasattr(cem_pol, "_next_init"):
                    cem_pol._next_init = None
                for cattr in ("_init_cached_info", "_goal_cached_info"):
                    if hasattr(world_model, cattr):
                        delattr(world_model, cattr)
                cem_pol.get_action(deepcopy(cem_info))

            breakdown["cem_components"]["full_cem_decision_b1"] = _bench(_one_cem_decision, n_warmup=1, n_iters=2)
        finally:
            if hasattr(cem_world, "close"):
                cem_world.close()

    (output_dir / "latency_breakdown.json").write_text(json.dumps(breakdown, indent=2) + "\n", encoding="utf-8")
    print("[OK] Diagnostic 4a written: latency_breakdown.json")
    return breakdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Group G23 Week 5 GPU diagnostics.")
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", "temporal_ws", "compare_rollouts", "imag_audit", "latency"],
    )
    parser.add_argument("--policy", default="pusht_videosaur_1_epoch_30")
    parser.add_argument("--dataset-name", default="pusht_expert_train")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--slots-dir", default=None)
    parser.add_argument("--repo-dir", default="/kaggle/working/cjepa")
    parser.add_argument("--results-root", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--candidates-json", default=str(PROJECT_ROOT / "results/week5/week5_failure_candidates.json"))
    parser.add_argument("--ckpt-roots", nargs="*", default=None)
    parser.add_argument("--output-dir", default="/kaggle/working/results/week5")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--goal-offset-steps", type=int, default=25)
    parser.add_argument("--history-frames", type=int, default=3)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--fps", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    add_cjepa_paths(args.repo_dir)
    import stable_worldmodel as swm
    import torch

    device = (
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    cache_roots = [Path(args.cache_dir)] if args.cache_dir else []
    cache_roots.extend([Path("/kaggle/working/swm_cache"), Path("/kaggle/input")])
    resolved_cache = _auto_find_dir_with_file(f"{args.policy}_object.ckpt", cache_roots)
    if resolved_cache is None:
        raise FileNotFoundError(f"Could not find {args.policy}_object.ckpt in {cache_roots}.")

    slots_roots = [Path(args.slots_dir)] if args.slots_dir else []
    slots_roots.extend([Path("/kaggle/working/pusht_slots_mmap"), Path("/kaggle/input")])
    resolved_slots = _auto_find_dir_with_file("manifest.json", slots_roots, required_subpath="val/slots.npy")
    if resolved_slots is None and args.mode in ("all", "imag_audit"):
        raise FileNotFoundError(f"Could not find staged val/slots.npy in {slots_roots}.")

    ckpt_roots = [Path(p) for p in args.ckpt_roots] if args.ckpt_roots else [
        Path("/kaggle/working/checkpoints"),
        Path("/kaggle/working"),
        Path("/kaggle/input"),
    ]

    out_dir = Path(args.output_dir)
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    os.environ["STABLEWM_HOME"] = str(resolved_cache)

    candidates = json.loads(Path(args.candidates_json).read_text(encoding="utf-8"))
    results_root = Path(args.results_root)

    world_model = swm.policy.AutoCostModel(args.policy, str(resolved_cache))
    hf_patched = patch_unpickled_hf_configs(world_model)
    world_model = world_model.to(device).eval()
    world_model.requires_grad_(False)
    print(f"[Week 5] Device={device} | cache={resolved_cache} | slots={resolved_slots} | hf_patched={hf_patched}")

    img_tf = _build_img_transform()
    eval_dataset = swm.data.VideoDataset(args.dataset_name, cache_dir=str(resolved_cache))

    if args.mode in ("all", "temporal_ws"):
        run_temporal_ws_diagnostics(
            world_model=world_model,
            eval_dataset=eval_dataset,
            img_tf=img_tf,
            results_root=results_root,
            ckpt_search_roots=ckpt_roots,
            candidates=candidates,
            output_dir=out_dir,
            figures_dir=figures_dir,
            device=device,
            eval_budget=args.eval_budget,
            goal_offset_steps=args.goal_offset_steps,
            history_frames=args.history_frames,
            action_block=args.action_block,
        )

    if args.mode in ("all", "compare_rollouts"):
        run_three_way_rollout_comparison(
            world_model=world_model,
            cache_dir=resolved_cache,
            dataset_name=args.dataset_name,
            eval_dataset=eval_dataset,
            img_tf=img_tf,
            results_root=results_root,
            ckpt_search_roots=ckpt_roots,
            candidates=candidates,
            output_dir=out_dir,
            figures_dir=figures_dir,
            device=device,
            eval_budget=args.eval_budget,
            goal_offset_steps=args.goal_offset_steps,
            action_block=args.action_block,
            fps=args.fps,
        )

    if args.mode in ("all", "imag_audit"):
        assert resolved_slots is not None
        run_imagination_and_ws_audit(
            world_model=world_model,
            slots_dir=resolved_slots,
            ckpt_search_roots=ckpt_roots,
            output_dir=out_dir,
            figures_dir=figures_dir,
            device=device,
            history_frames=args.history_frames,
            action_block=args.action_block,
            max_horizon=5,
        )

    if args.mode in ("all", "latency"):
        run_latency_breakdown(
            world_model=world_model,
            cache_dir=resolved_cache,
            dataset_name=args.dataset_name,
            eval_dataset=eval_dataset,
            results_root=results_root,
            img_tf=img_tf,
            ckpt_search_roots=ckpt_roots,
            output_dir=out_dir,
            device=device,
            goal_offset_steps=args.goal_offset_steps,
            action_block=args.action_block,
        )

    print(f"[OK] Week 5 GPU diagnostics ({args.mode}) complete in {out_dir}")


if __name__ == "__main__":
    main()
