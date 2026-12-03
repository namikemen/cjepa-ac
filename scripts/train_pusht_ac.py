#!/usr/bin/env python3
"""Train closed-loop PushT_AC (TD3+BC + r_IS-dist + optional C-JEPA imagination) with auto-resume."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ac.imagination import ImaginationConfig, ProprioEmbedDecoder, rollout_cjepa_imagination
from ac.latent_buffer import HERConfig, OfflineLatentReplayBuffer
from ac.latent_reward import InteractionSensitiveLatentReward, LatentRewardConfig
from ac.networks import PushTACConfig, count_parameters
from ac.policy import OnlineLatentRewardTracker, PushTACPolicy, load_paired_eval_episodes
from ac.td3_bc import PushTACAgent, TD3BCConfig
from diagnostics.audit_cjepa_ckpt import add_cjepa_paths, patch_unpickled_hf_configs
from diagnostics.eval_harness import TimedPolicyWrapper, evaluate_pusht_unified, save_eval_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PushT_AC with latent reward r_IS-dist.")
    # Paths & naming
    parser.add_argument("--slots-dir", default=None, help="Staged mmap slots dir (auto-discovered if omitted)")
    parser.add_argument("--cache-dir", default="/kaggle/working/swm_cache", help="Absolute SWM cache dir")
    parser.add_argument("--repo-dir", default="/kaggle/working/cjepa", help="Path to cloned cjepa repo")
    parser.add_argument("--policy", default="pusht_videosaur_1_epoch_30", help="Pretrained C-JEPA checkpoint prefix")
    parser.add_argument("--dataset-name", default="pusht_expert_train", help="SWM dataset directory name for env eval")
    parser.add_argument("--output-dir", default="results/week3", help="Directory to write metrics & eval JSON")
    parser.add_argument("--ckpt-dir", default="checkpoints/week3", help="Directory for latest.pt and best.pt")
    parser.add_argument("--run-name", default=None, help="Run name (default: cjepa_ac_pusht_<reward_tag>_s<seed>)")
    parser.add_argument("--paired-eval-json", default=None, help="Week 1 paired eval JSON for zero-bias comparison")

    # Data & reward
    parser.add_argument(
        "--preload-ram",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preload train slots.npy into CPU RAM (mmap=False) to avoid Kaggle FUSE seek bottleneck",
    )
    parser.add_argument("--history-frames", type=int, default=3, help="History frames fed to C-JEPA")
    parser.add_argument("--action-block", type=int, default=5, help="Env steps per action chunk")
    parser.add_argument("--reward-mode", default="is_dist", choices=["is_dist", "uniform_dist"])
    parser.add_argument("--reward-tag", default=None, help="Tag for run naming (e.g., isdist, isdist_offline, uniform)")
    parser.add_argument("--her-min-offset", type=int, default=5)
    parser.add_argument("--her-max-offset", type=int, default=40)
    parser.add_argument("--her-future-prob", type=float, default=0.8)
    parser.add_argument("--her-final-prob", type=float, default=0.1)
    parser.add_argument("--her-random-prob", type=float, default=0.1)

    # Architecture & TD3+BC
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bc-alpha", type=float, default=2.5)
    parser.add_argument("--policy-delay", type=int, default=2)
    parser.add_argument("--max-action-norm", type=float, default=5.0)
    parser.add_argument("--critic-loss-type", default="huber", choices=["huber", "mse"])
    parser.add_argument("--no-goal-proprio", action="store_true", help="Disable p_goal input to Actor-Critic")
    parser.add_argument("--use-done-mask", action="store_true", help="Mask TD target with HER done flag")

    # Imagination
    parser.add_argument("--imag-horizon", type=int, default=3, help="0 disables C-JEPA imagination (offline-only)")
    parser.add_argument("--imag-batch-size", type=int, default=64)
    parser.add_argument("--imag-every", type=int, default=2)
    parser.add_argument("--imag-warmup-steps", type=int, default=10000)
    parser.add_argument("--imag-noise-std", type=float, default=0.15)
    parser.add_argument("--imag-critic-weight", type=float, default=0.5)
    parser.add_argument("--imag-actor-weight", type=float, default=0.25)

    # Checkpointing & evaluation
    parser.add_argument("--resume", default="auto", choices=["auto", "never"])
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--val-every", type=int, default=2500)
    parser.add_argument("--eval-every", type=int, default=20000)
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument("--final-eval-episodes", type=int, default=50)
    parser.add_argument("--ac-exec-steps", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--goal-offset-steps", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--max-wall-hours", type=float, default=9.5)
    parser.add_argument("--skip-final-eval", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", default="cjepa-g23")
    parser.add_argument("--wandb-entity", default=None)
    return parser.parse_args()


def _auto_find_slots_dir(slots_dir_arg: str | None) -> Path:
    roots: list[Path] = []
    if slots_dir_arg:
        p = Path(slots_dir_arg)
        if (p / "manifest.json").is_file() and (p / "train" / "slots.npy").is_file():
            return p
        roots.append(p)
    roots.extend([Path("/kaggle/input"), Path("/kaggle/working"), PROJECT_ROOT])

    for root in roots:
        if not root.exists():
            continue
        for hit in sorted(root.rglob("manifest.json")):
            if hit.is_file() and (hit.parent / "train" / "slots.npy").is_file():
                return hit.parent
    raise FileNotFoundError(
        "Could not locate staged slots directory (manifest.json + train/slots.npy). "
        "Attach ikenote/cjepa-g23-stage-slots or pass --slots-dir."
    )


def _build_img_transform() -> Any:
    import stable_pretraining as spt
    import torch
    from torchvision.transforms import v2 as transforms

    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=196),
            transforms.CenterCrop(size=196),
        ]
    )


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    import torch

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _build_reward_config(reward_mode: str) -> LatentRewardConfig:
    if reward_mode == "uniform_dist":
        return LatentRewardConfig(
            mode="uniform_dist",
            use_hungarian=True,
            align_next_to_curr=True,
            cost_type="mse",
            normalize_by_dim=False,
            potential_shaping=False,
        )
    # Gate W2 selected configuration: is_dist_all_both
    return LatentRewardConfig(
        mode="is_dist",
        use_hungarian=True,
        align_next_to_curr=True,
        cost_type="mse",
        normalize_by_dim=False,
        potential_shaping=False,
        layer_mode="mean_all",
        aux_mode="action_proprio",
        direction="both",
        norm_mode="l1",
        sharpness_power=1.0,
    )


def _compute_batch_rewards(
    world_model: Any,
    reward_fn: InteractionSensitiveLatentReward,
    batch: dict[str, Any],
    device: Any,
) -> Any:
    import torch

    use_amp = bool(device.type == "cuda" and reward_fn.config.mode == "is_dist")
    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = reward_fn.compute_reward_with_model(
                world_model=world_model,
                z_hist=batch["z_hist"],
                proprio_hist=batch["p_hist"],
                action_hist=batch["a_hist"],
                z_next=batch["z_next"],
                z_goal=batch["z_goal"],
                use_predicted_next=False,
            )
    return out["reward"].float()


def _select_eval_candidates(
    cache_dir: str,
    dataset_name: str,
    paired_eval_json: str | None,
    num_episodes: int,
    goal_offset_steps: int,
    seed: int,
) -> tuple[list[int], list[int], dict[str, Any] | None]:
    if paired_eval_json:
        eps, starts, meta = load_paired_eval_episodes(paired_eval_json, max_episodes=num_episodes)
        return eps, starts, meta

    import datasets
    import numpy as np

    ds_path = Path(cache_dir) / dataset_name
    raw_ds = datasets.load_from_disk(str(ds_path)).with_format("numpy")
    ep_indices, _ = np.unique(raw_ds["episode_idx"][:], return_index=True)
    ep_col = raw_ds["episode_idx"][:]
    step_col = raw_ds["step_idx"][:]
    ep_lens = np.array([int(np.max(step_col[ep_col == ep_id]) + 1) for ep_id in ep_indices])
    max_start_dict = {ep_id: ep_lens[i] - goal_offset_steps - 1 for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.array([max_start_dict[ep_id] for ep_id in ep_col])
    valid_mask = step_col <= max_start_per_row

    videos_dir = ds_path / "videos"
    if videos_dir.exists():
        avail = {int(p.name.split("_")[0]) for p in videos_dir.glob("*_pixels.mp4") if p.stat().st_size > 0}
        if 0 < len(avail) < len(ep_indices):
            valid_mask &= np.isin(ep_col, sorted(avail))

    ds_start = raw_ds.select(np.nonzero(valid_mask)[0])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds_start) - 1, size=min(num_episodes, len(ds_start) - 1), replace=False)
    return ds_start[idx]["episode_idx"].tolist(), ds_start[idx]["step_idx"].tolist(), None


def _run_closed_loop_eval(
    *,
    world_model: Any,
    actor: Any,
    norm_stats: dict[str, Any],
    ac_cfg: PushTACConfig,
    reward_fn: InteractionSensitiveLatentReward,
    cache_dir: str,
    dataset_name: str,
    paired_eval_json: str | None,
    num_episodes: int,
    num_envs: int,
    seed: int,
    goal_offset_steps: int,
    eval_budget: int,
    history_frames: int,
    action_block: int,
    exec_steps: int,
    device: Any,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import stable_worldmodel as swm

    img_tf = _build_img_transform()
    was_actor_train = bool(actor.training)
    actor.eval()

    episodes_idx, start_steps, paired_meta = _select_eval_candidates(
        cache_dir=cache_dir,
        dataset_name=dataset_name,
        paired_eval_json=paired_eval_json,
        num_episodes=num_episodes,
        goal_offset_steps=goal_offset_steps,
        seed=seed,
    )

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=num_envs,
        image_shape=(224, 224),
        render_mode="rgb_array",
        history_size=1,
        frame_skip=1,
        max_episode_steps=2 * eval_budget,
    )
    try:
        ac_policy = PushTACPolicy(
            world_model=world_model,
            actor=actor,
            norm_stats=norm_stats,
            img_transform=img_tf,
            ac_cfg=ac_cfg,
            device=device,
            exec_steps=exec_steps,
            action_block=action_block,
        )
        timed_policy = TimedPolicyWrapper(ac_policy)
        world.set_policy(timed_policy)

        tracker = OnlineLatentRewardTracker(
            world_model=world_model,
            reward_fn=reward_fn,
            norm_stats=norm_stats,
            img_transform=img_tf,
            policy=ac_policy,
            device=device,
            history_frames=history_frames,
            action_block=action_block,
        )
        eval_dataset = swm.data.VideoDataset(dataset_name, cache_dir=cache_dir)
        full_meta = dict(metadata or {})
        if paired_meta is not None:
            full_meta["paired_eval_meta"] = paired_meta

        results = evaluate_pusht_unified(
            world=world,
            dataset=eval_dataset,
            episodes_idx=episodes_idx,
            start_steps=start_steps,
            goal_offset_steps=goal_offset_steps,
            eval_budget=eval_budget,
            callables={"_set_state": "state", "_set_goal_state": "goal_state"},
            latent_reward_fn=tracker,
            metadata=full_meta,
        )
    finally:
        if hasattr(world, "close"):
            world.close()
        actor.requires_grad_(True)
        actor.train(was_actor_train)

    return results


def main() -> None:
    args = parse_args()

    default_tag = (
        ("uniform" if args.reward_mode == "uniform_dist" else "isdist")
        + ("_offline" if int(args.imag_horizon) == 0 else "")
    )
    reward_tag = args.reward_tag or default_tag
    run_name = args.run_name or f"cjepa_ac_pusht_{reward_tag}_s{args.seed}"

    cache_dir = str(Path(args.cache_dir).expanduser().resolve())
    os.environ["STABLEWM_HOME"] = cache_dir
    add_cjepa_paths(args.repo_dir)

    import numpy as np
    import stable_worldmodel as swm
    import torch

    torch.set_num_threads(2)

    random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    slots_dir = _auto_find_slots_dir(args.slots_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ckpt_dir = Path(args.ckpt_dir) / run_name
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt_path = run_ckpt_dir / "latest.pt"
    best_ckpt_path = run_ckpt_dir / "best.pt"
    history_json_path = out_dir / f"{run_name}_train_history.json"
    eval_json_path = out_dir / f"{run_name}.json"
    summary_csv_path = out_dir / "summary.csv"

    print("=" * 72)
    print(f"PushT_AC Training | run_name={run_name} | device={device} | slots_dir={slots_dir}")
    print("=" * 72)

    if args.use_wandb:
        import wandb

        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config={**vars(args), "run_name": run_name},
        )

    # 1. Load frozen pre-trained Causal-JEPA world model
    world_model = swm.policy.AutoCostModel(args.policy, cache_dir)
    patched = patch_unpickled_hf_configs(world_model)
    world_model = world_model.to(device).eval()
    world_model.requires_grad_(False)
    proprio_decoder = ProprioEmbedDecoder(world_model.proprio_encoder)
    print(f"[Model] Loaded {args.policy} (hf_configs_patched={patched})")

    # 2. Load staged offline latent buffer (sequential RAM preload by default)
    her_cfg = HERConfig(
        history_frames=args.history_frames,
        action_block=args.action_block,
        min_goal_offset=args.her_min_offset,
        max_goal_offset=args.her_max_offset,
        future_goal_prob=args.her_future_prob,
        final_goal_prob=args.her_final_prob,
        random_goal_prob=args.her_random_prob,
        include_goal_proprio=(not args.no_goal_proprio),
        normalize=True,
    )
    t_load0 = time.perf_counter()
    train_buf = OfflineLatentReplayBuffer.from_mmap_dir(
        slots_dir / "train",
        norm_stats_path=slots_dir / "norm_stats.json",
        config=her_cfg,
        mmap=(not args.preload_ram),
    )
    val_buf = OfflineLatentReplayBuffer.from_mmap_dir(
        slots_dir / "val",
        norm_stats_path=slots_dir / "norm_stats.json",
        config=her_cfg,
        mmap=False,
    )
    load_sec = time.perf_counter() - t_load0

    # Quick throughput smoke benchmark
    t_b0 = time.perf_counter()
    for _ in range(10):
        _ = train_buf.sample_batch(args.batch_size, rng=np_rng, as_torch=True, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    bench_batches_sec = 10.0 / max(time.perf_counter() - t_b0, 1e-6)
    print(
        f"[Buffer] preload_ram={args.preload_ram} loaded in {load_sec:.2f}s | "
        f"train={train_buf.num_episodes} eps ({train_buf.num_transitions} trans), "
        f"val={val_buf.num_episodes} eps ({val_buf.num_transitions} trans) | "
        f"sample_rate={bench_batches_sec:.1f} batches/s (B={args.batch_size})"
    )

    # 3. Build reward, architecture, imagination, and agent configs
    reward_cfg = _build_reward_config(args.reward_mode)
    reward_fn = InteractionSensitiveLatentReward(reward_cfg)

    ac_cfg = PushTACConfig(
        num_slots=int(train_buf._slots_arr.shape[1]),
        slot_dim=int(train_buf._slots_arr.shape[2]),
        proprio_dim=int(train_buf._proprios_arr.shape[1]),
        action_dim=int(args.action_block) * int(train_buf._actions_arr.shape[1]),
        use_goal_proprio=(not args.no_goal_proprio),
        max_action_norm=args.max_action_norm,
    )
    train_cfg = TD3BCConfig(
        gamma=args.gamma,
        tau=args.tau,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        policy_delay=args.policy_delay,
        bc_alpha=args.bc_alpha,
        use_done_mask=args.use_done_mask,
        critic_loss_type=args.critic_loss_type,
        cosine_total_steps=args.total_steps,
        imag_critic_weight=args.imag_critic_weight,
        imag_actor_weight=args.imag_actor_weight,
    )
    imag_cfg = ImaginationConfig(
        horizon=args.imag_horizon,
        batch_size=args.imag_batch_size,
        noise_std=args.imag_noise_std,
        every=args.imag_every,
        warmup_steps=args.imag_warmup_steps,
        critic_weight=args.imag_critic_weight,
        actor_weight=args.imag_actor_weight,
    )

    agent = PushTACAgent(ac_cfg=ac_cfg, train_cfg=train_cfg, device=device)
    print(
        f"[Agent] Actor params={count_parameters(agent.actor):,} "
        f"(encoder={count_parameters(agent.actor.encoder):,}), "
        f"Critic params={count_parameters(agent.critic):,} "
        f"(encoder={count_parameters(agent.critic.encoder):,})"
    )

    # Fixed validation batch for consistent offline validation curve
    val_rng = np.random.default_rng(args.seed + 9999)
    fixed_val_batch = val_buf.sample_batch(min(256, val_buf.num_transitions), rng=val_rng, as_torch=True, device=device)
    fixed_val_rewards = _compute_batch_rewards(world_model, reward_fn, fixed_val_batch, device)

    start_step = 0
    best_eval_score: tuple[float, ...] | None = None
    best_eval_metric: dict[str, Any] | None = None
    train_history: list[dict[str, Any]] = []

    if args.resume == "auto" and latest_ckpt_path.is_file():
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        agent.load_state_dict(ckpt["agent"])
        start_step = int(ckpt["step"])
        best_eval_score = tuple(ckpt["best_eval_score"]) if ckpt.get("best_eval_score") is not None else None
        best_eval_metric = ckpt.get("best_eval_metric")
        train_history = list(ckpt.get("train_history", []))
        rng_state = ckpt.get("rng_state", {})
        if "py" in rng_state:
            random.setstate(rng_state["py"])
        if "np_bitgen" in rng_state:
            np_rng.bit_generator.state = rng_state["np_bitgen"]
        if "torch_cpu" in rng_state:
            torch.set_rng_state(rng_state["torch_cpu"].cpu())
        if device.type == "cuda" and "torch_cuda" in rng_state:
            torch.cuda.set_rng_state(rng_state["torch_cuda"].cpu(), device=device)
        print(f"[Resume] Restored {latest_ckpt_path} at step={start_step}/{args.total_steps}")

    def _make_checkpoint(cur_step: int) -> dict[str, Any]:
        rng_payload: dict[str, Any] = {
            "py": random.getstate(),
            "np_bitgen": np_rng.bit_generator.state,
            "torch_cpu": torch.get_rng_state(),
        }
        if device.type == "cuda":
            rng_payload["torch_cuda"] = torch.cuda.get_rng_state(device=device)
        return {
            "step": int(cur_step),
            "run_name": run_name,
            "ac_config": ac_cfg.to_dict(),
            "train_config": train_cfg.to_dict(),
            "imag_config": imag_cfg.to_dict(),
            "reward_config": reward_cfg.to_dict(),
            "her_config": her_cfg.to_dict(),
            "norm_stats": train_buf.norm_stats,
            "history_frames": int(args.history_frames),
            "action_block": int(args.action_block),
            "agent": agent.state_dict(),
            "actor": agent.actor.state_dict(),
            "best_eval_score": list(best_eval_score) if best_eval_score is not None else None,
            "best_eval_metric": best_eval_metric,
            "train_history": train_history,
            "rng_state": rng_payload,
        }

    train_t0 = time.perf_counter()
    rolling_metrics: list[dict[str, float]] = []
    timed_out = False

    for step in range(start_step + 1, int(args.total_steps) + 1):
        real_batch = train_buf.sample_batch(args.batch_size, rng=np_rng, as_torch=True, device=device)
        real_rewards = _compute_batch_rewards(world_model, reward_fn, real_batch, device)

        imag_batch = None
        if imag_cfg.horizon > 0 and step >= imag_cfg.warmup_steps and (step % imag_cfg.every == 0):
            imag_batch = rollout_cjepa_imagination(
                world_model=world_model,
                actor=agent.actor,
                reward_fn=reward_fn,
                proprio_decoder=proprio_decoder,
                real_batch=real_batch,
                imag_cfg=imag_cfg,
                max_action_norm=ac_cfg.max_action_norm,
            )

        step_metrics = agent.update(real_batch=real_batch, real_rewards=real_rewards, imag_batch=imag_batch)
        rolling_metrics.append(step_metrics)

        if step % args.log_every == 0 or step == args.total_steps:
            elapsed = time.perf_counter() - train_t0
            keys = rolling_metrics[0].keys()
            avg_m = {k: statistics.fmean(m[k] for m in rolling_metrics) for k in keys}
            rolling_metrics.clear()

            log_rec: dict[str, Any] = {
                "step": step,
                "wall_sec": round(elapsed, 2),
                **{k: round(v, 6) for k, v in avg_m.items()},
            }
            if step % args.val_every == 0 or step == args.total_steps:
                val_m = agent.evaluate_latent_batch(fixed_val_batch, fixed_val_rewards)
                log_rec.update({k: round(v, 6) for k, v in val_m.items()})
                if args.eval_every <= 0:
                    val_score = (-val_m["val/action_mse"], -val_m["val/td_loss"])
                    if best_eval_score is None or val_score > best_eval_score:
                        best_eval_score = val_score
                        best_eval_metric = {"step": step, **val_m}
                        _atomic_torch_save(_make_checkpoint(step), best_ckpt_path)

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.total_steps):
                eval_res = _run_closed_loop_eval(
                    world_model=world_model,
                    actor=agent.actor,
                    norm_stats=train_buf.norm_stats,
                    ac_cfg=ac_cfg,
                    reward_fn=reward_fn,
                    cache_dir=cache_dir,
                    dataset_name=args.dataset_name,
                    paired_eval_json=args.paired_eval_json,
                    num_episodes=args.eval_episodes,
                    num_envs=args.num_envs,
                    seed=args.seed,
                    goal_offset_steps=args.goal_offset_steps,
                    eval_budget=args.eval_budget,
                    history_frames=args.history_frames,
                    action_block=args.action_block,
                    exec_steps=args.ac_exec_steps,
                    device=device,
                    metadata={"run_name": run_name, "step": step, "stage": "periodic_eval"},
                )
                sr = float(eval_res["success_rate"])
                cov_fin = float(eval_res["coverage_pct"]["final_mean"])
                cov_max = float(eval_res["coverage_pct"]["max_mean"])
                lat_ms = float(eval_res["inference_time_ms"]["per_env_step_ms"])
                log_rec.update(
                    {
                        "eval/success_rate": sr,
                        "eval/coverage_final": cov_fin,
                        "eval/coverage_max": cov_max,
                        "eval/inference_ms": lat_ms,
                    }
                )
                score = (sr, cov_fin, -log_rec.get("val/action_mse", avg_m["bc_loss"]))
                if best_eval_score is None or score > best_eval_score:
                    best_eval_score = score
                    best_eval_metric = {
                        "step": step,
                        "success_rate": sr,
                        "coverage_final": cov_fin,
                        "coverage_max": cov_max,
                    }
                    _atomic_torch_save(_make_checkpoint(step), best_ckpt_path)
                    print(
                        f"  [Best] step={step} -> sr={sr:.1f}%, cov_final={cov_fin:.1f}%, "
                        f"cov_max={cov_max:.1f}% saved to {best_ckpt_path}"
                    )

            train_history.append(log_rec)
            steps_per_sec = (step - start_step) / max(elapsed, 1e-6)
            val_str = (
                f" | val_bc={log_rec['val/action_mse']:.3f}"
                if "val/action_mse" in log_rec
                else ""
            )
            eval_str = (
                f" | eval_sr={log_rec['eval/success_rate']:.1f}% cov={log_rec['eval/coverage_final']:.1f}%"
                if "eval/success_rate" in log_rec
                else ""
            )
            print(
                f"[step {step:>6d}/{args.total_steps}] "
                f"q={log_rec['q_real_mean']:.2f} rew={log_rec['real_reward_mean']:.2f} "
                f"c_loss={log_rec['critic_loss']:.3f} bc={log_rec['bc_loss']:.3f} "
                f"act|={log_rec['action_abs_mean']:.2f} sat={log_rec['action_sat_frac']:.2f} "
                f"({steps_per_sec:.1f} it/s){val_str}{eval_str}"
            )
            if args.use_wandb:
                import wandb

                wandb.log({f"train/{k}": v for k, v in log_rec.items() if k != "step"}, step=step)

        if step % args.save_every == 0 or step == args.total_steps:
            _atomic_torch_save(_make_checkpoint(step), latest_ckpt_path)
            history_json_path.write_text(json.dumps(train_history, indent=2) + "\n", encoding="utf-8")

        if (time.perf_counter() - train_t0) / 3600.0 >= float(args.max_wall_hours) and step < args.total_steps:
            print(
                f"[WallBudget] Reached max_wall_hours={args.max_wall_hours} at step={step}. "
                f"Saving latest.pt for safe auto-resume."
            )
            _atomic_torch_save(_make_checkpoint(step), latest_ckpt_path)
            history_json_path.write_text(json.dumps(train_history, indent=2) + "\n", encoding="utf-8")
            timed_out = True
            break

    if not timed_out:
        _atomic_torch_save(_make_checkpoint(args.total_steps), latest_ckpt_path)
        if not best_ckpt_path.is_file():
            shutil.copy2(latest_ckpt_path, best_ckpt_path)
        history_json_path.write_text(json.dumps(train_history, indent=2) + "\n", encoding="utf-8")

        if not args.skip_final_eval:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            eval_actor = agent.actor
            eval_actor.load_state_dict(best_ckpt["actor"])
            best_step = int(best_ckpt.get("step", args.total_steps))

            print(
                f"\n[Final Eval] Running {args.final_eval_episodes} paired episodes from {best_ckpt_path} "
                f"(trained_step={best_step})..."
            )
            final_meta = {
                "run_name": run_name,
                "method": "ac",
                "policy": args.policy,
                "reward_tag": reward_tag,
                "seed": args.seed,
                "num_eval": args.final_eval_episodes,
                "num_envs": args.num_envs,
                "action_block": args.action_block,
                "ac_exec_steps": args.ac_exec_steps,
                "ac_checkpoint": str(best_ckpt_path),
                "ac_train_step": best_step,
                "ac_config": ac_cfg.to_dict(),
                "train_config": train_cfg.to_dict(),
                "imag_config": imag_cfg.to_dict(),
                "reward_config": reward_cfg.to_dict(),
                "paired_eval_json": args.paired_eval_json,
                "dataset_name": args.dataset_name,
                "device": str(device),
            }
            final_res = _run_closed_loop_eval(
                world_model=world_model,
                actor=eval_actor,
                norm_stats=train_buf.norm_stats,
                ac_cfg=ac_cfg,
                reward_fn=reward_fn,
                cache_dir=cache_dir,
                dataset_name=args.dataset_name,
                paired_eval_json=args.paired_eval_json,
                num_episodes=args.final_eval_episodes,
                num_envs=args.num_envs,
                seed=args.seed,
                goal_offset_steps=args.goal_offset_steps,
                eval_budget=args.eval_budget,
                history_frames=args.history_frames,
                action_block=args.action_block,
                exec_steps=args.ac_exec_steps,
                device=device,
                metadata=final_meta,
            )
            save_eval_results(final_res, eval_json_path, summary_csv_path=summary_csv_path)
            cov = final_res["coverage_pct"]
            sts = final_res["steps_to_success"]
            tim = final_res["inference_time_ms"]
            rew = final_res["returned_reward_history"]
            print(
                f"[Final Eval Done] {run_name} | "
                f"success_rate={final_res['success_rate']:.2f}% ({sts['num_solved']}/{final_res['num_episodes']}) | "
                f"cov_final={cov['final_mean']:.2f}% cov_max={cov['max_mean']:.2f}% | "
                f"steps_solved={sts['mean_solved']} | "
                f"latency={tim['per_env_step_ms']:.3f} ms/env-step | "
                f"env_ret={rew['env_return_mean']:.2f} lat_ret={rew.get('latent_return_mean', 0.0):.2f}"
            )
            if args.use_wandb:
                import wandb

                wandb.log(
                    {
                        "eval/success_rate": final_res["success_rate"],
                        "eval/coverage_final_mean": cov["final_mean"],
                        "eval/coverage_max_mean": cov["max_mean"],
                        "eval/steps_to_success_mean_capped": sts["mean_all_capped"],
                        "eval/inference_per_env_step_ms": tim["per_env_step_ms"],
                        "eval/env_return_mean": rew["env_return_mean"],
                        "eval/latent_return_mean": rew.get("latent_return_mean", 0.0),
                    }
                )

    if args.use_wandb:
        import wandb

        wandb.finish()


if __name__ == "__main__":
    main()
