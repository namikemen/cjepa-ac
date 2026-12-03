#!/usr/bin/env python3
"""Unified CLI evaluation runner for Push-T (PushT_CEM baseline & future PushT_AC)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Ensure headless SDL rendering before importing stable_worldmodel/pygame
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ac.latent_reward import InteractionSensitiveLatentReward, LatentRewardConfig
from ac.policy import load_paired_eval_episodes
from diagnostics.audit_cjepa_ckpt import add_cjepa_paths, patch_unpickled_hf_configs
from diagnostics.eval_harness import (
    TimedPolicyWrapper,
    evaluate_pusht_unified,
    save_eval_results,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unified 5-metric Push-T evaluation.")
    parser.add_argument("--method", default="cem", choices=["cem", "ac"], help="Policy method")
    parser.add_argument("--policy", default="pusht_videosaur_1_epoch_30", help="Pretrained C-JEPA checkpoint prefix")
    parser.add_argument("--ac-checkpoint", default=None, help="Path to trained PushT_AC best.pt/latest.pt checkpoint")
    parser.add_argument("--ac-exec-steps", type=int, default=1, help="Closed-loop action steps executed per AC inference")
    parser.add_argument(
        "--paired-eval-json",
        default=None,
        help="Optional Week 1 JSON to reuse exact (episodes_idx, start_steps) pairs",
    )
    parser.add_argument(
        "--log-latent-reward",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Log online r_IS-dist / uniform_dist history during rollout (default: True for ac, False for cem)",
    )
    parser.add_argument(
        "--reward-mode",
        default="auto",
        choices=["auto", "is_dist", "uniform_dist"],
        help="Latent reward mode for online logging (auto reads from AC checkpoint)",
    )
    parser.add_argument("--reward-tag", default="l2", help="Reward identifier tag for run naming")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--num-eval", type=int, default=50, help="Number of evaluation episodes")
    parser.add_argument("--num-envs", type=int, default=4, help="Parallel vectorized envs (keep <=4 on Kaggle)")
    parser.add_argument("--goal-offset-steps", type=int, default=25, help="Goal offset horizon in dataset")
    parser.add_argument("--eval-budget", type=int, default=50, help="Step budget per evaluation episode")
    parser.add_argument("--history-size", type=int, default=1, help="World observation history size")
    parser.add_argument("--frame-skip", type=int, default=1, help="World frame skip")
    parser.add_argument("--horizon", type=int, default=5, help="Planning horizon in action blocks")
    parser.add_argument("--receding-horizon", type=int, default=5, help="Action blocks executed before replan")
    parser.add_argument("--action-block", type=int, default=5, help="Env steps per action block")
    parser.add_argument("--cem-steps", type=int, default=30, help="CEM optimization iterations")
    parser.add_argument("--cem-samples", type=int, default=300, help="CEM candidate samples per iteration")
    parser.add_argument("--cem-topk", type=int, default=30, help="CEM elite samples")
    parser.add_argument("--var-scale", type=float, default=1.0, help="CEM initial variance scale")
    parser.add_argument("--dataset-name", default="pusht_expert_train", help="Dataset directory inside cache-dir")
    parser.add_argument("--data-format", default="video", choices=["video", "frame"], help="SWM dataset format")
    parser.add_argument("--cache-dir", default="/kaggle/working/swm_cache", help="Absolute SWM cache directory")
    parser.add_argument("--repo-dir", default="/kaggle/working/cjepa", help="Path to cloned cjepa repository")
    parser.add_argument("--output-dir", default="results/week1", help="Directory to write JSON and CSV results")
    parser.add_argument("--run-name", default=None, help="Run name (default: cjepa_<method>_pusht_<reward_tag>_s<seed>)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip run if output JSON already exists")
    parser.add_argument("--use-wandb", action="store_true", help="Log summary metrics to Weights & Biases")
    parser.add_argument("--wandb-project", default="cjepa-g23", help="WandB project name")
    parser.add_argument("--wandb-entity", default=None, help="WandB entity name")
    parser.add_argument("--device", default="auto", help="Inference device (auto, cuda, or cpu)")
    return parser.parse_args()


def _get_episodes_length(dataset: Any, episodes: Any) -> Any:
    import numpy as np

    episode_idx = dataset["episode_idx"][:]
    step_idx = dataset["step_idx"][:]
    lengths = [int(np.max(step_idx[episode_idx == ep_id]) + 1) for ep_id in episodes]
    return np.array(lengths)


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


def _print_summary_table(run_name: str, results: dict[str, Any]) -> None:
    cov = results["coverage_pct"]
    sts = results["steps_to_success"]
    timing = results["inference_time_ms"]
    rew = results["returned_reward_history"]
    solved_str = f"{sts['mean_solved']:.2f}" if sts["mean_solved"] is not None else "N/A"

    print("\n" + "=" * 68)
    print(f"Unified Push-T Evaluation Summary | {run_name}")
    print("=" * 68)
    print(f"  1. success_rate            : {results['success_rate']:.2f}% ({sts['num_solved']}/{results['num_episodes']})")
    print(f"  2. coverage_pct (final/max): {cov['final_mean']:.2f}% +- {cov['final_std']:.2f}% | max {cov['max_mean']:.2f}%")
    print(f"  3. steps_to_success        : solved_mean={solved_str}, capped_mean={sts['mean_all_capped']:.2f}")
    print(
        f"  4. inference_time_ms       : {timing['per_env_step_ms']:.3f} ms/env-step | "
        f"{timing['per_decision_ms_mean']:.3f} ms/decision ({timing['num_decisions']} decisions)"
    )
    lat_str = (
        f" | latent_return={rew['latent_return_mean']:.3f}"
        if "latent_return_mean" in rew
        else ""
    )
    print(
        f"  5. returned_reward_history : env_return={rew['env_return_mean']:.3f} +- {rew['env_return_std']:.3f}"
        f"{lat_str} | wall={timing['total_eval_wall_time_sec']:.1f}s"
    )
    print("=" * 68 + "\n")


def _resolve_reward_config(args: argparse.Namespace, ckpt_reward_cfg: dict[str, Any] | None = None) -> LatentRewardConfig:
    if ckpt_reward_cfg and args.reward_mode == "auto":
        valid = {f for f in LatentRewardConfig.__dataclass_fields__}
        return LatentRewardConfig(**{k: v for k, v in ckpt_reward_cfg.items() if k in valid})
    mode = (
        "uniform_dist"
        if (args.reward_mode == "uniform_dist" or (args.reward_mode == "auto" and "uniform" in args.reward_tag.lower()))
        else "is_dist"
    )
    return LatentRewardConfig(
        mode=mode,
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


def main() -> None:
    args = parse_args()
    run_name = args.run_name or f"cjepa_{args.method}_pusht_{args.reward_tag}_s{args.seed}"
    out_dir = Path(args.output_dir)
    out_json_path = out_dir / f"{run_name}.json"
    summary_csv_path = out_dir / "summary.csv"

    if args.skip_existing and out_json_path.exists():
        print(f"[SKIP] Existing evaluation file found: {out_json_path}")
        return

    if args.method == "ac" and not args.ac_checkpoint:
        raise ValueError("--ac-checkpoint is required when --method ac")

    cache_dir = str(Path(args.cache_dir).expanduser().resolve())
    os.environ["STABLEWM_HOME"] = cache_dir
    add_cjepa_paths(args.repo_dir)

    import datasets
    import numpy as np
    import stable_worldmodel as swm
    import torch
    from sklearn import preprocessing

    if args.method == "cem":
        assert args.horizon * args.action_block <= args.eval_budget, (
            "Planning horizon * action_block must be <= eval_budget"
        )

    if args.use_wandb:
        import wandb

        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config=vars(args),
        )

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=args.num_envs,
        image_shape=(224, 224),
        render_mode="rgb_array",
        history_size=args.history_size,
        frame_skip=args.frame_skip,
        max_episode_steps=2 * args.eval_budget,
    )

    dataset_path = Path(cache_dir) / args.dataset_name
    raw_dataset = datasets.load_from_disk(str(dataset_path)).with_format("numpy")
    ep_indices, _ = np.unique(raw_dataset["episode_idx"][:], return_index=True)

    action_process = preprocessing.StandardScaler()
    action_process.fit(raw_dataset["action"][:])
    proprio_process = preprocessing.StandardScaler()
    proprio_process.fit(raw_dataset["proprio"][:])

    process = {
        "action": action_process,
        "proprio": proprio_process,
        "goal_proprio": proprio_process,
    }
    img_tf = _build_img_transform()
    transform = {"pixels": img_tf, "goal": img_tf}

    device = (
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    model = swm.policy.AutoCostModel(args.policy, cache_dir)
    patch_unpickled_hf_configs(model)
    model = model.to(device).eval()
    model.requires_grad_(False)

    log_latent = (args.method == "ac") if args.log_latent_reward is None else bool(args.log_latent_reward)
    latent_reward_fn = None
    ac_meta: dict[str, Any] = {}

    if args.method == "cem":
        plan_cfg = swm.PlanConfig(
            horizon=args.horizon,
            receding_horizon=args.receding_horizon,
            action_block=args.action_block,
        )
        solver = swm.solver.CEMSolver(
            model=model,
            batch_size=1,
            num_samples=args.cem_samples,
            var_scale=args.var_scale,
            n_steps=args.cem_steps,
            topk=args.cem_topk,
            device=device,
            seed=args.seed,
        )
        base_policy = swm.policy.WorldModelPolicy(
            solver=solver,
            config=plan_cfg,
            process=process,
            transform=transform,
        )
        timed_policy = TimedPolicyWrapper(base_policy)
        world.set_policy(timed_policy)
        if log_latent:
            from ac.policy import OnlineLatentRewardTracker

            cem_norm_stats = {
                "action_mean": action_process.mean_.tolist(),
                "action_std": action_process.scale_.tolist(),
                "proprio_mean": proprio_process.mean_.tolist(),
                "proprio_std": proprio_process.scale_.tolist(),
            }
            rew_cfg = _resolve_reward_config(args, None)
            latent_reward_fn = OnlineLatentRewardTracker(
                world_model=model,
                reward_fn=InteractionSensitiveLatentReward(rew_cfg),
                norm_stats=cem_norm_stats,
                img_transform=img_tf,
                policy=None,
                device=device,
                history_frames=int(getattr(model, "history_size", 3)),
                action_block=args.action_block,
            )
    else:
        from ac.policy import OnlineLatentRewardTracker, load_ac_policy_from_checkpoint

        ac_policy, ac_meta = load_ac_policy_from_checkpoint(
            ckpt_path=args.ac_checkpoint,
            world_model=model,
            img_transform=img_tf,
            device=device,
            exec_steps=args.ac_exec_steps,
        )
        timed_policy = TimedPolicyWrapper(ac_policy)
        world.set_policy(timed_policy)
        if log_latent:
            rew_cfg = _resolve_reward_config(args, ac_meta.get("reward_config"))
            latent_reward_fn = OnlineLatentRewardTracker(
                world_model=model,
                reward_fn=InteractionSensitiveLatentReward(rew_cfg),
                norm_stats=ac_policy.norm_stats,
                img_transform=img_tf,
                policy=ac_policy,
                device=device,
                history_frames=int(ac_meta.get("history_frames", getattr(model, "history_size", 3))),
                action_block=int(ac_meta.get("action_block", args.action_block)),
            )

    avail_video_eps: set[int] = set()
    if args.data_format == "video":
        videos_dir = dataset_path / "videos"
        if videos_dir.exists():
            avail_video_eps = {
                int(p.name.split("_")[0])
                for p in videos_dir.glob("*_pixels.mp4")
                if p.stat().st_size > 0
            }

    paired_meta: dict[str, Any] | None = None
    if args.paired_eval_json:
        paired_eps, paired_starts, paired_meta = load_paired_eval_episodes(
            args.paired_eval_json, max_episodes=args.num_eval
        )
        eval_episodes = np.asarray(paired_eps, dtype=np.int64)
        eval_start_idx = np.asarray(paired_starts, dtype=np.int64)
        print(
            f"[INFO] Loaded {len(eval_episodes)} paired eval episodes from "
            f"{args.paired_eval_json} (source={paired_meta['source_run_name']})"
        )
    else:
        episode_len = _get_episodes_length(raw_dataset, ep_indices)
        max_start_idx = episode_len - args.goal_offset_steps - 1
        max_start_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
        max_start_per_row = np.array([max_start_dict[ep_id] for ep_id in raw_dataset["episode_idx"]])
        valid_mask = raw_dataset["step_idx"] <= max_start_per_row

        if args.data_format == "video" and 0 < len(avail_video_eps) < len(ep_indices):
            print(
                f"[INFO] Filtering eval candidates to {len(avail_video_eps)}/{len(ep_indices)} "
                f"episodes with local .mp4 videos in {dataset_path / 'videos'}"
            )
            valid_mask &= np.isin(raw_dataset["episode_idx"][:], sorted(avail_video_eps))

        dataset_start = raw_dataset.select(np.nonzero(valid_mask)[0])

        if len(dataset_start) - 1 < args.num_eval:
            raise ValueError(
                f"Not enough valid start steps ({len(dataset_start)}) for num_eval={args.num_eval}."
            )

        rng = np.random.default_rng(args.seed)
        random_episode_indices = rng.choice(len(dataset_start) - 1, size=args.num_eval, replace=False)
        eval_episodes = dataset_start[random_episode_indices]["episode_idx"]
        eval_start_idx = dataset_start[random_episode_indices]["step_idx"]

    if args.data_format == "frame":
        eval_dataset = swm.data.FrameDataset(args.dataset_name, cache_dir=cache_dir)
    else:
        eval_dataset = swm.data.VideoDataset(args.dataset_name, cache_dir=cache_dir)

    metadata: dict[str, Any] = {
        "run_name": run_name,
        "method": args.method,
        "policy": args.policy,
        "reward_tag": args.reward_tag,
        "seed": args.seed,
        "num_eval": int(len(eval_episodes)),
        "num_envs": args.num_envs,
        "horizon": args.horizon,
        "receding_horizon": args.receding_horizon,
        "action_block": args.action_block,
        "cem_steps": args.cem_steps,
        "cem_samples": args.cem_samples,
        "dataset_name": args.dataset_name,
        "available_video_episodes": len(avail_video_eps) if avail_video_eps else int(len(ep_indices)),
        "device": device,
        "paired_eval_json": args.paired_eval_json,
    }
    if paired_meta is not None:
        metadata["paired_eval_meta"] = paired_meta
    if args.method == "ac":
        metadata.update(
            {
                "ac_checkpoint": args.ac_checkpoint,
                "ac_exec_steps": args.ac_exec_steps,
                "ac_train_step": ac_meta.get("step"),
                "ac_config": ac_meta.get("ac_config"),
                "reward_config": ac_meta.get("reward_config"),
                "imag_config": ac_meta.get("imag_config"),
            }
        )

    try:
        results = evaluate_pusht_unified(
            world=world,
            dataset=eval_dataset,
            episodes_idx=eval_episodes.tolist(),
            start_steps=eval_start_idx.tolist(),
            goal_offset_steps=args.goal_offset_steps,
            eval_budget=args.eval_budget,
            callables={"_set_state": "state", "_set_goal_state": "goal_state"},
            latent_reward_fn=latent_reward_fn,
            metadata=metadata,
        )
    finally:
        if hasattr(world, "close"):
            world.close()

    save_eval_results(results, out_json_path, summary_csv_path=summary_csv_path)
    _print_summary_table(run_name, results)

    if args.use_wandb:
        import wandb

        log_payload = {
            "eval/success_rate": results["success_rate"],
            "eval/coverage_final_mean": results["coverage_pct"]["final_mean"],
            "eval/coverage_max_mean": results["coverage_pct"]["max_mean"],
            "eval/steps_to_success_mean_capped": results["steps_to_success"]["mean_all_capped"],
            "eval/inference_per_env_step_ms": results["inference_time_ms"]["per_env_step_ms"],
            "eval/inference_per_decision_ms": results["inference_time_ms"]["per_decision_ms_mean"],
            "eval/env_return_mean": results["returned_reward_history"]["env_return_mean"],
        }
        if "latent_return_mean" in results["returned_reward_history"]:
            log_payload["eval/latent_return_mean"] = results["returned_reward_history"]["latent_return_mean"]
        wandb.log(log_payload)
        wandb.finish()


if __name__ == "__main__":
    main()
