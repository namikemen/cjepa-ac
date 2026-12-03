#!/usr/bin/env python3
"""Render Push-T rollout videos (.mp4 / .gif) for PushT_AC or PushT_CEM.

Reuses the exact episode initialization, state/goal setup, coverage calculation,
and online r_IS-dist tracker from `diagnostics/eval_harness.py` and
`scripts/eval_pusht_unified.py`, saving side-by-side (Observation | Goal) frames
annotated with step, block coverage %, and latent reward.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

# Ensure headless SDL rendering before importing stable_worldmodel/pygame
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ac.latent_reward import InteractionSensitiveLatentReward
from ac.policy import load_paired_eval_episodes
from diagnostics.audit_cjepa_ckpt import add_cjepa_paths, patch_unpickled_hf_configs
from diagnostics.eval_harness import (
    TimedPolicyWrapper,
    _broadcast_to_shape,
    _prepare_batch_init_and_goal,
    _unwrap_sub_envs,
    compute_pusht_coverage_pct,
)
from scripts.eval_pusht_unified import _build_img_transform, _get_episodes_length, _resolve_reward_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record Push-T rollout videos for PushT_AC or PushT_CEM.")
    parser.add_argument("--method", default="ac", choices=["ac", "cem"], help="Policy method to visualize")
    parser.add_argument("--policy", default="pusht_videosaur_1_epoch_30", help="Pretrained C-JEPA checkpoint prefix")
    parser.add_argument("--ac-checkpoint", default=None, help="Path to trained PushT_AC best.pt/latest.pt")
    parser.add_argument("--ac-exec-steps", type=int, default=1, help="Closed-loop action steps per AC inference")
    parser.add_argument(
        "--paired-eval-json",
        default=None,
        help="Optional eval JSON (e.g. results/week1/cjepa_cem_pusht_l2_s0.json) to reuse exact (episodes_idx, start_steps)",
    )
    parser.add_argument(
        "--episode-positions",
        type=int,
        nargs="+",
        default=None,
        help="0-based indices into the paired-eval list to render (e.g. 0 1 2). Overrides --num-episodes.",
    )
    parser.add_argument("--num-episodes", type=int, default=3, help="Number of episodes to render")
    parser.add_argument("--seed", type=int, default=0, help="Random seed when sampling without --paired-eval-json")
    parser.add_argument("--eval-budget", type=int, default=50, help="Rollout step budget")
    parser.add_argument("--goal-offset-steps", type=int, default=25, help="Steps ahead for goal frame")
    parser.add_argument("--history-size", type=int, default=1)
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=5, help="CEM horizon")
    parser.add_argument("--receding-horizon", type=int, default=5, help="CEM receding horizon")
    parser.add_argument("--action-block", type=int, default=5, help="Action chunk length")
    parser.add_argument("--cem-steps", type=int, default=30)
    parser.add_argument("--cem-samples", type=int, default=300)
    parser.add_argument("--cem-topk", type=int, default=30)
    parser.add_argument("--var-scale", type=float, default=1.0)
    parser.add_argument(
        "--log-latent-reward",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compute and overlay r_IS-dist per step (default: True for ac, False for cem)",
    )
    parser.add_argument("--reward-mode", default=None, choices=["is_dist", "uniform_dist"])
    parser.add_argument("--reward-layer-mode", default=None, choices=["last", "last_2", "mean_all"])
    parser.add_argument("--reward-aux-mode", default=None, choices=["action_proprio", "action_only", "proprio_only"])
    parser.add_argument("--reward-direction", default=None, choices=["future_to_aux", "aux_to_visual", "both"])
    parser.add_argument("--reward-norm-mode", default=None, choices=["l1", "softmax"])
    parser.add_argument("--reward-potential-shaping", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dataset-name", default="pusht_expert_train")
    parser.add_argument("--data-format", default="video", choices=["video", "frame"])
    parser.add_argument("--cache-dir", required=True, help="Absolute path to STABLEWM_HOME cache directory")
    parser.add_argument("--repo-dir", default=str(PROJECT_ROOT / "cjepa"), help="Path to cjepa repo")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--output-dir", default="results/videos", help="Directory to write videos and manifest JSON")
    parser.add_argument("--run-name", default=None, help="Prefix for output files")
    parser.add_argument("--format", default="both", choices=["mp4", "gif", "both"], help="Output video format")
    parser.add_argument("--fps", type=int, default=6, help="Playback FPS for rendered videos")
    return parser.parse_args()


def to_uint8_hwc(frame: Any) -> Any:
    """Convert `(T, H, W, C)`, `(H, W, C)`, or `(C, H, W)` array/tensor to uint8 `(H, W, 3)` numpy array."""
    import numpy as np

    arr = frame.detach().cpu().numpy() if hasattr(frame, "detach") else np.asarray(frame)
    while arr.ndim > 3:
        arr = arr[-1]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image after squeezing time/batch dims, got shape {arr.shape}.")
    if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(arr.max()) <= 1.0 + 1e-5 else 1.0
        arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def compose_annotated_frame(
    obs_rgb: Any,
    goal_rgb: Any,
    header_text: str,
    footer_text: str = "",
) -> Any:
    """Create a side-by-side (Observation | Goal) RGB frame with a clean status header."""
    import numpy as np
    from PIL import Image, ImageDraw

    obs_img = Image.fromarray(to_uint8_hwc(obs_rgb))
    goal_img = Image.fromarray(to_uint8_hwc(goal_rgb)).resize(obs_img.size, Image.Resampling.BILINEAR)

    w, h = obs_img.size
    header_h = 32
    footer_h = 22 if footer_text else 0
    sep_w = 4
    canvas = Image.new("RGB", (2 * w + sep_w, header_h + h + footer_h), color=(24, 24, 28))
    canvas.paste(obs_img, (0, header_h))
    canvas.paste(goal_img, (w + sep_w, header_h))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(w, header_h), (w + sep_w - 1, header_h + h - 1)], fill=(90, 90, 100))
    draw.text((8, 8), header_text, fill=(240, 240, 245))
    draw.text((w + sep_w + 8, header_h + 6), "GOAL", fill=(40, 180, 90))
    if footer_text:
        draw.text((8, header_h + h + 4), footer_text, fill=(200, 205, 215))
    return np.asarray(canvas, dtype=np.uint8)


def save_video_frames(
    frames: Sequence[Any],
    out_stem: Path,
    fmt: str = "both",
    fps: int = 6,
) -> list[str]:
    """Save uint8 RGB frames as `.mp4` (via PyAV or imageio) and/or `.gif` (via Pillow)."""
    if not frames:
        raise ValueError("Cannot save empty frame list.")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []
    duration_ms = max(20, int(round(1000.0 / max(1, int(fps)))))

    if fmt in ("gif", "both"):
        from PIL import Image

        gif_path = out_stem.with_suffix(".gif")
        pil_frames = [Image.fromarray(f) for f in frames]
        pil_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
        )
        saved_paths.append(str(gif_path))

    if fmt in ("mp4", "both"):
        mp4_path = out_stem.with_suffix(".mp4")
        wrote_mp4 = False
        try:
            import av

            container = av.open(str(mp4_path), mode="w")
            stream = container.add_stream("libx264", rate=int(fps))
            h, w, _ = frames[0].shape
            stream.width = w - (w % 2)
            stream.height = h - (h % 2)
            stream.pix_fmt = "yuv420p"
            for f in frames:
                cropped = f[: stream.height, : stream.width]
                av_frame = av.VideoFrame.from_ndarray(cropped, format="rgb24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
            container.close()
            wrote_mp4 = True
        except Exception:
            try:
                import imageio.v3 as iio

                iio.imwrite(str(mp4_path), list(frames), fps=int(fps))
                wrote_mp4 = True
            except Exception as exc:
                if fmt == "mp4":
                    raise RuntimeError(
                        "Failed to write .mp4 (neither PyAV libx264 nor imageio ffmpeg succeeded)."
                    ) from exc
                print(f"[WARN] Skipping .mp4 export ({exc}); .gif was saved instead.")
        if wrote_mp4:
            saved_paths.append(str(mp4_path))

    return saved_paths


def main() -> None:
    args = parse_args()
    if args.method == "ac" and not args.ac_checkpoint:
        raise ValueError("--ac-checkpoint is required when --method ac")

    run_name = args.run_name or f"rollout_{args.method}_s{args.seed}"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = str(Path(args.cache_dir).expanduser().resolve())
    os.environ["STABLEWM_HOME"] = cache_dir
    add_cjepa_paths(args.repo_dir)

    import datasets
    import numpy as np
    import stable_worldmodel as swm
    import torch
    from sklearn import preprocessing

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        render_mode="rgb_array",
        history_size=args.history_size,
        frame_skip=args.frame_skip,
        max_episode_steps=2 * args.eval_budget,
    )

    dataset_path = Path(cache_dir) / args.dataset_name
    raw_dataset = datasets.load_from_disk(str(dataset_path)).with_format("numpy")
    ep_indices, _ = np.unique(raw_dataset["episode_idx"][:], return_index=True)

    action_process = preprocessing.StandardScaler().fit(raw_dataset["action"][:])
    proprio_process = preprocessing.StandardScaler().fit(raw_dataset["proprio"][:])
    process = {"action": action_process, "proprio": proprio_process, "goal_proprio": proprio_process}
    img_tf = _build_img_transform()
    transform = {"pixels": img_tf, "goal": img_tf}

    device = (
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    if not torch.cuda.is_available():
        _orig_torch_load = torch.load

        def _cpu_torch_load(*load_args: Any, **load_kwargs: Any) -> Any:
            load_kwargs.setdefault("map_location", "cpu")
            return _orig_torch_load(*load_args, **load_kwargs)

        torch.load = _cpu_torch_load  # type: ignore[assignment]
        try:
            model = swm.policy.AutoCostModel(args.policy, cache_dir)
        finally:
            torch.load = _orig_torch_load  # type: ignore[assignment]
    else:
        model = swm.policy.AutoCostModel(args.policy, cache_dir)
    patch_unpickled_hf_configs(model)
    model = model.to(device).eval()
    model.requires_grad_(False)

    log_latent = (args.method == "ac") if args.log_latent_reward is None else bool(args.log_latent_reward)
    latent_reward_fn = None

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
        base_policy = swm.policy.WorldModelPolicy(solver=solver, config=plan_cfg, process=process, transform=transform)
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

    if args.paired_eval_json:
        paired_eps, paired_starts, _ = load_paired_eval_episodes(args.paired_eval_json)
        if args.episode_positions:
            sel_eps = [paired_eps[idx] for idx in args.episode_positions]
            sel_starts = [paired_starts[idx] for idx in args.episode_positions]
        else:
            sel_eps = paired_eps[: args.num_episodes]
            sel_starts = paired_starts[: args.num_episodes]
    else:
        episode_len = _get_episodes_length(raw_dataset, ep_indices)
        max_start_dict = {ep_id: int(episode_len[i]) - args.goal_offset_steps - 1 for i, ep_id in enumerate(ep_indices)}
        valid_mask = raw_dataset["step_idx"] <= np.array([max_start_dict[ep_id] for ep_id in raw_dataset["episode_idx"]])
        dataset_start = raw_dataset.select(np.nonzero(valid_mask)[0])
        rng = np.random.default_rng(args.seed)
        picks = rng.choice(len(dataset_start) - 1, size=args.num_episodes, replace=False)
        sel_eps = [int(x) for x in dataset_start[picks]["episode_idx"]]
        sel_starts = [int(x) for x in dataset_start[picks]["step_idx"]]

    eval_dataset = (
        swm.data.FrameDataset(args.dataset_name, cache_dir=cache_dir)
        if args.data_format == "frame"
        else swm.data.VideoDataset(args.dataset_name, cache_dir=cache_dir)
    )

    callables = {"_set_state": "state", "_set_goal_state": "goal_state"}
    manifest: list[dict[str, Any]] = []

    try:
        for roll_idx, (ep_id, start_step) in enumerate(zip(sel_eps, sel_starts)):
            init_step, goal_step, columns = _prepare_batch_init_and_goal(
                dataset=eval_dataset,
                batch_episodes=[ep_id],
                batch_starts=[start_step],
                goal_offset_steps=args.goal_offset_steps,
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
            timed_policy.reset_policy_state()

            goal_rgb = to_uint8_hwc(world.infos["goal"][0])
            init_cov = compute_pusht_coverage_pct(sub_envs[0])
            frames = [
                compose_annotated_frame(
                    obs_rgb=world.infos["pixels"][0],
                    goal_rgb=goal_rgb,
                    header_text=f"{args.method.upper()} | ep={ep_id} t0={start_step} | step=0/{args.eval_budget} | cov={init_cov:.1f}%",
                    footer_text="INIT",
                )
            ]

            solved = False
            first_success: int | None = None
            cov_hist: list[float] = [init_cov]
            lat_hist: list[float] = []

            for step_t in range(int(args.eval_budget)):
                pre_infos = deepcopy(world.infos) if latent_reward_fn is not None else None
                world.infos.update(deepcopy(goal_broadcast))
                world.step()

                autoreset = getattr(getattr(world.envs, "unwrapped", world.envs), "_autoreset_envs", None)
                if autoreset is not None:
                    if isinstance(autoreset, np.ndarray):
                        world.envs.unwrapped._autoreset_envs = np.zeros((1,))
                    else:
                        for idx in range(len(autoreset)):
                            autoreset[idx] = 0

                term = bool(world.terminateds[0])
                if term:
                    solved = True
                    if first_success is None:
                        first_success = step_t + 1

                cov = compute_pusht_coverage_pct(sub_envs[0])
                cov_hist.append(cov)
                lat_str = ""
                if latent_reward_fn is not None and pre_infos is not None:
                    lat_r = float(latent_reward_fn(pre_infos, world.infos, step_t, 0))
                    lat_hist.append(lat_r)
                    lat_str = f" | r_IS={lat_r:.2f}"

                status = "SOLVED" if solved else "RUNNING"
                frames.append(
                    compose_annotated_frame(
                        obs_rgb=world.infos["pixels"][0],
                        goal_rgb=goal_rgb,
                        header_text=(
                            f"{args.method.upper()} | ep={ep_id} t0={start_step} | "
                            f"step={step_t + 1}/{args.eval_budget} | cov={cov:.1f}%"
                        ),
                        footer_text=f"status={status}{lat_str}",
                    )
                )

            out_stem = out_dir / f"{run_name}_idx{roll_idx}_ep{ep_id}_t{start_step}"
            saved_files = save_video_frames(frames, out_stem=out_stem, fmt=args.format, fps=args.fps)
            rec = {
                "roll_idx": roll_idx,
                "episode_idx": int(ep_id),
                "start_step": int(start_step),
                "solved": solved,
                "steps_to_success": first_success,
                "final_coverage_pct": round(cov_hist[-1], 2),
                "max_coverage_pct": round(max(cov_hist), 2),
                "latent_return": round(sum(lat_hist), 3) if lat_hist else None,
                "files": saved_files,
            }
            manifest.append(rec)
            print(f"[SAVED] {rec}")
    finally:
        if hasattr(world, "close"):
            world.close()

    manifest_path = out_dir / f"{run_name}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest written to: {manifest_path}")


if __name__ == "__main__":
    main()
