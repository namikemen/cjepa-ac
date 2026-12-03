#!/usr/bin/env python3
"""Closed-loop PushT_AC evaluation policy, anti-leak filter, and paired eval loader."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Callable, Mapping

from .latent_reward import InteractionSensitiveLatentReward, LatentRewardConfig
from .networks import PushTACConfig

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

try:
    from torchvision import tv_tensors

    _HAS_TV_TENSORS = True
except ImportError:  # pragma: no cover
    tv_tensors = None  # type: ignore[assignment]
    _HAS_TV_TENSORS = False


ALLOWED_POLICY_INFO_KEYS = frozenset({"pixels", "goal", "proprio", "goal_proprio"})


def filter_policy_info(info_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow dict containing ONLY sensory keys allowed for PushT_AC inference.

    Never reads or forwards ground-truth simulator fields (`state`, `goal_state`, etc.)
    and never mutates `info_dict`.
    """
    return {k: info_dict[k] for k in ALLOWED_POLICY_INFO_KEYS if k in info_dict}


def load_paired_eval_episodes(
    json_path: str | Path,
    max_episodes: int | None = None,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Load exact `(episodes_idx, start_steps)` pairs from a saved evaluation JSON."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Paired evaluation JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "episodes_idx" not in payload or "start_steps" not in payload:
        raise ValueError(f"Paired evaluation JSON {path} missing 'episodes_idx' or 'start_steps'.")

    episodes = [int(x) for x in payload["episodes_idx"]]
    starts = [int(x) for x in payload["start_steps"]]
    if len(episodes) == 0 or len(episodes) != len(starts):
        raise ValueError(
            f"Invalid paired episode lists in {path}: len(episodes)={len(episodes)}, len(starts)={len(starts)}."
        )

    if max_episodes is not None:
        if int(max_episodes) <= 0:
            raise ValueError(f"max_episodes must be positive, got {max_episodes}.")
        episodes = episodes[: int(max_episodes)]
        starts = starts[: int(max_episodes)]

    meta = {
        "source_json": str(path),
        "source_run_name": payload.get("metadata", {}).get("run_name", path.stem),
        "goal_offset_steps": payload.get("goal_offset_steps"),
        "eval_budget": payload.get("eval_budget"),
        "num_loaded": len(episodes),
    }
    return episodes, starts, meta


if _HAS_TORCH:
    from .networks import PushTActor

    def _extract_latest_step(val: Any) -> Any:
        if torch.is_tensor(val):
            return val[:, -1] if val.ndim >= 3 else val
        if _HAS_NUMPY and isinstance(val, np.ndarray):
            return val[:, -1] if val.ndim >= 3 else val
        return val

    def _to_nchw_frames(frames: Any) -> torch.Tensor:
        """Convert `(E, [T], H, W, C)` or `(E, [T], C, H, W)` image batch to NCHW tensor."""
        t = frames if torch.is_tensor(frames) else torch.as_tensor(np.asarray(frames))
        if t.ndim == 5:
            t = t[:, -1]
        if t.ndim != 4:
            raise ValueError(f"Expected 4D or 5D image batch, got shape {tuple(t.shape)}.")
        if t.shape[-1] in (1, 3, 4) and t.shape[1] not in (1, 3, 4):
            t = t.permute(0, 3, 1, 2)
        return t.contiguous()

    def _apply_img_transform(
        frames: Any,
        img_transform: Callable[[Any], torch.Tensor] | None,
        device: torch.device,
    ) -> torch.Tensor:
        nchw = _to_nchw_frames(frames)
        if img_transform is not None:
            items = []
            for idx in range(nchw.shape[0]):
                inp = tv_tensors.Image(nchw[idx]) if _HAS_TV_TENSORS else nchw[idx]
                items.append(img_transform(inp))
            out = torch.stack(items, dim=0)
        else:
            out = nchw.float()
            if out.max() > 1.5:
                out = out / 255.0
        return out.unsqueeze(1).to(device=device, dtype=torch.float32)

    def _extract_latest_proprio(val: Any, device: torch.device) -> torch.Tensor:
        if torch.is_tensor(val):
            t = val.to(device=device, dtype=torch.float32)
        elif _HAS_NUMPY and isinstance(val, np.ndarray):
            t = torch.from_numpy(np.asarray(val, dtype=np.float32)).to(device=device)
        else:
            t = torch.as_tensor(val, device=device, dtype=torch.float32)
        if t.ndim >= 3:
            t = t[:, -1, :]
        elif t.ndim == 1:
            t = t.unsqueeze(0)
        return t

    def _encode_single_frame_slots(
        world_model: Any,
        frames_batch: Any,
        img_transform: Callable[[Any], torch.Tensor] | None,
        device: torch.device,
        prev_slot: torch.Tensor | None = None,
        use_amp: bool = False,
    ) -> torch.Tensor:
        imgs = _apply_img_transform(frames_batch, img_transform=img_transform, device=device)  # (E, 1, 3, H, W)
        bsz = int(imgs.shape[0])
        use_cuda_amp = bool(use_amp and device.type == "cuda")
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda_amp):
            feats = world_model.encoder(imgs.float())["features"]
            slots_init = prev_slot if prev_slot is not None else world_model.initializer(batch_size=bsz)
            proc_out = world_model.slot_attention(slots_init, feats)
        return proc_out["state"][:, -1, :, :].float()

    class PushTACPolicy:
        """Closed-loop Actor-Critic policy wrapper compatible with World & TimedPolicyWrapper."""

        def __init__(
            self,
            world_model: Any,
            actor: PushTActor,
            norm_stats: Mapping[str, Any],
            img_transform: Callable[[Any], torch.Tensor] | None,
            ac_cfg: PushTACConfig,
            device: str | torch.device = "cuda",
            exec_steps: int = 1,
            action_block: int = 5,
            use_encode_amp: bool = False,
        ) -> None:
            if not (1 <= int(exec_steps) <= int(action_block)):
                raise ValueError(
                    f"exec_steps ({exec_steps}) must satisfy 1 <= exec_steps <= action_block ({action_block})."
                )
            self.type = "actor_critic"
            self.model = world_model
            self.actor = actor
            self.img_transform = img_transform
            self.ac_cfg = ac_cfg
            self.device = torch.device(device)
            self.exec_steps = int(exec_steps)
            self.action_block = int(action_block)
            self.use_encode_amp = bool(use_encode_amp)
            self.norm_stats = {k: list(v) for k, v in norm_stats.items()}

            self.env: Any = None
            self.seed: int | None = None
            self._action_buffer: deque[Any] = deque(maxlen=self.exec_steps)
            self._prev_slot: torch.Tensor | None = None
            self._cached_z_goal: torch.Tensor | None = None
            self._cached_p_goal: torch.Tensor | None = None
            self._last_eval_latents: dict[str, torch.Tensor] | None = None

            self._prop_mean_t = torch.tensor(norm_stats["proprio_mean"], device=self.device, dtype=torch.float32)
            self._prop_std_t = torch.tensor(
                norm_stats["proprio_std"], device=self.device, dtype=torch.float32
            ).clamp(min=1e-6)
            self._act_mean_np = np.asarray(norm_stats["action_mean"], dtype=np.float32)
            self._act_std_np = np.maximum(np.asarray(norm_stats["action_std"], dtype=np.float32), 1e-6)

            self.model.to(self.device).eval()
            self.model.requires_grad_(False)
            self.actor.to(self.device).eval()
            self.actor.requires_grad_(False)

        def set_env(self, env: Any) -> None:
            self.env = env
            self._action_buffer = deque(maxlen=self.exec_steps)

        def set_seed(self, seed: int) -> None:
            self.seed = int(seed)

        def reset(self) -> None:
            self._action_buffer.clear()
            self._prev_slot = None
            self._cached_z_goal = None
            self._cached_p_goal = None
            self._last_eval_latents = None

        def get_action(self, info_dict: Mapping[str, Any], **kwargs: Any) -> Any:
            safe_info = filter_policy_info(info_dict)
            if "pixels" not in safe_info or "goal" not in safe_info:
                raise KeyError("PushTACPolicy requires 'pixels' and 'goal' in info_dict.")

            if len(self._action_buffer) == 0:
                with torch.no_grad():
                    z_t = _encode_single_frame_slots(
                        world_model=self.model,
                        frames_batch=safe_info["pixels"],
                        img_transform=self.img_transform,
                        device=self.device,
                        prev_slot=self._prev_slot,
                        use_amp=self.use_encode_amp,
                    )
                    self._prev_slot = z_t.detach().clone()

                    if self._cached_z_goal is None:
                        self._cached_z_goal = _encode_single_frame_slots(
                            world_model=self.model,
                            frames_batch=safe_info["goal"],
                            img_transform=self.img_transform,
                            device=self.device,
                            prev_slot=self._prev_slot,
                            use_amp=self.use_encode_amp,
                        ).detach().clone()

                    p_t_raw = _extract_latest_proprio(safe_info["proprio"], device=self.device)
                    p_t = (p_t_raw - self._prop_mean_t) / self._prop_std_t

                    p_goal: torch.Tensor | None = None
                    if self.ac_cfg.use_goal_proprio:
                        if self._cached_p_goal is None:
                            if "goal_proprio" not in safe_info:
                                raise KeyError("use_goal_proprio=True requires 'goal_proprio' in info_dict.")
                            p_g_raw = _extract_latest_proprio(safe_info["goal_proprio"], device=self.device)
                            self._cached_p_goal = ((p_g_raw - self._prop_mean_t) / self._prop_std_t).detach().clone()
                        p_goal = self._cached_p_goal

                    a_chunk_norm = self.actor(
                        z_t=z_t,
                        z_goal=self._cached_z_goal,
                        p_t=p_t,
                        p_goal=p_goal,
                    )
                    bsz = int(a_chunk_norm.shape[0])
                    act_raw_dim = int(self._act_mean_np.shape[0])
                    a_chunk_np = (
                        a_chunk_norm.detach()
                        .cpu()
                        .numpy()
                        .reshape(bsz, self.action_block, act_raw_dim)
                    )
                    a_raw = a_chunk_np * self._act_std_np[None, None, :] + self._act_mean_np[None, None, :]
                    a_raw = a_raw.astype(np.float32, copy=False)

                    self._last_eval_latents = {
                        "z_t": z_t.detach().clone(),
                        "z_goal": self._cached_z_goal.detach().clone(),
                        "p_t": p_t.detach().clone(),
                        "a_chunk_norm": a_chunk_norm.detach().clone(),
                    }

                    for k in range(self.exec_steps):
                        step_act = a_raw[:, k, :]
                        if self.env is not None and hasattr(self.env, "action_space"):
                            step_act = step_act.reshape(*self.env.action_space.shape)
                        self._action_buffer.append(step_act)

            return np.asarray(self._action_buffer.popleft(), dtype=np.float32)

    class OnlineLatentRewardTracker:
        """Compute step-wise r_IS-dist (or uniform_dist) during live Push-T evaluation."""

        def __init__(
            self,
            world_model: Any,
            reward_fn: InteractionSensitiveLatentReward,
            norm_stats: Mapping[str, Any],
            img_transform: Callable[[Any], torch.Tensor] | None,
            policy: PushTACPolicy | None = None,
            device: str | torch.device = "cuda",
            history_frames: int = 3,
            action_block: int = 5,
            use_encode_amp: bool = False,
        ) -> None:
            self.world_model = world_model
            self.reward_fn = reward_fn
            self.img_transform = img_transform
            self.policy = policy
            self.device = torch.device(device)
            self.history_frames = int(history_frames)
            self.action_block = int(action_block)
            self.use_encode_amp = bool(use_encode_amp)

            self._prop_mean_t = torch.tensor(norm_stats["proprio_mean"], device=self.device, dtype=torch.float32)
            self._prop_std_t = torch.tensor(
                norm_stats["proprio_std"], device=self.device, dtype=torch.float32
            ).clamp(min=1e-6)
            self._action_dim = int(action_block) * len(norm_stats["action_mean"])

            self._z_ring: deque[torch.Tensor] = deque(maxlen=self.history_frames)
            self._p_ring: deque[torch.Tensor] = deque(maxlen=self.history_frames)
            self._a_ring: deque[torch.Tensor] = deque(maxlen=self.history_frames)
            self._prev_slot: torch.Tensor | None = None
            self._z_curr: torch.Tensor | None = None
            self._z_goal: torch.Tensor | None = None
            self._step_rewards: list[float] = []

        def _reset_episode_cache(self) -> None:
            self._z_ring.clear()
            self._p_ring.clear()
            self._a_ring.clear()
            self._prev_slot = None
            self._z_curr = None
            self._z_goal = None
            self._step_rewards = []

        def __call__(
            self,
            pre_infos: Mapping[str, Any],
            post_infos: Mapping[str, Any],
            step_t: int,
            env_idx: int,
        ) -> float:
            if int(env_idx) == 0:
                if int(step_t) == 0:
                    self._reset_episode_cache()

                safe_pre = filter_policy_info(pre_infos)
                safe_post = filter_policy_info(post_infos)

                with torch.no_grad():
                    if self._z_curr is None:
                        self._z_curr = _encode_single_frame_slots(
                            world_model=self.world_model,
                            frames_batch=safe_pre["pixels"],
                            img_transform=self.img_transform,
                            device=self.device,
                            prev_slot=None,
                            use_amp=self.use_encode_amp,
                        )
                        self._prev_slot = self._z_curr.detach().clone()
                        self._z_goal = _encode_single_frame_slots(
                            world_model=self.world_model,
                            frames_batch=safe_pre["goal"],
                            img_transform=self.img_transform,
                            device=self.device,
                            prev_slot=self._prev_slot,
                            use_amp=self.use_encode_amp,
                        )

                    p_curr_raw = _extract_latest_proprio(safe_pre["proprio"], device=self.device)
                    p_curr = (p_curr_raw - self._prop_mean_t) / self._prop_std_t

                    lat = getattr(self.policy, "_last_eval_latents", None)
                    if lat is not None and "a_chunk_norm" in lat:
                        a_curr = lat["a_chunk_norm"].to(device=self.device, dtype=torch.float32)
                    else:
                        a_curr = torch.zeros(
                            (self._z_curr.shape[0], self._action_dim),
                            device=self.device,
                            dtype=torch.float32,
                        )

                    self._z_ring.append(self._z_curr)
                    self._p_ring.append(p_curr)
                    self._a_ring.append(a_curr)

                    z_list = list(self._z_ring)
                    p_list = list(self._p_ring)
                    a_list = list(self._a_ring)
                    while len(z_list) < self.history_frames:
                        z_list.insert(0, z_list[0])
                        p_list.insert(0, p_list[0])
                        a_list.insert(0, a_list[0])

                    z_hist = torch.stack(z_list, dim=1)
                    p_hist = torch.stack(p_list, dim=1)
                    a_hist = torch.stack(a_list, dim=1)

                    z_next = _encode_single_frame_slots(
                        world_model=self.world_model,
                        frames_batch=safe_post["pixels"],
                        img_transform=self.img_transform,
                        device=self.device,
                        prev_slot=self._prev_slot,
                        use_amp=self.use_encode_amp,
                    )
                    self._prev_slot = z_next.detach().clone()
                    self._z_curr = z_next.detach().clone()

                    out = self.reward_fn.compute_reward_with_model(
                        world_model=self.world_model,
                        z_hist=z_hist,
                        proprio_hist=p_hist,
                        action_hist=a_hist,
                        z_next=z_next,
                        z_goal=self._z_goal,
                        use_predicted_next=False,
                    )
                    self._step_rewards = [float(v) for v in out["reward"].detach().cpu().tolist()]

            return float(self._step_rewards[int(env_idx)])

    def load_ac_policy_from_checkpoint(
        ckpt_path: str | Path,
        world_model: Any,
        img_transform: Callable[[Any], torch.Tensor] | None,
        device: str | torch.device = "cuda",
        exec_steps: int = 1,
    ) -> tuple[PushTACPolicy, dict[str, Any]]:
        """Load trained PushTACPolicy from a saved `best.pt` or `latest.pt` checkpoint."""
        path = Path(ckpt_path)
        if not path.is_file():
            raise FileNotFoundError(f"PushT_AC checkpoint not found: {path}")

        dev = torch.device(device)
        ckpt = torch.load(path, map_location=dev, weights_only=False)
        ac_cfg = PushTACConfig.from_dict(ckpt["ac_config"])
        norm_stats = ckpt["norm_stats"]
        action_block = int(ckpt.get("action_block", 5))

        actor = PushTActor(ac_cfg).to(dev)
        if "actor" in ckpt:
            actor.load_state_dict(ckpt["actor"])
        elif "agent" in ckpt and "actor" in ckpt["agent"]:
            actor.load_state_dict(ckpt["agent"]["actor"])
        else:
            raise KeyError(f"Checkpoint {path} missing actor weights.")
        actor.eval()
        actor.requires_grad_(False)

        policy = PushTACPolicy(
            world_model=world_model,
            actor=actor,
            norm_stats=norm_stats,
            img_transform=img_transform,
            ac_cfg=ac_cfg,
            device=dev,
            exec_steps=exec_steps,
            action_block=action_block,
        )
        meta = {
            "checkpoint_path": str(path),
            "step": int(ckpt.get("step", ckpt.get("total_updates", 0))),
            "ac_config": ac_cfg.to_dict(),
            "reward_config": ckpt.get("reward_config", LatentRewardConfig().to_dict()),
            "imag_config": ckpt.get("imag_config"),
            "train_config": ckpt.get("train_config"),
            "action_block": action_block,
            "history_frames": int(ckpt.get("history_frames", 3)),
            "best_eval_metric": ckpt.get("best_eval_metric"),
        }
        return policy, meta
