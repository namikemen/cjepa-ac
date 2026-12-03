#!/usr/bin/env python3
"""Short-horizon C-JEPA latent imagination rollouts for PushT_AC.

Uses the frozen CausalWM_AP predictor to roll out H_imag imagined slot + proprio
transitions under the current Actor policy and score each transition with r_IS-dist
(or its uniform-weight ablation) via C-JEPA attention weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .hungarian_gpu import align_slots_to_reference
from .latent_reward import (
    InteractionSensitiveLatentReward,
    compute_interaction_weights,
    predict_with_attention,
)

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


@dataclass
class ImaginationConfig:
    """Configuration for C-JEPA model-based latent imagination rollouts."""

    horizon: int = 3
    batch_size: int = 64
    noise_std: float = 0.15
    every: int = 2
    warmup_steps: int = 10000
    critic_weight: float = 0.5
    actor_weight: float = 0.25
    proprio_clip: float = 8.0
    use_amp: bool = True
    prefer_same_ep_goals: bool = True

    def __post_init__(self) -> None:
        if int(self.horizon) < 0:
            raise ValueError(f"horizon must be >= 0, got {self.horizon}.")
        if int(self.batch_size) <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}.")
        if int(self.every) <= 0:
            raise ValueError(f"every must be >= 1, got {self.every}.")
        if int(self.warmup_steps) < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}.")
        if float(self.noise_std) < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {self.noise_std}.")
        if float(self.critic_weight) < 0.0 or float(self.actor_weight) < 0.0:
            raise ValueError("critic_weight and actor_weight must be >= 0.")
        if float(self.proprio_clip) <= 0.0:
            raise ValueError(f"proprio_clip must be > 0, got {self.proprio_clip}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ImaginationConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


if _HAS_TORCH:

    class ProprioEmbedDecoder:
        """Exact least-squares pseudoinverse decoder for C-JEPA's affine Conv1d(4, 128, 1) proprio encoder."""

        def __init__(self, proprio_encoder: Any) -> None:
            patch_embed = getattr(proprio_encoder, "patch_embed", None)
            if patch_embed is None:
                raise ValueError("Expected proprio_encoder to expose .patch_embed Conv1d layer.")
            weight = patch_embed.weight.detach().float()
            if weight.ndim == 3:
                if weight.shape[-1] != 1:
                    raise ValueError(
                        f"Expected kernel_size=1 for proprio patch_embed, got shape {tuple(weight.shape)}."
                    )
                weight = weight.squeeze(-1)  # (emb_dim, proprio_dim)
            elif weight.ndim != 2:
                raise ValueError(f"Unexpected proprio patch_embed weight ndim={weight.ndim}.")

            bias = (
                patch_embed.bias.detach().float()
                if getattr(patch_embed, "bias", None) is not None
                else torch.zeros(weight.shape[0], dtype=torch.float32, device=weight.device)
            )
            self._w_pinv_t = torch.linalg.pinv(weight).t().contiguous()  # (emb_dim, proprio_dim)
            self._bias = bias

        def decode(self, p_emb: torch.Tensor, clip: float | None = 8.0) -> torch.Tensor:
            """Invert `p_emb = p @ W^T + b` back to normalized 4-D proprioception."""
            if self._w_pinv_t.device != p_emb.device:
                self._w_pinv_t = self._w_pinv_t.to(p_emb.device)
                self._bias = self._bias.to(p_emb.device)
            p_dec = (p_emb.float() - self._bias) @ self._w_pinv_t
            if clip is not None and float(clip) > 0.0:
                p_dec = p_dec.clamp(-float(clip), float(clip))
            return p_dec

    def _select_imagination_indices(
        real_batch: Mapping[str, torch.Tensor],
        max_batch: int,
        prefer_same_ep_goals: bool,
    ) -> torch.Tensor:
        bsz = int(real_batch["z_hist"].shape[0])
        b_im = min(int(max_batch), bsz)
        device = real_batch["z_hist"].device
        if not prefer_same_ep_goals or "goal_offset" not in real_batch:
            return torch.arange(b_im, device=device, dtype=torch.long)

        offsets = real_batch["goal_offset"]
        same_idx = torch.nonzero(offsets > 0, as_tuple=False).squeeze(-1)
        if int(same_idx.numel()) >= b_im:
            return same_idx[:b_im]
        if int(same_idx.numel()) == 0:
            return torch.arange(b_im, device=device, dtype=torch.long)
        other_idx = torch.nonzero(offsets <= 0, as_tuple=False).squeeze(-1)
        need = b_im - int(same_idx.numel())
        return torch.cat([same_idx, other_idx[:need]], dim=0)

    def rollout_cjepa_imagination(
        world_model: Any,
        actor: Any,
        reward_fn: InteractionSensitiveLatentReward,
        proprio_decoder: ProprioEmbedDecoder,
        real_batch: Mapping[str, torch.Tensor],
        imag_cfg: ImaginationConfig,
        max_action_norm: float,
    ) -> dict[str, torch.Tensor] | None:
        """Generate detached short-horizon imagined transitions from real offline history windows."""
        horizon = int(imag_cfg.horizon)
        if horizon <= 0:
            return None

        sel = _select_imagination_indices(
            real_batch=real_batch,
            max_batch=imag_cfg.batch_size,
            prefer_same_ep_goals=imag_cfg.prefer_same_ep_goals,
        )
        z_hist = real_batch["z_hist"].index_select(0, sel).float()
        p_hist = real_batch["p_hist"].index_select(0, sel).float()
        a_hist = real_batch["a_hist"].index_select(0, sel).float()
        z_goal = real_batch["z_goal"].index_select(0, sel).float()
        has_p_goal = "p_goal" in real_batch and real_batch["p_goal"] is not None
        p_goal = real_batch["p_goal"].index_select(0, sel).float() if has_p_goal else None

        t_hist = int(z_hist.shape[1])
        num_visual_slots = int(z_hist.shape[2])
        t_total = t_hist + int(world_model.predictor.pred_frames)

        was_actor_training = bool(getattr(actor, "training", False))
        actor.eval()
        try:
            with torch.no_grad():
                p_emb_hist = world_model.proprio_encoder(p_hist).float()
                a_emb_hist = world_model.action_encoder(a_hist).float()
                emb_hist = torch.cat(
                    [z_hist, p_emb_hist.unsqueeze(2), a_emb_hist.unsqueeze(2)],
                    dim=2,
                )
                num_total_slots = int(emb_hist.shape[2])

                z_curr = z_hist[:, -1].clone()
                p_curr = p_hist[:, -1].clone()

                z_t_list: list[torch.Tensor] = []
                p_t_list: list[torch.Tensor] = []
                a_t_list: list[torch.Tensor] = []
                rew_list: list[torch.Tensor] = []
                z_next_list: list[torch.Tensor] = []
                p_next_list: list[torch.Tensor] = []
                z_goal_list: list[torch.Tensor] = []
                p_goal_list: list[torch.Tensor] = []
                step_list: list[torch.Tensor] = []

                use_cuda_amp = bool(imag_cfg.use_amp and emb_hist.is_cuda)
                rew_cfg = reward_fn.config

                for h in range(horizon):
                    a_imag = actor(z_curr, z_goal, p_curr, p_goal).float()
                    if imag_cfg.noise_std > 0.0:
                        a_imag = a_imag + torch.randn_like(a_imag) * float(imag_cfg.noise_std)
                    a_imag = a_imag.clamp(-float(max_action_norm), float(max_action_norm))

                    a_imag_emb = world_model.action_encoder(a_imag.unsqueeze(1)).float()  # (B_im, 1, D)
                    step_emb = emb_hist.clone()
                    step_emb[:, -1, -1, :] = a_imag_emb[:, 0, :]

                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda_amp):
                        pred_future, attn_list = predict_with_attention(
                            world_model.predictor, step_emb, no_grad=True
                        )

                    z_next_raw = pred_future[:, 0, :num_visual_slots, :].float()
                    z_next_imag = align_slots_to_reference(
                        slots=z_next_raw,
                        reference=z_curr,
                        cost_type=rew_cfg.cost_type,
                    )
                    p_next_emb = pred_future[:, 0, num_visual_slots : num_visual_slots + 1, :].float()
                    p_next_imag = proprio_decoder.decode(p_next_emb[:, 0, :], clip=imag_cfg.proprio_clip)

                    if rew_cfg.mode == "is_dist":
                        w_s_imag = compute_interaction_weights(
                            attn_list,
                            total_frames=t_total,
                            num_total_slots=num_total_slots,
                            num_visual_slots=num_visual_slots,
                            history_frames=t_hist,
                            layer_mode=rew_cfg.layer_mode,
                            aux_mode=rew_cfg.aux_mode,
                            direction=rew_cfg.direction,
                            norm_mode=rew_cfg.norm_mode,
                            sharpness_power=rew_cfg.sharpness_power,
                            temperature=rew_cfg.temperature,
                            eps=rew_cfg.eps,
                        )
                    else:
                        w_s_imag = None

                    r_imag = reward_fn.compute_reward_from_weights(
                        z_next=z_next_imag,
                        z_goal=z_goal,
                        weights=w_s_imag,
                        z_curr=z_curr,
                    )["reward"].float()

                    z_t_list.append(z_curr)
                    p_t_list.append(p_curr)
                    a_t_list.append(a_imag)
                    rew_list.append(r_imag)
                    z_next_list.append(z_next_imag)
                    p_next_list.append(p_next_imag)
                    z_goal_list.append(z_goal)
                    if p_goal is not None:
                        p_goal_list.append(p_goal)
                    step_list.append(
                        torch.full((z_curr.shape[0],), h, device=z_curr.device, dtype=torch.int64)
                    )

                    if h + 1 < horizon:
                        next_frame = torch.cat(
                            [z_next_imag, p_next_emb, a_imag_emb],
                            dim=1,
                        )
                        emb_hist = torch.cat([emb_hist[:, 1:], next_frame.unsqueeze(1)], dim=1)
                        z_curr = z_next_imag
                        p_curr = p_next_imag
        finally:
            if was_actor_training:
                actor.train()

        out: dict[str, torch.Tensor] = {
            "z_t": torch.cat(z_t_list, dim=0).detach(),
            "p_t": torch.cat(p_t_list, dim=0).detach(),
            "a_t": torch.cat(a_t_list, dim=0).detach(),
            "reward": torch.cat(rew_list, dim=0).detach(),
            "z_next": torch.cat(z_next_list, dim=0).detach(),
            "p_next": torch.cat(p_next_list, dim=0).detach(),
            "z_goal": torch.cat(z_goal_list, dim=0).detach(),
            "imag_step": torch.cat(step_list, dim=0).detach(),
        }
        if p_goal is not None:
            out["p_goal"] = torch.cat(p_goal_list, dim=0).detach()
        return out
