#!/usr/bin/env python3
"""Offline + Model-Based Imagination TD3+BC agent for PushT_AC."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .networks import PushTACConfig

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


@dataclass
class TD3BCConfig:
    """Hyperparameters for Offline + Imagination TD3+BC optimization."""

    gamma: float = 0.95
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 1e-4
    policy_delay: int = 2
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    bc_alpha: float = 2.5
    grad_clip_norm: float = 10.0
    use_done_mask: bool = False
    critic_loss_type: str = "huber"  # "huber" | "mse"
    huber_delta: float = 10.0
    cosine_total_steps: int = 100000
    imag_critic_weight: float = 0.5
    imag_actor_weight: float = 0.25

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.gamma) <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}.")
        if not (0.0 < float(self.tau) <= 1.0):
            raise ValueError(f"tau must be in (0, 1], got {self.tau}.")
        if float(self.actor_lr) <= 0.0 or float(self.critic_lr) <= 0.0:
            raise ValueError("actor_lr and critic_lr must be > 0.")
        if float(self.min_lr) < 0.0:
            raise ValueError(f"min_lr must be >= 0, got {self.min_lr}.")
        if int(self.policy_delay) < 1:
            raise ValueError(f"policy_delay must be >= 1, got {self.policy_delay}.")
        if float(self.bc_alpha) < 0.0:
            raise ValueError(f"bc_alpha must be >= 0, got {self.bc_alpha}.")
        if float(self.grad_clip_norm) < 0.0:
            raise ValueError(f"grad_clip_norm must be >= 0, got {self.grad_clip_norm}.")
        if self.critic_loss_type not in ("huber", "mse"):
            raise ValueError(
                f"critic_loss_type must be 'huber' or 'mse', got '{self.critic_loss_type}'."
            )
        if float(self.huber_delta) <= 0.0:
            raise ValueError(f"huber_delta must be > 0, got {self.huber_delta}.")
        if int(self.cosine_total_steps) < 1:
            raise ValueError(f"cosine_total_steps must be >= 1, got {self.cosine_total_steps}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TD3BCConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def compute_td3_bc_lambda(mean_abs_q: float, alpha: float, eps: float = 1e-6) -> float:
    """Compute TD3+BC Q-normalization coefficient lambda = alpha / max(|Q|_mean, eps)."""
    if float(alpha) <= 0.0:
        return 0.0
    denom = max(abs(float(mean_abs_q)), float(eps))
    return float(alpha) / denom


if _HAS_TORCH:
    from .networks import PushTActor, PushTTwinCritic

    def _soft_update(source: torch.nn.Module, target: torch.nn.Module, tau: float) -> None:
        with torch.no_grad():
            for p_src, p_tgt in zip(source.parameters(), target.parameters()):
                p_tgt.data.lerp_(p_src.data, float(tau))

    class PushTACAgent:
        """Offline + Model-Based Imagination TD3+BC agent operating purely on latent slots + proprio."""

        def __init__(
            self,
            ac_cfg: PushTACConfig | None = None,
            train_cfg: TD3BCConfig | None = None,
            device: str | torch.device = "cpu",
        ) -> None:
            self.ac_cfg = ac_cfg or PushTACConfig()
            self.train_cfg = train_cfg or TD3BCConfig()
            self.device = torch.device(device)

            self.actor = PushTActor(self.ac_cfg).to(self.device)
            self.actor_target = copy.deepcopy(self.actor).to(self.device).eval()
            self.actor_target.requires_grad_(False)

            self.critic = PushTTwinCritic(self.ac_cfg).to(self.device)
            self.critic_target = copy.deepcopy(self.critic).to(self.device).eval()
            self.critic_target.requires_grad_(False)

            self.actor_opt = torch.optim.AdamW(
                self.actor.parameters(),
                lr=float(self.train_cfg.actor_lr),
                weight_decay=float(self.train_cfg.weight_decay),
            )
            self.critic_opt = torch.optim.AdamW(
                self.critic.parameters(),
                lr=float(self.train_cfg.critic_lr),
                weight_decay=float(self.train_cfg.weight_decay),
            )

            actor_steps = max(1, int(self.train_cfg.cosine_total_steps) // max(1, int(self.train_cfg.policy_delay)))
            critic_steps = max(1, int(self.train_cfg.cosine_total_steps))
            self.actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.actor_opt, T_max=actor_steps, eta_min=float(self.train_cfg.min_lr)
            )
            self.critic_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.critic_opt, T_max=critic_steps, eta_min=float(self.train_cfg.min_lr)
            )

            self.total_updates: int = 0
            self._last_actor_metrics: dict[str, float] = {
                "actor_loss": 0.0,
                "bc_loss": 0.0,
                "q_pi_mean": 0.0,
                "lambda_bc": 0.0,
                "action_abs_mean": 0.0,
                "action_sat_frac": 0.0,
            }

        def _get_p_goal(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor | None:
            if not self.ac_cfg.use_goal_proprio:
                return None
            return batch.get("p_goal")

        def _compute_critic_loss(
            self,
            batch: Mapping[str, torch.Tensor],
            rewards: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            tcfg = self.train_cfg
            max_act = float(self.ac_cfg.max_action_norm)
            p_goal = self._get_p_goal(batch)

            with torch.no_grad():
                next_a = self.actor_target(
                    z_t=batch["z_next"],
                    z_goal=batch["z_goal"],
                    p_t=batch["p_next"],
                    p_goal=p_goal,
                )
                if tcfg.target_policy_noise > 0.0:
                    noise = torch.randn_like(next_a) * float(tcfg.target_policy_noise)
                    noise = noise.clamp(-float(tcfg.target_noise_clip), float(tcfg.target_noise_clip))
                    next_a = (next_a + noise).clamp(-max_act, max_act)

                tq1, tq2 = self.critic_target(
                    z_t=batch["z_next"],
                    action=next_a,
                    z_goal=batch["z_goal"],
                    p_t=batch["p_next"],
                    p_goal=p_goal,
                )
                target_q = torch.minimum(tq1, tq2)
                if tcfg.use_done_mask and "done" in batch:
                    not_done = 1.0 - batch["done"].float()
                else:
                    not_done = 1.0
                target_y = rewards.float() + float(tcfg.gamma) * not_done * target_q

            q1, q2 = self.critic(
                z_t=batch["z_t"],
                action=batch["a_t"],
                z_goal=batch["z_goal"],
                p_t=batch["p_t"],
                p_goal=p_goal,
            )
            if tcfg.critic_loss_type == "huber":
                delta = float(tcfg.huber_delta)
                loss = F.huber_loss(q1, target_y, delta=delta) + F.huber_loss(q2, target_y, delta=delta)
            else:
                loss = F.mse_loss(q1, target_y) + F.mse_loss(q2, target_y)
            return loss, q1.detach(), target_y.detach()

        def update(
            self,
            real_batch: Mapping[str, torch.Tensor],
            real_rewards: torch.Tensor,
            imag_batch: Mapping[str, torch.Tensor] | None = None,
        ) -> dict[str, float]:
            tcfg = self.train_cfg
            self.total_updates += 1
            self.actor.train()
            self.critic.train()

            real_c_loss, q1_real, target_real = self._compute_critic_loss(real_batch, real_rewards)
            total_c_loss = real_c_loss
            imag_c_loss_val = 0.0
            imag_r_mean = 0.0
            if imag_batch is not None and float(tcfg.imag_critic_weight) > 0.0:
                imag_rew = imag_batch["reward"]
                imag_c_loss, _, _ = self._compute_critic_loss(imag_batch, imag_rew)
                total_c_loss = total_c_loss + float(tcfg.imag_critic_weight) * imag_c_loss
                imag_c_loss_val = float(imag_c_loss.detach().item())
                imag_r_mean = float(imag_rew.float().mean().item())

            if not torch.isfinite(total_c_loss):
                raise FloatingPointError(f"Non-finite critic loss at update {self.total_updates}: {total_c_loss}")

            self.critic_opt.zero_grad(set_to_none=True)
            total_c_loss.backward()
            if tcfg.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float(tcfg.grad_clip_norm))
            self.critic_opt.step()
            self.critic_sched.step()

            actor_updated = 0.0
            if self.total_updates % int(tcfg.policy_delay) == 0:
                actor_updated = 1.0
                for p in self.critic.parameters():
                    p.requires_grad_(False)
                try:
                    p_goal = self._get_p_goal(real_batch)
                    a_pi = self.actor(
                        z_t=real_batch["z_t"],
                        z_goal=real_batch["z_goal"],
                        p_t=real_batch["p_t"],
                        p_goal=p_goal,
                    )
                    q_pi = self.critic.q1(
                        z_t=real_batch["z_t"],
                        action=a_pi,
                        z_goal=real_batch["z_goal"],
                        p_t=real_batch["p_t"],
                        p_goal=p_goal,
                    )
                    if float(tcfg.bc_alpha) > 0.0:
                        lam = float(tcfg.bc_alpha) / q_pi.abs().mean().detach().clamp(min=1e-6)
                    else:
                        lam = 0.0

                    if "goal_offset" in real_batch:
                        bc_mask = (real_batch["goal_offset"] > 0).float()
                    else:
                        bc_mask = torch.ones_like(q_pi)
                    per_sample_mse = ((a_pi - real_batch["a_t"].float()) ** 2).mean(dim=-1)
                    bc_loss = (bc_mask * per_sample_mse).sum() / bc_mask.sum().clamp(min=1.0)

                    actor_loss = -lam * q_pi.mean() + bc_loss
                    if imag_batch is not None and float(tcfg.imag_actor_weight) > 0.0:
                        imag_p_goal = self._get_p_goal(imag_batch)
                        a_imag_pi = self.actor(
                            z_t=imag_batch["z_t"],
                            z_goal=imag_batch["z_goal"],
                            p_t=imag_batch["p_t"],
                            p_goal=imag_p_goal,
                        )
                        q_imag_pi = self.critic.q1(
                            z_t=imag_batch["z_t"],
                            action=a_imag_pi,
                            z_goal=imag_batch["z_goal"],
                            p_t=imag_batch["p_t"],
                            p_goal=imag_p_goal,
                        )
                        actor_loss = actor_loss + float(tcfg.imag_actor_weight) * (-lam * q_imag_pi.mean())

                    if not torch.isfinite(actor_loss):
                        raise FloatingPointError(
                            f"Non-finite actor loss at update {self.total_updates}: {actor_loss}"
                        )

                    self.actor_opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    if tcfg.grad_clip_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), float(tcfg.grad_clip_norm))
                    self.actor_opt.step()
                    self.actor_sched.step()

                    _soft_update(self.actor, self.actor_target, tcfg.tau)
                    _soft_update(self.critic, self.critic_target, tcfg.tau)

                    sat_thresh = 0.95 * float(self.ac_cfg.max_action_norm)
                    self._last_actor_metrics = {
                        "actor_loss": float(actor_loss.detach().item()),
                        "bc_loss": float(bc_loss.detach().item()),
                        "q_pi_mean": float(q_pi.detach().mean().item()),
                        "lambda_bc": float(lam.item() if torch.is_tensor(lam) else lam),
                        "action_abs_mean": float(a_pi.detach().abs().mean().item()),
                        "action_sat_frac": float((a_pi.detach().abs() > sat_thresh).float().mean().item()),
                    }
                finally:
                    for p in self.critic.parameters():
                        p.requires_grad_(True)

            metrics = {
                "critic_loss": float(total_c_loss.detach().item()),
                "real_critic_loss": float(real_c_loss.detach().item()),
                "imag_critic_loss": imag_c_loss_val,
                "q_real_mean": float(q1_real.mean().item()),
                "target_q_mean": float(target_real.mean().item()),
                "real_reward_mean": float(real_rewards.float().mean().item()),
                "imag_reward_mean": imag_r_mean,
                "actor_updated": actor_updated,
                "actor_lr": float(self.actor_opt.param_groups[0]["lr"]),
                "critic_lr": float(self.critic_opt.param_groups[0]["lr"]),
            }
            metrics.update(self._last_actor_metrics)
            return metrics

        def evaluate_latent_batch(
            self,
            val_batch: Mapping[str, torch.Tensor],
            val_rewards: torch.Tensor,
        ) -> dict[str, float]:
            """Evaluate held-out offline validation batch without updating weights."""
            was_actor_train = bool(self.actor.training)
            was_critic_train = bool(self.critic.training)
            self.actor.eval()
            self.critic.eval()
            try:
                with torch.no_grad():
                    td_loss, q1_val, _ = self._compute_critic_loss(val_batch, val_rewards)
                    p_goal = self._get_p_goal(val_batch)
                    a_pi = self.actor(
                        z_t=val_batch["z_t"],
                        z_goal=val_batch["z_goal"],
                        p_t=val_batch["p_t"],
                        p_goal=p_goal,
                    )
                    if "goal_offset" in val_batch:
                        mask = (val_batch["goal_offset"] > 0).float()
                    else:
                        mask = torch.ones_like(q1_val)
                    per_mse = ((a_pi - val_batch["a_t"].float()) ** 2).mean(dim=-1)
                    action_mse = (mask * per_mse).sum() / mask.sum().clamp(min=1.0)
                    sat_thresh = 0.95 * float(self.ac_cfg.max_action_norm)
                    return {
                        "val/td_loss": float(td_loss.item()),
                        "val/q_mean": float(q1_val.mean().item()),
                        "val/action_mse": float(action_mse.item()),
                        "val/action_abs_mean": float(a_pi.abs().mean().item()),
                        "val/action_sat_frac": float((a_pi.abs() > sat_thresh).float().mean().item()),
                        "val/reward_mean": float(val_rewards.float().mean().item()),
                    }
            finally:
                self.actor.train(was_actor_train)
                self.critic.train(was_critic_train)

        def state_dict(self) -> dict[str, Any]:
            return {
                "ac_config": self.ac_cfg.to_dict(),
                "train_config": self.train_cfg.to_dict(),
                "total_updates": int(self.total_updates),
                "actor": self.actor.state_dict(),
                "actor_target": self.actor_target.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
                "actor_sched": self.actor_sched.state_dict(),
                "critic_sched": self.critic_sched.state_dict(),
            }

        def load_state_dict(self, state: Mapping[str, Any]) -> None:
            self.total_updates = int(state["total_updates"])
            self.actor.load_state_dict(state["actor"])
            self.actor_target.load_state_dict(state["actor_target"])
            self.critic.load_state_dict(state["critic"])
            self.critic_target.load_state_dict(state["critic_target"])
            self.actor_opt.load_state_dict(state["actor_opt"])
            self.critic_opt.load_state_dict(state["critic_opt"])
            if "actor_sched" in state:
                self.actor_sched.load_state_dict(state["actor_sched"])
            if "critic_sched" in state:
                self.critic_sched.load_state_dict(state["critic_sched"])
