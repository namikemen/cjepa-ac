#!/usr/bin/env python3
"""Permutation-invariant Set-Attention Actor-Critic networks for PushT_AC.

Strictly matches PushT_CEM's sensory inputs (visual object slots z_t, z_goal and
proprioception p_t, optional p_goal) with zero access to ground-truth block state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .hungarian_gpu import align_slots_to_reference

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False


@dataclass
class PushTACConfig:
    """Architecture configuration for Set-Attention PushT_AC Actor and Twin Critics."""

    num_slots: int = 4
    slot_dim: int = 128
    proprio_dim: int = 4
    action_dim: int = 10
    use_goal_proprio: bool = True
    d_model: int = 128
    n_heads: int = 4
    ffn_dim: int = 256
    n_layers: int = 2
    latent_dim: int = 256
    mlp_hidden_dim: int = 256
    max_action_norm: float = 5.0
    hungarian_cost_type: str = "mse"
    align_goal_to_curr: bool = True

    def __post_init__(self) -> None:
        positive_ints = (
            ("num_slots", self.num_slots),
            ("slot_dim", self.slot_dim),
            ("proprio_dim", self.proprio_dim),
            ("action_dim", self.action_dim),
            ("d_model", self.d_model),
            ("n_heads", self.n_heads),
            ("ffn_dim", self.ffn_dim),
            ("n_layers", self.n_layers),
            ("latent_dim", self.latent_dim),
            ("mlp_hidden_dim", self.mlp_hidden_dim),
        )
        for name, val in positive_ints:
            if int(val) <= 0:
                raise ValueError(f"{name} must be positive, got {val}.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if float(self.max_action_norm) <= 0.0:
            raise ValueError(f"max_action_norm must be > 0, got {self.max_action_norm}.")
        if self.hungarian_cost_type not in ("mse", "cosine"):
            raise ValueError(
                f"hungarian_cost_type must be 'mse' or 'cosine', got '{self.hungarian_cost_type}'."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PushTACConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def count_parameters(module: Any) -> int:
    """Count total trainable + non-trainable scalar parameters of a PyTorch module."""
    if module is None:
        return 0
    return int(sum(p.numel() for p in module.parameters()))


if _HAS_TORCH:

    class _PreNormTransformerBlock(nn.Module):
        """Pre-LayerNorm multi-head self-attention + GELU FFN block without positional bias."""

        def __init__(self, d_model: int, n_heads: int, ffn_dim: int) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=0.0,
                batch_first=True,
            )
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, ffn_dim),
                nn.GELU(),
                nn.Linear(ffn_dim, d_model),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm1(x)
            attn_out, _ = self.attn(h, h, h, need_weights=False)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            return x

    class SlotSetEncoder(nn.Module):
        """Permutation-invariant Set/Cross-Attention encoder over (z_t, z_goal, p_t, [p_goal])."""

        def __init__(self, config: PushTACConfig | None = None) -> None:
            super().__init__()
            self.config = config or PushTACConfig()
            cfg = self.config

            slot_in_dim = 3 * cfg.slot_dim + 1
            self.slot_mlp = nn.Sequential(
                nn.Linear(slot_in_dim, cfg.d_model),
                nn.LayerNorm(cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.LayerNorm(cfg.d_model),
            )

            prop_in_dim = 3 * cfg.proprio_dim if cfg.use_goal_proprio else cfg.proprio_dim
            self.proprio_mlp = nn.Sequential(
                nn.Linear(prop_in_dim, cfg.d_model),
                nn.LayerNorm(cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.LayerNorm(cfg.d_model),
            )

            # Shared across all visual slots -> preserves strict permutation equivariance.
            self.vis_type_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            self.prop_type_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            nn.init.normal_(self.vis_type_emb, std=0.02)
            nn.init.normal_(self.prop_type_emb, std=0.02)

            self.blocks = nn.ModuleList(
                [
                    _PreNormTransformerBlock(cfg.d_model, cfg.n_heads, cfg.ffn_dim)
                    for _ in range(cfg.n_layers)
                ]
            )
            self.final_norm = nn.LayerNorm(cfg.d_model)

            self.pool_query = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            nn.init.normal_(self.pool_query, std=0.02)
            self.pool_attn = nn.MultiheadAttention(
                embed_dim=cfg.d_model,
                num_heads=cfg.n_heads,
                dropout=0.0,
                batch_first=True,
            )

            self.readout = nn.Sequential(
                nn.Linear(3 * cfg.d_model, cfg.latent_dim),
                nn.LayerNorm(cfg.latent_dim),
                nn.GELU(),
            )

        def forward(
            self,
            z_t: torch.Tensor,
            z_goal: torch.Tensor,
            p_t: torch.Tensor,
            p_goal: torch.Tensor | None = None,
        ) -> torch.Tensor:
            cfg = self.config
            z_t_f = z_t.float()
            z_goal_f = z_goal.float()
            p_t_f = p_t.float()

            if z_t_f.ndim != 3 or z_goal_f.shape != z_t_f.shape:
                raise ValueError(
                    f"Expected z_t and z_goal shape (B, {cfg.num_slots}, {cfg.slot_dim}), "
                    f"got {tuple(z_t_f.shape)} and {tuple(z_goal_f.shape)}."
                )

            if cfg.align_goal_to_curr:
                z_goal_aligned = align_slots_to_reference(
                    slots=z_goal_f,
                    reference=z_t_f,
                    cost_type=cfg.hungarian_cost_type,
                )
            else:
                z_goal_aligned = z_goal_f

            diff = z_t_f - z_goal_aligned
            dist = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
            slot_pair_feat = torch.cat([z_t_f, z_goal_aligned, diff, dist], dim=-1)
            vis_tokens = self.slot_mlp(slot_pair_feat) + self.vis_type_emb

            if cfg.use_goal_proprio:
                if p_goal is None:
                    raise ValueError("p_goal must be provided when use_goal_proprio=True.")
                p_goal_f = p_goal.float()
                prop_in = torch.cat([p_t_f, p_goal_f, p_t_f - p_goal_f], dim=-1)
            else:
                prop_in = p_t_f
            prop_token = self.proprio_mlp(prop_in).unsqueeze(1) + self.prop_type_emb

            n_vis = int(vis_tokens.shape[1])
            tokens = torch.cat([vis_tokens, prop_token], dim=1)
            for blk in self.blocks:
                tokens = blk(tokens)
            tokens = self.final_norm(tokens)

            v_out = tokens[:, :n_vis, :]
            p_out = tokens[:, n_vis, :]

            q = self.pool_query.expand(v_out.shape[0], -1, -1)
            attn_pool, _ = self.pool_attn(q, v_out, v_out, need_weights=False)
            attn_pool = attn_pool.squeeze(1)
            mean_pool = v_out.mean(dim=1)

            fused = torch.cat([attn_pool, mean_pool, p_out], dim=-1)
            return self.readout(fused)

    def _build_mlp_head(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    class PushTActor(nn.Module):
        """Deterministic bounded continuous actor pi_theta(a_t | z_t, z_goal, p_t, [p_goal])."""

        def __init__(self, config: PushTACConfig | None = None) -> None:
            super().__init__()
            self.config = config or PushTACConfig()
            cfg = self.config
            self.encoder = SlotSetEncoder(cfg)
            self.head = _build_mlp_head(cfg.latent_dim, cfg.mlp_hidden_dim, cfg.action_dim)
            final_layer = self.head[-1]
            nn.init.uniform_(final_layer.weight, -3e-3, 3e-3)
            nn.init.zeros_(final_layer.bias)

        def forward(
            self,
            z_t: torch.Tensor,
            z_goal: torch.Tensor,
            p_t: torch.Tensor,
            p_goal: torch.Tensor | None = None,
        ) -> torch.Tensor:
            feat = self.encoder(z_t=z_t, z_goal=z_goal, p_t=p_t, p_goal=p_goal)
            raw = self.head(feat)
            return float(self.config.max_action_norm) * torch.tanh(raw)

    class PushTTwinCritic(nn.Module):
        """Twin Q-critics with a dedicated SlotSetEncoder isolated from Actor gradients."""

        def __init__(self, config: PushTACConfig | None = None) -> None:
            super().__init__()
            self.config = config or PushTACConfig()
            cfg = self.config
            self.encoder = SlotSetEncoder(cfg)
            in_dim = cfg.latent_dim + cfg.action_dim
            self.q1_head = _build_mlp_head(in_dim, cfg.mlp_hidden_dim, 1)
            self.q2_head = _build_mlp_head(in_dim, cfg.mlp_hidden_dim, 1)

        def forward(
            self,
            z_t: torch.Tensor,
            action: torch.Tensor,
            z_goal: torch.Tensor,
            p_t: torch.Tensor,
            p_goal: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            feat = self.encoder(z_t=z_t, z_goal=z_goal, p_t=p_t, p_goal=p_goal)
            sa = torch.cat([feat, action.float()], dim=-1)
            q1 = self.q1_head(sa).squeeze(-1)
            q2 = self.q2_head(sa).squeeze(-1)
            return q1, q2

        def q1(
            self,
            z_t: torch.Tensor,
            action: torch.Tensor,
            z_goal: torch.Tensor,
            p_t: torch.Tensor,
            p_goal: torch.Tensor | None = None,
        ) -> torch.Tensor:
            feat = self.encoder(z_t=z_t, z_goal=z_goal, p_t=p_t, p_goal=p_goal)
            sa = torch.cat([feat, action.float()], dim=-1)
            return self.q1_head(sa).squeeze(-1)
