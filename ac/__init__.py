"""Actor-Critic and latent reward modules for Group G23 (Causal-JEPA Push-T)."""

from .hungarian_gpu import (
    align_slots_to_reference,
    exact_hungarian_assignment,
    matched_slot_squared_distances,
    pairwise_slot_cost_matrix,
)
from .imagination import ImaginationConfig
from .latent_buffer import FORBIDDEN_GT_KEYS, HERConfig, OfflineLatentReplayBuffer
from .latent_reward import (
    InteractionSensitiveLatentReward,
    LatentRewardConfig,
    compute_interaction_weights,
    predict_with_attention,
)
from .networks import PushTACConfig, count_parameters
from .policy import (
    ALLOWED_POLICY_INFO_KEYS,
    filter_policy_info,
    load_paired_eval_episodes,
)
from .td3_bc import TD3BCConfig, compute_td3_bc_lambda

__all__ = [
    "ALLOWED_POLICY_INFO_KEYS",
    "FORBIDDEN_GT_KEYS",
    "HERConfig",
    "ImaginationConfig",
    "InteractionSensitiveLatentReward",
    "LatentRewardConfig",
    "OfflineLatentReplayBuffer",
    "PushTACConfig",
    "TD3BCConfig",
    "align_slots_to_reference",
    "compute_interaction_weights",
    "compute_td3_bc_lambda",
    "count_parameters",
    "exact_hungarian_assignment",
    "filter_policy_info",
    "load_paired_eval_episodes",
    "matched_slot_squared_distances",
    "pairwise_slot_cost_matrix",
    "predict_with_attention",
]

try:  # Optional PyTorch-only exports
    from .imagination import ProprioEmbedDecoder, rollout_cjepa_imagination
    from .networks import PushTActor, PushTTwinCritic, SlotSetEncoder
    from .policy import (
        OnlineLatentRewardTracker,
        PushTACPolicy,
        load_ac_policy_from_checkpoint,
    )
    from .td3_bc import PushTACAgent

    __all__.extend(
        [
            "OnlineLatentRewardTracker",
            "ProprioEmbedDecoder",
            "PushTACAgent",
            "PushTACPolicy",
            "PushTActor",
            "PushTTwinCritic",
            "SlotSetEncoder",
            "load_ac_policy_from_checkpoint",
            "rollout_cjepa_imagination",
        ]
    )
except ImportError:  # pragma: no cover
    pass
