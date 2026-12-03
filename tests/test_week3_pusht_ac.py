#!/usr/bin/env python3
"""Unit tests for Week 3 PushT_AC modules (networks, imagination, TD3+BC, policy, eval hook).

Pure-Python stdlib tests run locally on macOS; PyTorch/CUDA/NumPy tests run automatically
when those libraries are present (e.g., on Kaggle T4).
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from ac.imagination import ImaginationConfig
from ac.latent_buffer import HERConfig, OfflineLatentReplayBuffer
from ac.latent_reward import InteractionSensitiveLatentReward, LatentRewardConfig
from ac.networks import PushTACConfig, count_parameters
from ac.policy import filter_policy_info, load_paired_eval_episodes
from ac.td3_bc import TD3BCConfig, compute_td3_bc_lambda
from diagnostics.eval_harness import TimedPolicyWrapper

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False


PROJECT_ROOT = Path(__file__).resolve().parents[1]


if _HAS_TORCH:
    from ac.imagination import ProprioEmbedDecoder, rollout_cjepa_imagination
    from ac.networks import PushTActor, PushTTwinCritic, SlotSetEncoder
    from ac.policy import OnlineLatentRewardTracker, PushTACPolicy
    from ac.td3_bc import PushTACAgent

    class _MockConvEmbedder(nn.Module):
        def __init__(self, in_chans: int, emb_dim: int) -> None:
            super().__init__()
            self.patch_embed = nn.Conv1d(in_chans, emb_dim, kernel_size=1, stride=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.patch_embed(x.permute(0, 2, 1)).permute(0, 2, 1)

    class _MockTransformer(nn.Module):
        def __init__(self, d_slot: int, n_layers: int = 2) -> None:
            super().__init__()
            self.n_layers = n_layers
            self.proj = nn.Linear(d_slot, d_slot)

        def forward(self, x_flat: torch.Tensor, return_attention: bool = False):
            bsz, seq_len, _ = x_flat.shape
            out = torch.tanh(self.proj(x_flat))
            if not return_attention:
                return out
            attns = []
            for _ in range(self.n_layers):
                raw = torch.ones((bsz, seq_len, seq_len), device=x_flat.device, dtype=x_flat.dtype)
                raw = raw / float(seq_len)
                attns.append(raw)
            return out, attns

    class _MockPredictor(nn.Module):
        def __init__(self, t_total: int = 4, n_slots: int = 6, d_slot: int = 128) -> None:
            super().__init__()
            self.pred_frames = 1
            self.time_pos_embed = nn.Parameter(torch.zeros(1, t_total, n_slots, d_slot))
            self.id_projector = nn.Linear(d_slot, d_slot)
            self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, d_slot))
            self.transformer = _MockTransformer(d_slot=d_slot, n_layers=2)
            self.to_out = nn.Linear(d_slot, d_slot)

    class _MockWorldModel(nn.Module):
        def __init__(self, num_slots: int = 4, slot_dim: int = 128) -> None:
            super().__init__()
            self.num_slots = num_slots
            self.slot_dim = slot_dim
            self.history_size = 3
            self.proprio_encoder = _MockConvEmbedder(4, slot_dim)
            self.action_encoder = _MockConvEmbedder(10, slot_dim)
            self.predictor = _MockPredictor(t_total=4, n_slots=num_slots + 2, d_slot=slot_dim)
            self.feat_proj = nn.Linear(3, slot_dim)

        def encoder(self, imgs: torch.Tensor) -> dict[str, torch.Tensor]:
            # imgs: (B, T, 3, H, W) -> features: (B, T, 4, slot_dim)
            pooled = imgs.float().mean(dim=(-2, -1))  # (B, T, 3)
            feats = self.feat_proj(pooled).unsqueeze(2).expand(-1, -1, self.num_slots, -1)
            return {"features": feats}

        def initializer(self, batch_size: int) -> torch.Tensor:
            dev = next(self.parameters()).device
            return torch.zeros((batch_size, self.num_slots, self.slot_dim), device=dev)

        def slot_attention(self, slots_init: torch.Tensor, features: torch.Tensor) -> dict[str, torch.Tensor]:
            bsz, t_len, _, _ = features.shape
            offsets = torch.arange(self.num_slots, device=features.device, dtype=features.dtype).view(1, 1, -1, 1) * 0.1
            state = features + slots_init.unsqueeze(1) * 0.1 + offsets
            return {"state": state.reshape(bsz, t_len, self.num_slots, self.slot_dim)}


class TestWeek3PushTAC(unittest.TestCase):
    def test_configs_roundtrip_and_validation(self) -> None:
        ac_cfg = PushTACConfig()
        self.assertEqual(PushTACConfig.from_dict(ac_cfg.to_dict()), ac_cfg)
        with self.assertRaises(ValueError):
            PushTACConfig(d_model=100, n_heads=8)

        td3_cfg = TD3BCConfig()
        self.assertEqual(TD3BCConfig.from_dict(td3_cfg.to_dict()), td3_cfg)
        with self.assertRaises(ValueError):
            TD3BCConfig(gamma=1.2)
        with self.assertRaises(ValueError):
            TD3BCConfig(critic_loss_type="unknown")

        imag_cfg = ImaginationConfig()
        self.assertEqual(ImaginationConfig.from_dict(imag_cfg.to_dict()), imag_cfg)
        with self.assertRaises(ValueError):
            ImaginationConfig(horizon=-1)

        self.assertAlmostEqual(compute_td3_bc_lambda(mean_abs_q=5.0, alpha=2.5), 0.5, places=7)
        self.assertEqual(compute_td3_bc_lambda(mean_abs_q=5.0, alpha=0.0), 0.0)

    def test_policy_info_anti_leak_filter_and_non_mutation(self) -> None:
        raw_info = {
            "pixels": [[1, 2]],
            "goal": [[3, 4]],
            "proprio": [10.0, 20.0, 0.0, 0.0],
            "goal_proprio": [30.0, 40.0, 0.0, 0.0],
            "state": [float("nan")] * 7,
            "goal_state": [float("nan")] * 7,
            "coverage_pct": 99.9,
        }
        snapshot = dict(raw_info)
        filtered = filter_policy_info(raw_info)
        self.assertEqual(set(filtered.keys()), {"pixels", "goal", "proprio", "goal_proprio"})
        self.assertNotIn("state", filtered)
        self.assertNotIn("goal_state", filtered)
        self.assertNotIn("coverage_pct", filtered)
        self.assertEqual(raw_info.keys(), snapshot.keys())

    def test_load_paired_eval_episodes_from_week1_json(self) -> None:
        week1_s0 = PROJECT_ROOT / "results" / "week1" / "cjepa_cem_pusht_l2_s0.json"
        if not week1_s0.is_file():
            self.skipTest("Week 1 baseline JSON not present locally.")
        eps_all, starts_all, meta_all = load_paired_eval_episodes(week1_s0)
        self.assertEqual(len(eps_all), 50)
        self.assertEqual(len(starts_all), 50)
        self.assertEqual(meta_all["source_run_name"], "cjepa_cem_pusht_l2_s0")

        eps_4, starts_4, _ = load_paired_eval_episodes(week1_s0, max_episodes=4)
        self.assertEqual(eps_4, eps_all[:4])
        self.assertEqual(starts_4, starts_all[:4])

    @unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
    def test_encoder_param_budget_and_exact_permutation_invariance(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = PushTACConfig()
        encoder = SlotSetEncoder(cfg).to(device).eval()
        n_params = count_parameters(encoder)
        self.assertLess(n_params, 1_000_000)

        gen = torch.Generator(device="cpu").manual_seed(123)
        bsz = 8
        z_t = torch.randn(bsz, 4, 128, generator=gen).to(device)
        z_goal = torch.randn(bsz, 4, 128, generator=gen).to(device)
        p_t = torch.randn(bsz, 4, generator=gen).to(device)
        p_goal = torch.randn(bsz, 4, generator=gen).to(device)

        with torch.no_grad():
            out0 = encoder(z_t, z_goal, p_t, p_goal)
            perm_t = torch.tensor([2, 0, 3, 1], device=device)
            perm_g = torch.tensor([1, 3, 0, 2], device=device)
            out1 = encoder(z_t[:, perm_t], z_goal[:, perm_g], p_t, p_goal)

        self.assertEqual(tuple(out0.shape), (bsz, cfg.latent_dim))
        max_diff = float((out0 - out1).abs().max().item())
        self.assertLess(max_diff, 1e-4)

    @unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
    def test_actor_bounds_critic_gradients_and_fp16_safety(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = PushTACConfig(max_action_norm=5.0)
        actor = PushTActor(cfg).to(device)
        critic = PushTTwinCritic(cfg).to(device)

        bsz = 16
        z_t = torch.randn(bsz, 4, 128, device=device)
        z_goal = torch.randn(bsz, 4, 128, device=device)
        p_t = torch.randn(bsz, 4, device=device)
        p_goal = torch.randn(bsz, 4, device=device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            act = actor(z_t, z_goal, p_t, p_goal)
            q1, q2 = critic(z_t, act, z_goal, p_t, p_goal)

        self.assertEqual(tuple(act.shape), (bsz, 10))
        self.assertEqual(tuple(q1.shape), (bsz,))
        self.assertEqual(tuple(q2.shape), (bsz,))
        self.assertTrue(torch.isfinite(act).all().item())
        self.assertTrue(torch.isfinite(q1).all().item())
        self.assertTrue(torch.isfinite(q2).all().item())
        self.assertLessEqual(float(act.abs().max().item()), 5.0 + 1e-5)

        loss = -q1.mean() + (act ** 2).mean()
        loss.backward()
        actor_grad_norm = sum(float(p.grad.abs().sum().item()) for p in actor.parameters() if p.grad is not None)
        critic_grad_norm = sum(float(p.grad.abs().sum().item()) for p in critic.parameters() if p.grad is not None)
        self.assertGreater(actor_grad_norm, 0.0)
        self.assertGreater(critic_grad_norm, 0.0)

    @unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
    def test_proprio_pinv_exact_roundtrip(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        enc = _MockConvEmbedder(4, 128).to(device)
        dec = ProprioEmbedDecoder(enc)
        p = torch.randn(10, 4, device=device)
        emb = enc(p.unsqueeze(1))[:, 0, :]
        p_rec = dec.decode(emb, clip=None)
        err = float((p - p_rec).abs().max().item())
        self.assertLess(err, 1e-4)

    @unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
    def test_imagination_rollout_and_td3_bc_update_and_resume(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wm = _MockWorldModel().to(device).eval()
        wm.requires_grad_(False)
        p_dec = ProprioEmbedDecoder(wm.proprio_encoder)

        ac_cfg = PushTACConfig()
        train_cfg = TD3BCConfig(policy_delay=2, cosine_total_steps=20)
        imag_cfg = ImaginationConfig(horizon=3, batch_size=6, warmup_steps=0, every=1)
        rew_fn = InteractionSensitiveLatentReward(
            LatentRewardConfig(mode="is_dist", layer_mode="mean_all", aux_mode="action_proprio", direction="both")
        )
        agent = PushTACAgent(ac_cfg=ac_cfg, train_cfg=train_cfg, device=device)

        bsz = 8
        real_batch = {
            "z_hist": torch.randn(bsz, 3, 4, 128, device=device),
            "z_t": torch.randn(bsz, 4, 128, device=device),
            "p_hist": torch.randn(bsz, 3, 4, device=device),
            "p_t": torch.randn(bsz, 4, device=device),
            "a_hist": torch.randn(bsz, 3, 10, device=device),
            "a_t": torch.randn(bsz, 10, device=device),
            "z_next": torch.randn(bsz, 4, 128, device=device),
            "p_next": torch.randn(bsz, 4, device=device),
            "z_goal": torch.randn(bsz, 4, 128, device=device),
            "p_goal": torch.randn(bsz, 4, device=device),
            "done": torch.zeros(bsz, device=device),
            "goal_offset": torch.tensor([10, 12, -1, 8, 5, -1, 15, 20], device=device),
        }
        real_batch["z_t"] = real_batch["z_hist"][:, -1]
        real_batch["p_t"] = real_batch["p_hist"][:, -1]
        real_batch["a_t"] = real_batch["a_hist"][:, -1]

        imag_batch = rollout_cjepa_imagination(
            world_model=wm,
            actor=agent.actor,
            reward_fn=rew_fn,
            proprio_decoder=p_dec,
            real_batch=real_batch,
            imag_cfg=imag_cfg,
            max_action_norm=ac_cfg.max_action_norm,
        )
        self.assertIsNotNone(imag_batch)
        self.assertEqual(tuple(imag_batch["z_t"].shape), (6 * 3, 4, 128))
        self.assertEqual(tuple(imag_batch["reward"].shape), (6 * 3,))
        self.assertTrue(torch.isfinite(imag_batch["reward"]).all().item())

        real_rew = rew_fn.compute_reward_with_model(
            world_model=wm,
            z_hist=real_batch["z_hist"],
            proprio_hist=real_batch["p_hist"],
            action_hist=real_batch["a_hist"],
            z_next=real_batch["z_next"],
            z_goal=real_batch["z_goal"],
            use_predicted_next=False,
        )["reward"]

        m1 = agent.update(real_batch, real_rew, imag_batch=None)
        self.assertEqual(m1["actor_updated"], 0.0)
        m2 = agent.update(real_batch, real_rew, imag_batch=imag_batch)
        self.assertEqual(m2["actor_updated"], 1.0)
        val_m = agent.evaluate_latent_batch(real_batch, real_rew)
        self.assertIn("val/action_mse", val_m)

        # Checkpoint state_dict roundtrip
        sd = agent.state_dict()
        agent2 = PushTACAgent(ac_cfg=ac_cfg, train_cfg=train_cfg, device=device)
        agent2.load_state_dict(sd)
        agent.actor.eval()
        agent2.actor.eval()
        with torch.no_grad():
            a1 = agent.actor(real_batch["z_t"], real_batch["z_goal"], real_batch["p_t"], real_batch["p_goal"])
            a2 = agent2.actor(real_batch["z_t"], real_batch["z_goal"], real_batch["p_t"], real_batch["p_goal"])
        self.assertAlmostEqual(float((a1 - a2).abs().max().item()), 0.0, places=6)

    @unittest.skipUnless(_HAS_TORCH and _HAS_NUMPY, "Requires PyTorch and NumPy")
    def test_pusht_ac_policy_anti_leak_nan_state_and_timed_wrapper(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wm = _MockWorldModel().to(device).eval()
        ac_cfg = PushTACConfig()
        actor = PushTActor(ac_cfg).to(device).eval()
        norm_stats = {
            "action_mean": [0.0, 0.0],
            "action_std": [0.2, 0.2],
            "proprio_mean": [200.0, 200.0, 0.0, 0.0],
            "proprio_std": [100.0, 100.0, 50.0, 50.0],
        }

        policy = PushTACPolicy(
            world_model=wm,
            actor=actor,
            norm_stats=norm_stats,
            img_transform=None,
            ac_cfg=ac_cfg,
            device=device,
            exec_steps=1,
            action_block=5,
        )
        wrapped = TimedPolicyWrapper(policy)

        class _FakeEnv:
            num_envs = 4
            action_space = type("_Space", (), {"shape": (4, 2)})()

        wrapped.set_env(_FakeEnv())

        pixels = np.random.randint(0, 255, size=(4, 1, 16, 16, 3), dtype=np.uint8)
        goal = np.random.randint(0, 255, size=(4, 1, 16, 16, 3), dtype=np.uint8)
        proprio = np.random.randn(4, 1, 4).astype(np.float32) * 50.0 + 200.0
        goal_proprio = np.random.randn(4, 1, 4).astype(np.float32) * 50.0 + 200.0

        clean_info = {
            "pixels": pixels,
            "goal": goal,
            "proprio": proprio,
            "goal_proprio": goal_proprio,
            "state": np.zeros((4, 1, 7), dtype=np.float32),
            "goal_state": np.zeros((4, 1, 7), dtype=np.float32),
        }
        nan_info = {
            "pixels": pixels,
            "goal": goal,
            "proprio": proprio,
            "goal_proprio": goal_proprio,
            "state": np.full((4, 1, 7), np.nan, dtype=np.float32),
            "goal_state": np.full((4, 1, 7), np.nan, dtype=np.float32),
        }

        wrapped.reset_policy_state()
        act_clean = wrapped.get_action(clean_info)
        wrapped.reset_policy_state()
        act_nan = wrapped.get_action(nan_info)

        self.assertEqual(act_clean.shape, (4, 2))
        self.assertTrue(np.isfinite(act_nan).all())
        self.assertLess(float(np.abs(act_clean - act_nan).max()), 1e-6)

        # OnlineLatentRewardTracker check
        rew_fn = InteractionSensitiveLatentReward(LatentRewardConfig(mode="is_dist"))
        tracker = OnlineLatentRewardTracker(
            world_model=wm,
            reward_fn=rew_fn,
            norm_stats=norm_stats,
            img_transform=None,
            policy=policy,
            device=device,
            history_frames=3,
            action_block=5,
        )
        r0 = tracker(nan_info, nan_info, step_t=0, env_idx=0)
        r1 = tracker(nan_info, nan_info, step_t=0, env_idx=1)
        self.assertTrue(np.isfinite(r0) and np.isfinite(r1))

        # Verify exec_steps=5 yields 1 decision across 5 steps
        policy_chunked = PushTACPolicy(
            world_model=wm,
            actor=actor,
            norm_stats=norm_stats,
            img_transform=None,
            ac_cfg=ac_cfg,
            device=device,
            exec_steps=5,
            action_block=5,
        )
        wrapped_chunked = TimedPolicyWrapper(policy_chunked)
        wrapped_chunked.set_env(_FakeEnv())
        for _ in range(5):
            a_step = wrapped_chunked.get_action(clean_info)
            self.assertEqual(a_step.shape, (4, 2))
        summary = wrapped_chunked.get_timing_summary()
        self.assertEqual(summary["num_steps"], 5)
        self.assertEqual(summary["num_decisions"], 1)

    @unittest.skipUnless(_HAS_TORCH and _HAS_NUMPY, "Requires PyTorch and NumPy")
    def test_vectorized_numpy_buffer_throughput_and_her_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_dir = root / "train"
            split_dir.mkdir(parents=True)

            slots = np.random.randn(120, 4, 128).astype(np.float32)
            actions = np.random.randn(120, 2).astype(np.float32)
            proprios = np.random.randn(120, 4).astype(np.float32)
            np.save(split_dir / "slots.npy", slots)
            np.save(split_dir / "actions.npy", actions)
            np.save(split_dir / "proprios.npy", proprios)
            np.save(split_dir / "ep_starts.npy", np.array([0, 40, 80], dtype=np.int64))
            np.save(split_dir / "ep_lengths.npy", np.array([40, 40, 40], dtype=np.int64))

            stats = {
                "action_mean": actions.mean(axis=0).tolist(),
                "action_std": np.maximum(actions.std(axis=0), 1e-6).tolist(),
                "proprio_mean": proprios.mean(axis=0).tolist(),
                "proprio_std": np.maximum(proprios.std(axis=0), 1e-6).tolist(),
            }
            (root / "norm_stats.json").write_text(json.dumps(stats), encoding="utf-8")

            buf = OfflineLatentReplayBuffer.from_mmap_dir(
                split_dir,
                norm_stats_path=root / "norm_stats.json",
                config=HERConfig(history_frames=3, action_block=5, min_goal_offset=5, max_goal_offset=20),
                mmap=False,
            )
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            batch = buf.sample_batch(64, rng=random.Random(42), as_torch=True, device=device)
            self.assertEqual(tuple(batch["z_hist"].shape), (64, 3, 4, 128))
            self.assertEqual(tuple(batch["a_t"].shape), (64, 10))
            self.assertEqual(tuple(batch["p_goal"].shape), (64, 4))
            self.assertTrue(torch.isfinite(batch["z_next"]).all().item())


if __name__ == "__main__":
    unittest.main()
