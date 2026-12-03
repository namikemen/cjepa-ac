#!/usr/bin/env python3
"""Unit tests for Week 2 core modules: hungarian_gpu, latent_reward, and latent_buffer.

Runs 100% of pure-Python stdlib tests locally on macOS (without torch/numpy/scipy)
AND automatically exercises full PyTorch + CUDA fp16 + SciPy equivalence checks on Kaggle.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from ac.hungarian_gpu import (
    align_slots_to_reference,
    exact_hungarian_assignment,
    matched_slot_squared_distances,
    pairwise_slot_cost_matrix,
)
from ac.latent_buffer import FORBIDDEN_GT_KEYS, HERConfig, OfflineLatentReplayBuffer
from ac.latent_reward import (
    InteractionSensitiveLatentReward,
    LatentRewardConfig,
    compute_interaction_weights,
)

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

try:
    from scipy.optimize import linear_sum_assignment

    _HAS_SCIPY = True
except ImportError:
    linear_sum_assignment = None  # type: ignore[assignment]
    _HAS_SCIPY = False


def _shape(x) -> tuple[int, ...]:
    if _HAS_NUMPY and isinstance(x, np.ndarray):
        return tuple(int(d) for d in x.shape)
    dims = []
    cur = x
    while isinstance(cur, (list, tuple)):
        dims.append(len(cur))
        cur = cur[0] if cur else []
    return tuple(dims)


class TestWeek2LatentRewardAndBuffer(unittest.TestCase):
    def test_exact_hungarian_matches_bruteforce_and_reorders(self) -> None:
        rng = random.Random(42)
        for perm in itertools.permutations(range(4)):
            ref = [[rng.uniform(-2.0, 2.0) for _ in range(8)] for _ in range(4)]
            # slots[perm_idx] = ref[perm[perm_idx]]? Specifically slots[j] = ref[i] for perm[i] = j -> ref[i] matches slots[perm[i]]
            slots = [None] * 4
            for i, j in enumerate(perm):
                slots[j] = list(ref[i])
            cost = pairwise_slot_cost_matrix([ref], [slots], cost_type="mse")
            col_ind = exact_hungarian_assignment(cost)
            self.assertEqual(col_ind[0], list(perm))
            aligned = align_slots_to_reference([slots], [ref], cost_type="mse")[0]
            sq = matched_slot_squared_distances([ref], [slots], cost_type="mse")[0]
            for s_i in range(4):
                self.assertAlmostEqual(sq[s_i], 0.0, places=9)
                for a, b in zip(aligned[s_i], ref[s_i]):
                    self.assertAlmostEqual(a, b, places=9)

    def test_interaction_weights_normalization_and_modes(self) -> None:
        # Build synthetic multi-layer attention (2 layers, batch 2, T_total=4, P=6 -> L=24)
        bsz, t_total, n_total, n_vis, t_hist = 2, 4, 6, 4, 3
        seq_len = t_total * n_total
        rng = random.Random(7)

        def _make_attn_layer(scale_slot2: float) -> list[list[list[float]]]:
            layer = []
            for b in range(bsz):
                mat = [[0.01 for _ in range(seq_len)] for _ in range(seq_len)]
                # Emphasize slot 2 from future frame t=3 -> aux tokens in history frames
                q_row = t_hist * n_total + 2
                for tk in range(t_hist):
                    mat[q_row][tk * n_total + 4] += scale_slot2
                    mat[q_row][tk * n_total + 5] += scale_slot2 * 1.5
                # Also emphasize aux -> slot 2
                for tq in range(t_hist):
                    for aux in (4, 5):
                        for tk in range(t_hist + 1):
                            mat[tq * n_total + aux][tk * n_total + 2] += scale_slot2
                # Inject small random noise and normalize rows to sum to 1
                for r in range(seq_len):
                    for c in range(seq_len):
                        mat[r][c] += rng.uniform(0.0, 0.005)
                    row_s = sum(mat[r])
                    mat[r] = [v / row_s for v in mat[r]]
                layer.append(mat)
            return layer

        layers = [_make_attn_layer(0.2), _make_attn_layer(0.8)]
        for layer_mode in ("last", "last_2", "mean_all"):
            for aux_mode in ("action_proprio", "action_only", "proprio_only"):
                for direction in ("future_to_aux", "aux_to_visual", "both"):
                    for norm_mode in ("l1", "softmax"):
                        w = compute_interaction_weights(
                            layers,
                            total_frames=t_total,
                            num_total_slots=n_total,
                            num_visual_slots=n_vis,
                            history_frames=t_hist,
                            layer_mode=layer_mode,
                            aux_mode=aux_mode,
                            direction=direction,
                            norm_mode=norm_mode,
                            sharpness_power=1.5 if norm_mode == "l1" else 1.0,
                            temperature=0.5,
                        )
                        self.assertEqual(len(w), bsz)
                        for b in range(bsz):
                            self.assertEqual(len(w[b]), n_vis)
                            self.assertAlmostEqual(sum(w[b]), 1.0, places=6)
                            self.assertTrue(all(val >= 0.0 and math.isfinite(val) for val in w[b]))
                            # Emphasized slot 2 should strictly have highest weight
                            self.assertEqual(max(range(n_vis), key=lambda idx: w[b][idx]), 2)

        # Zero attention fallback must yield exact uniform 1/S
        zero_attn = [[[0.0 for _ in range(seq_len)] for _ in range(seq_len)] for _ in range(bsz)]
        w_zero = compute_interaction_weights(
            zero_attn, total_frames=t_total, num_total_slots=n_total, num_visual_slots=n_vis, history_frames=t_hist
        )
        for row in w_zero:
            for val in row:
                self.assertAlmostEqual(val, 0.25, places=7)

    def test_latent_reward_permutation_invariance_and_uniform_ablation(self) -> None:
        rng = random.Random(99)
        bsz, n_slots, dim = 4, 4, 16
        z_curr = [[[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(n_slots)] for _ in range(bsz)]
        z_next = [
            [[z_curr[b][s][d] + rng.uniform(-0.2, 0.2) for d in range(dim)] for s in range(n_slots)]
            for b in range(bsz)
        ]
        z_goal = [
            [[z_curr[b][s][d] + rng.uniform(-0.5, 0.5) for d in range(dim)] for s in range(n_slots)]
            for b in range(bsz)
        ]
        raw_w = [[0.1, 0.5, 0.3, 0.1], [0.4, 0.2, 0.2, 0.2], [0.05, 0.05, 0.8, 0.1], [0.25, 0.25, 0.25, 0.25]]

        r_is = InteractionSensitiveLatentReward(LatentRewardConfig(mode="is_dist"))
        base_out = r_is.compute_reward_from_weights(z_next=z_next, z_goal=z_goal, weights=raw_w, z_curr=z_curr)

        # Independently permute z_curr (together with w), z_next, and z_goal
        perm_curr = [2, 0, 3, 1]
        perm_next = [3, 1, 0, 2]
        perm_goal = [1, 3, 2, 0]

        z_curr_p = [[z_curr[b][i] for i in perm_curr] for b in range(bsz)]
        w_p = [[raw_w[b][i] for i in perm_curr] for b in range(bsz)]
        z_next_p = [[z_next[b][i] for i in perm_next] for b in range(bsz)]
        z_goal_p = [[z_goal[b][i] for i in perm_goal] for b in range(bsz)]

        perm_out = r_is.compute_reward_from_weights(z_next=z_next_p, z_goal=z_goal_p, weights=w_p, z_curr=z_curr_p)
        for r0, r1 in zip(base_out["reward"], perm_out["reward"]):
            self.assertAlmostEqual(r0, r1, places=6)

        # Uniform mode must ignore weights and equal negative mean of per-slot sq distances
        r_uni = InteractionSensitiveLatentReward(LatentRewardConfig(mode="uniform_dist"))
        uni_out = r_uni.compute_reward_from_weights(z_next=z_next, z_goal=z_goal, weights=raw_w, z_curr=z_curr)
        for b in range(bsz):
            for val in uni_out["weights"][b]:
                self.assertAlmostEqual(val, 0.25, places=7)
            expected_r = -sum(uni_out["per_slot_sq_dist"][b]) / float(n_slots)
            self.assertAlmostEqual(uni_out["reward"][b], expected_r, places=6)

        # Potential shaping: moving strictly closer to goal yields >0 reward, away yields <0
        r_pot = InteractionSensitiveLatentReward(LatentRewardConfig(mode="is_dist", potential_shaping=True, gamma=1.0))
        z_goal_1 = [[0.0] * 4 for _ in range(4)]
        z_far = [[2.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        z_near = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        w_1 = [0.4, 0.3, 0.2, 0.1]
        closer_res = r_pot.compute_reward_from_weights(z_next=[z_near], z_goal=[z_goal_1], weights=[w_1], z_curr=[z_far])
        away_res = r_pot.compute_reward_from_weights(z_next=[z_far], z_goal=[z_goal_1], weights=[w_1], z_curr=[z_near])
        self.assertGreater(closer_res["reward"][0], 0.0)
        self.assertLess(away_res["reward"][0], 0.0)

    def test_offline_latent_buffer_her_shapes_normalization_and_anti_leak(self) -> None:
        rng = random.Random(11)
        episodes = []
        for ep_i in range(4):
            ep_len = 60
            episodes.append(
                {
                    "slots": [
                        [[ep_i + 0.01 * t + 0.1 * s + 0.001 * d for d in range(8)] for s in range(4)]
                        for t in range(ep_len)
                    ],
                    "actions": [[rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)] for _ in range(ep_len)],
                    "proprios": [[float(t), float(t + 1), 0.5, -0.5] for t in range(ep_len)],
                }
            )

        # Anti-leakage guard: reject any ground-truth key
        for bad_key in ("state", "goal_state", "coverage_pct"):
            bad_ep = dict(episodes[0])
            bad_ep[bad_key] = [[0.0] * 7 for _ in range(60)]
            with self.assertRaises(ValueError):
                OfflineLatentReplayBuffer.from_episodes([bad_ep], HERConfig())

        # Check H=1, action_block=5 and H=3, action_block=1
        for h_frames, act_blk in ((1, 5), (3, 5), (3, 1)):
            cfg = HERConfig(
                history_frames=h_frames,
                action_block=act_blk,
                min_goal_offset=act_blk,
                max_goal_offset=25,
                future_goal_prob=1.0,
                final_goal_prob=0.0,
                random_goal_prob=0.0,
                normalize=True,
            )
            buf = OfflineLatentReplayBuffer.from_episodes(episodes, config=cfg)
            batch = buf.sample_batch(12, rng=random.Random(5))

            for bad_key in FORBIDDEN_GT_KEYS:
                self.assertNotIn(bad_key, batch)

            self.assertEqual(_shape(batch["z_hist"]), (12, h_frames, 4, 8))
            self.assertEqual(_shape(batch["z_t"]), (12, 4, 8))
            self.assertEqual(_shape(batch["p_hist"]), (12, h_frames, 4))
            self.assertEqual(_shape(batch["p_t"]), (12, 4))
            self.assertEqual(_shape(batch["a_hist"]), (12, h_frames, 2 * act_blk))
            self.assertEqual(_shape(batch["a_t"]), (12, 2 * act_blk))
            self.assertEqual(_shape(batch["z_next"]), (12, 4, 8))
            self.assertEqual(_shape(batch["p_next"]), (12, 4))
            self.assertEqual(_shape(batch["z_goal"]), (12, 4, 8))
            self.assertEqual(_shape(batch["p_goal"]), (12, 4))
            self.assertEqual(_shape(batch["done"]), (12,))
            self.assertEqual(_shape(batch["goal_offset"]), (12,))

            # When min_goal_offset == action_block, done == 1.0 iff goal_offset == action_block
            done_list = batch["done"].tolist() if hasattr(batch["done"], "tolist") else batch["done"]
            off_list = batch["goal_offset"].tolist() if hasattr(batch["goal_offset"], "tolist") else batch["goal_offset"]
            for d_val, off_val in zip(done_list, off_list):
                self.assertEqual(d_val, 1.0 if off_val <= act_blk else 0.0)

        # Verify custom norm stats applied cleanly
        fixed_stats = {
            "action_mean": [1.0, -1.0],
            "action_std": [2.0, 4.0],
            "proprio_mean": [0.0, 0.0, 0.5, -0.5],
            "proprio_std": [10.0, 10.0, 1.0, 1.0],
        }
        buf_fixed = OfflineLatentReplayBuffer.from_episodes(
            episodes,
            config=HERConfig(history_frames=1, action_block=1, normalize=True),
            norm_stats=fixed_stats,
        )
        b_fixed = buf_fixed.sample_batch(4, rng=random.Random(1))
        p_t0 = b_fixed["p_t"][0]
        self.assertAlmostEqual(float(p_t0[2]), 0.0, places=5)
        self.assertAlmostEqual(float(p_t0[3]), 0.0, places=5)

    @unittest.skipUnless(_HAS_TORCH and _HAS_SCIPY, "Requires PyTorch and SciPy")
    def test_torch_hungarian_matches_scipy_and_gradients_flow(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(2026)
        bsz, n_slots, dim = 64, 4, 128
        z_pred = torch.randn(bsz, n_slots, dim, generator=gen).to(device).requires_grad_(True)
        z_goal = torch.randn(bsz, n_slots, dim, generator=gen).to(device)

        # Upstream hungarian_cost checks mean MSE across (S, D)
        sq_dist = matched_slot_squared_distances(z_pred, z_goal, cost_type="mse", normalize_by_dim=True)
        gpu_costs = sq_dist.mean(dim=-1)  # (B,)

        pred_np = z_pred.detach().cpu().numpy()
        goal_np = z_goal.detach().cpu().numpy()
        scipy_costs = []
        for b in range(bsz):
            diff = pred_np[b][:, None, :] - goal_np[b][None, :, :]
            cmat = (diff ** 2).sum(axis=-1)
            _, col_ind = linear_sum_assignment(cmat)
            matched_goal = goal_np[b][col_ind]
            scipy_costs.append(float(((pred_np[b] - matched_goal) ** 2).mean()))

        max_diff = float((gpu_costs.detach().cpu() - torch.tensor(scipy_costs, dtype=torch.float32)).abs().max().item())
        self.assertLess(max_diff, 1e-4)

        loss = gpu_costs.sum()
        loss.backward()
        self.assertIsNotNone(z_pred.grad)
        self.assertTrue(torch.isfinite(z_pred.grad).all().item())
        self.assertGreater(float(z_pred.grad.abs().sum().item()), 0.0)

    @unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
    def test_torch_latent_reward_permutation_invariance_and_fp16(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        gen = torch.Generator(device="cpu").manual_seed(77)

        bsz, n_slots, dim = 32, 4, 128
        z_curr = torch.randn(bsz, n_slots, dim, generator=gen).to(device=device, dtype=dtype)
        z_next = z_curr + 0.15 * torch.randn(bsz, n_slots, dim, generator=gen).to(device=device, dtype=dtype)
        z_goal = torch.randn(bsz, n_slots, dim, generator=gen).to(device=device, dtype=dtype)
        weights = torch.softmax(torch.randn(bsz, n_slots, generator=gen), dim=-1).to(device=device, dtype=dtype)

        rew_fn = InteractionSensitiveLatentReward(LatentRewardConfig(mode="is_dist"))
        out0 = rew_fn.compute_reward_from_weights(z_next=z_next, z_goal=z_goal, weights=weights, z_curr=z_curr)
        self.assertTrue(torch.isfinite(out0["reward"]).all().item())
        self.assertTrue(torch.isfinite(out0["weights"]).all().item())

        p_curr = torch.tensor([3, 1, 0, 2], device=device)
        p_next = torch.tensor([1, 3, 2, 0], device=device)
        p_goal = torch.tensor([2, 0, 1, 3], device=device)

        out1 = rew_fn.compute_reward_from_weights(
            z_next=z_next[:, p_next],
            z_goal=z_goal[:, p_goal],
            weights=weights[:, p_curr],
            z_curr=z_curr[:, p_curr],
        )
        max_rew_diff = float((out0["reward"] - out1["reward"]).abs().max().item())
        self.assertLess(max_rew_diff, 1e-3 if dtype == torch.float16 else 1e-5)

    @unittest.skipUnless(_HAS_TORCH and _HAS_NUMPY, "Requires PyTorch and NumPy")
    def test_mmap_buffer_roundtrip_and_torch_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_dir = root / "train"
            split_dir.mkdir(parents=True)

            slots = np.random.randn(80, 4, 128).astype(np.float32)
            actions = np.random.randn(80, 2).astype(np.float32)
            proprios = np.random.randn(80, 4).astype(np.float32)
            np.save(split_dir / "slots.npy", slots)
            np.save(split_dir / "actions.npy", actions)
            np.save(split_dir / "proprios.npy", proprios)
            np.save(split_dir / "ep_starts.npy", np.array([0, 40], dtype=np.int64))
            np.save(split_dir / "ep_lengths.npy", np.array([40, 40], dtype=np.int64))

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
                config=HERConfig(history_frames=3, action_block=5),
                mmap=True,
            )
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            batch = buf.sample_batch(16, rng=123, as_torch=True, device=device)
            self.assertEqual(tuple(batch["z_hist"].shape), (16, 3, 4, 128))
            self.assertEqual(tuple(batch["a_t"].shape), (16, 10))
            self.assertEqual(batch["z_next"].device.type, device.type)


if __name__ == "__main__":
    unittest.main()
