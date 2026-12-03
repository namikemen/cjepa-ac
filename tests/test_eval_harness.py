#!/usr/bin/env python3
"""Pure-Python stdlib unit tests for Week 1 evaluation harness & checkpoint audit."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

from diagnostics.audit_cjepa_ckpt import (
    extract_interaction_weights_from_attention,
    patch_unpickled_hf_configs,
)
from diagnostics.eval_harness import (
    TimedPolicyWrapper,
    compute_polygon_union_coverage_pct,
    compute_pusht_coverage_pct,
    evaluate_pusht_unified,
    save_eval_results,
    transform_polygon_2d,
)


class _DummyTensor:
    """Minimal pure-Python container mimicking array/tensor shape & indexing."""

    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        dims = []
        cur = self.data
        while isinstance(cur, list):
            dims.append(len(cur))
            cur = cur[0] if cur else []
        return tuple(dims)

    def __getitem__(self, idx):
        return self.data[idx]


class _MockPolyShape:
    def __init__(self, local_vertices):
        self._verts = local_vertices

    def get_vertices(self):
        return list(self._verts)


class _MockBlock:
    def __init__(self, position=(200.0, 200.0), angle=0.0, shapes=None):
        self.position = position
        self.angle = angle
        self.shapes = shapes or []

    def local_to_world(self, v):
        c = math.cos(self.angle)
        s = math.sin(self.angle)
        x = self.position[0] + c * v[0] - s * v[1]
        y = self.position[1] + s * v[0] + c * v[1]
        return (x, y)


class _MockSubEnv:
    def __init__(self, ep_solve_step=None):
        self.ep_solve_step = ep_solve_step
        self.step_count = 0
        self.cur_state = [100.0, 100.0, 200.0, 200.0, 0.0, 0.0, 0.0]
        self.goal_state = [100.0, 100.0, 200.0, 200.0, 0.0, 0.0, 0.0]
        # 20x20 square centered at block origin
        sq = _MockPolyShape([(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)])
        self.block = _MockBlock(position=(200.0, 200.0), angle=0.0, shapes=[sq])
        self.unwrapped = self

    def _set_state(self, state):
        self.cur_state = list(state)
        self.block.position = (float(state[2]), float(state[3]))
        self.block.angle = float(state[4])
        # Encode target solve step in state[5] for deterministic mock testing
        self.ep_solve_step = int(state[5]) if state[5] > 0 else None
        self.step_count = 0

    def _set_goal_state(self, goal_state):
        self.goal_state = list(goal_state)


class _MockVectorEnvs:
    def __init__(self, num_envs):
        self.num_envs = num_envs
        self.envs = [_MockSubEnv() for _ in range(num_envs)]
        self._autoreset_envs = [0] * num_envs
        self.unwrapped = self


class _MockWorld:
    def __init__(self, num_envs=4):
        self.num_envs = num_envs
        self.envs = _MockVectorEnvs(num_envs)
        self.policy = None
        self.infos = {}
        self.rewards = [0.0] * num_envs
        self.terminateds = [False] * num_envs
        self.truncateds = [False] * num_envs
        self.step_idx = 0

    def set_policy(self, policy):
        self.policy = policy
        self.policy.set_env(self.envs)

    def reset(self, seed=None, options=None):
        self.step_idx = 0
        self.terminateds = [False] * self.num_envs
        self.truncateds = [False] * self.num_envs
        self.rewards = [0.0] * self.num_envs
        self.infos = {
            "pixels": _DummyTensor([[[[0.0] * 2] * 2] for _ in range(self.num_envs)]),
            "goal": _DummyTensor([[[[0.0] * 2] * 2] for _ in range(self.num_envs)]),
            "state": _DummyTensor([[[0.0] * 7] for _ in range(self.num_envs)]),
            "goal_state": _DummyTensor([[[0.0] * 7] for _ in range(self.num_envs)]),
        }
        return None, self.infos

    def step(self):
        _ = self.policy.get_action(self.infos)
        self.step_idx += 1
        for i, env in enumerate(self.envs.envs):
            env.step_count += 1
            solved_now = env.ep_solve_step is not None and env.step_count >= env.ep_solve_step
            self.terminateds[i] = solved_now
            if solved_now:
                # Move block onto goal pose for 100% coverage
                env.block.position = (float(env.goal_state[2]), float(env.goal_state[3]))
                env.block.angle = float(env.goal_state[4])
                self.rewards[i] = 1.0
            else:
                # Offset block by 10 px -> 50% overlap on 20x20 square
                env.block.position = (float(env.goal_state[2]) + 10.0, float(env.goal_state[3]))
                env.block.angle = float(env.goal_state[4])
                self.rewards[i] = -10.0


class _MockDataset:
    def __init__(self, solve_steps_by_ep):
        self.solve_steps_by_ep = solve_steps_by_ep
        self.dataset = SimpleNamespace(column_names=["pixels", "state", "seed"])

    def load_chunk(self, episodes_idx, start_steps, end_steps):
        chunk = []
        for ep_id, st, en in zip(episodes_idx, start_steps, end_steps):
            solve_step = self.solve_steps_by_ep[int(ep_id)]
            # state[5] carries deterministic mock solve step; goal block at (200, 200, 0)
            init_state = [100.0, 100.0, 210.0, 200.0, 0.0, float(solve_step), float(ep_id)]
            goal_state = [100.0, 100.0, 200.0, 200.0, 0.0, float(solve_step), float(ep_id)]
            chunk.append(
                {
                    "pixels": [[[0.0] * 2, [0.0] * 2], [[1.0] * 2, [1.0] * 2]],
                    "state": [init_state, goal_state],
                    "seed": [1000 + int(ep_id), 1000 + int(ep_id)],
                }
            )
        return chunk


class _MockChunkedPolicy:
    def __init__(self, action_block=3):
        self.action_block = action_block
        self.env = None
        self._action_buffer = None
        self._next_init = "stale_warm_start"
        self.solver = SimpleNamespace(
            model=SimpleNamespace(_init_cached_info={"id": 1}, _goal_cached_info={"id": 1})
        )
        self.decisions = 0

    def set_env(self, env):
        self.env = env
        self._action_buffer = deque(maxlen=self.action_block)

    def get_action(self, info_dict):
        if len(self._action_buffer) == 0:
            self.decisions += 1
            time.sleep(0.001)
            for k in range(self.action_block):
                self._action_buffer.append([[0.0, 0.0] for _ in range(self.env.num_envs)])
        return self._action_buffer.popleft()


class TestEvalHarness(unittest.TestCase):
    def test_polygon_coverage_exact_and_transformed(self):
        sq_cur = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        # 1. Identical -> 100%
        self.assertAlmostEqual(
            compute_polygon_union_coverage_pct([sq_cur], [sq_cur]), 100.0, places=5
        )
        # 2. +2*pi rotation -> 100%
        sq_rot_2pi = transform_polygon_2d(sq_cur, (5.0, 5.0), 0.0, (5.0, 5.0), 2.0 * math.pi)
        self.assertAlmostEqual(
            compute_polygon_union_coverage_pct([sq_cur], [sq_rot_2pi]), 100.0, places=5
        )
        # 3. Disjoint -> 0%
        sq_far = transform_polygon_2d(sq_cur, (5.0, 5.0), 0.0, (50.0, 50.0), 0.0)
        self.assertAlmostEqual(
            compute_polygon_union_coverage_pct([sq_cur], [sq_far]), 0.0, places=5
        )
        # 4. Shifted by 5 along x -> 50%
        sq_half = transform_polygon_2d(sq_cur, (5.0, 5.0), 0.0, (10.0, 5.0), 0.0)
        self.assertAlmostEqual(
            compute_polygon_union_coverage_pct([sq_cur], [sq_half]), 50.0, places=5
        )
        # 5. Composite T-shape (2 parts) exact overlap & rotated check via compute_pusht_coverage_pct
        bar = _MockPolyShape([(-20.0, 0.0), (20.0, 0.0), (20.0, 10.0), (-20.0, 10.0)])
        stem = _MockPolyShape([(-5.0, 10.0), (5.0, 10.0), (5.0, 30.0), (-5.0, 30.0)])
        env = SimpleNamespace(
            block=_MockBlock(position=(100.0, 100.0), angle=0.4, shapes=[bar, stem]),
            goal_state=[0.0, 0.0, 100.0, 100.0, 0.4, 0.0, 0.0],
        )
        self.assertAlmostEqual(compute_pusht_coverage_pct(env), 100.0, places=5)

        # Shift crossbar + stem slightly -> partial coverage in (0, 100)
        env_shifted = SimpleNamespace(
            block=_MockBlock(position=(100.0, 100.0), angle=0.4, shapes=[bar, stem]),
            goal_state=[0.0, 0.0, 110.0, 100.0, 0.4, 0.0, 0.0],
        )
        cov_t = compute_pusht_coverage_pct(env_shifted)
        self.assertGreater(cov_t, 20.0)
        self.assertLess(cov_t, 80.0)

    def test_timed_policy_wrapper_and_reset(self):
        base_policy = _MockChunkedPolicy(action_block=3)
        wrapped = TimedPolicyWrapper(base_policy)
        wrapped.set_env(SimpleNamespace(num_envs=4))

        for _ in range(9):
            wrapped.get_action({})

        summary = wrapped.get_timing_summary()
        self.assertEqual(summary["num_steps"], 9)
        self.assertEqual(summary["num_decisions"], 3)
        self.assertGreater(summary["per_decision_ms_mean"], 0.0)
        self.assertAlmostEqual(
            summary["per_env_step_ms"], summary["per_batch_step_ms"] / 4.0, places=6
        )

        # Populate warm-start & caches, then verify reset_policy_state clears all of them
        base_policy._next_init = "cached"
        base_policy.solver.model._init_cached_info = {"a": 1}
        base_policy.solver.model._goal_cached_info = {"b": 2}
        wrapped.reset_policy_state()
        self.assertEqual(len(base_policy._action_buffer), 0)
        self.assertIsNone(base_policy._next_init)
        self.assertFalse(hasattr(base_policy.solver.model, "_init_cached_info"))
        self.assertFalse(hasattr(base_policy.solver.model, "_goal_cached_info"))

    def test_evaluate_pusht_unified_non_divisible_batches_and_serialization(self):
        # 10 episodes with num_envs=4 -> batches of 4, 4, and 2 (+2 padded ignored)
        # Solve steps: ep 0..6 solve at steps [1, 2, 3, 4, 5, 6, 7], ep 7..9 unsolved (0)
        solve_map = {
            0: 1,
            1: 2,
            2: 3,
            3: 4,
            4: 5,
            5: 6,
            6: 7,
            7: 0,
            8: 0,
            9: 0,
        }
        world = _MockWorld(num_envs=4)
        policy = TimedPolicyWrapper(_MockChunkedPolicy(action_block=2))
        world.set_policy(policy)
        dataset = _MockDataset(solve_map)

        def mock_latent_reward(pre_infos, post_infos, step_t, env_idx):
            return -0.5 * float(step_t + 1)

        results = evaluate_pusht_unified(
            world=world,
            dataset=dataset,
            episodes_idx=list(range(10)),
            start_steps=[0] * 10,
            goal_offset_steps=5,
            eval_budget=8,
            latent_reward_fn=mock_latent_reward,
            metadata={"run_name": "test_run", "method": "cem", "policy": "mock", "reward_tag": "l2", "seed": 0},
        )

        self.assertEqual(results["num_episodes"], 10)
        self.assertEqual(results["episodes_idx"], list(range(10)))
        self.assertAlmostEqual(results["success_rate"], 70.0, places=5)
        self.assertEqual(results["steps_to_success"]["num_solved"], 7)
        self.assertEqual(
            results["steps_to_success"]["per_episode"],
            [1, 2, 3, 4, 5, 6, 7, None, None, None],
        )
        self.assertAlmostEqual(results["steps_to_success"]["mean_solved"], 4.0, places=5)
        self.assertAlmostEqual(results["steps_to_success"]["median_solved"], 4.0, places=5)
        self.assertAlmostEqual(results["coverage_pct"]["final_mean"], 85.0, places=5)
        self.assertIn("latent_reward_mean_curve", results["returned_reward_history"])
        self.assertEqual(len(results["returned_reward_history"]["env_reward_mean_curve"]), 8)
        self.assertGreater(results["inference_time_ms"]["num_decisions"], 0)

        # Must serialize cleanly to JSON and CSV
        dumped = json.dumps(results)
        self.assertTrue(len(dumped) > 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "res.json"
            csv_path = Path(tmpdir) / "summary.csv"
            save_eval_results(results, json_path, csv_path)
            self.assertTrue(json_path.exists())
            self.assertTrue(csv_path.exists())
            with csv_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_name"], "test_run")
            self.assertEqual(int(rows[0]["num_episodes"]), 10)

    def test_extract_interaction_weights_from_attention(self):
        # B=2, T_hist=2, T_pred=1 -> T_total=3; S=4 visual + 2 aux -> P=6; L=18
        total_frames = 3
        history_frames = 2
        num_total_slots = 6
        num_visual_slots = 4
        seq_len = total_frames * num_total_slots

        attn = [[[0.0 for _ in range(seq_len)] for _ in range(seq_len)] for _ in range(2)]
        for b in range(2):
            for s in range(num_visual_slots):
                q_idx = history_frames * num_total_slots + s
                weight = 0.8 if s == 2 else 0.05
                for t_k in range(history_frames):
                    action_k = t_k * num_total_slots + (num_total_slots - 1)
                    proprio_k = t_k * num_total_slots + (num_total_slots - 2)
                    attn[b][q_idx][action_k] = weight
                    attn[b][q_idx][proprio_k] = 0.1 * weight

        ws = extract_interaction_weights_from_attention(
            attn,
            total_frames=total_frames,
            num_total_slots=num_total_slots,
            num_visual_slots=num_visual_slots,
            history_frames=history_frames,
        )
        self.assertEqual(len(ws), 2)
        for row in ws:
            self.assertEqual(len(row), 4)
            self.assertAlmostEqual(sum(row), 1.0, places=6)
            self.assertEqual(max(range(4), key=lambda idx: row[idx]), 2)

        # Zero attention -> uniform fallback
        zero_attn = [[[0.0 for _ in range(seq_len)] for _ in range(seq_len)]]
        ws_zero = extract_interaction_weights_from_attention(
            zero_attn,
            total_frames=total_frames,
            num_total_slots=num_total_slots,
            num_visual_slots=num_visual_slots,
            history_frames=history_frames,
        )
        self.assertEqual(ws_zero[0], [0.25, 0.25, 0.25, 0.25])

    def test_patch_unpickled_hf_configs(self):
        class _FakeDinov2Config:
            __module__ = "transformers.models.dinov2.configuration_dinov2"

            def __init__(self):
                self.hidden_size = 768
                self.output_attentions = False
                self.output_hidden_states = False
                self.return_dict = True

        # Simulate unpickling bypassing __init__, keeping checkpoint hidden_size & private flag
        cfg = _FakeDinov2Config.__new__(_FakeDinov2Config)
        cfg.hidden_size = 384
        cfg._output_attentions = False

        class _FakeModule:
            def __init__(self, config):
                self.config = config

            def modules(self):
                return [self, SimpleNamespace(config=self.config)]

        model = _FakeModule(cfg)
        patched = patch_unpickled_hf_configs(model)
        self.assertEqual(patched, 1)
        self.assertEqual(cfg.hidden_size, 384)
        self.assertIs(cfg.output_attentions, False)
        self.assertIs(cfg.return_dict, True)
        self.assertEqual(patch_unpickled_hf_configs(model), 0)

    def test_patch_unpickled_hf_model_rebuild(self):
        class _FakeDinov2Config:
            __module__ = "transformers.models.dinov2.configuration_dinov2"

            def __init__(self, hidden_size=768, **kwargs):
                self.hidden_size = hidden_size
                self.output_attentions = kwargs.get("output_attentions", False)
                self.output_hidden_states = kwargs.get("output_hidden_states", False)
                self.return_dict = kwargs.get("return_dict", True)

        class _FakeDinov2Model:
            __module__ = "transformers.models.dinov2.modeling_dinov2"
            base_model_prefix = "dinov2"

            def __init__(self, config):
                self.config = config
                self.training = True
                self.weight = [0.0, 0.0]
                self.dropout = "restored_dropout"

            def state_dict(self):
                return {"weight": list(self.weight)}

            def load_state_dict(self, sd, strict=True):
                self.weight = list(sd["weight"])

            def named_children(self):
                return []

            def modules(self):
                return [self]

            def parameters(self):
                return []

            def named_parameters(self):
                return []

            def train(self, mode=True):
                self.training = mode
                return self

        class _FakeFrameEncoder:
            def __init__(self, backbone):
                self.backbone = backbone

            def named_children(self):
                return [("backbone", self.backbone)]

            def modules(self):
                return [self] + self.backbone.modules()

        # Simulate unpickled model missing .dropout and config.output_attentions
        old_cfg = _FakeDinov2Config.__new__(_FakeDinov2Config)
        old_cfg.hidden_size = 384
        old_cfg._output_attentions = False

        old_backbone = _FakeDinov2Model.__new__(_FakeDinov2Model)
        old_backbone.config = old_cfg
        old_backbone.training = False
        old_backbone.weight = [1.25, -2.5]

        wrapper = _FakeFrameEncoder(old_backbone)
        self.assertFalse(hasattr(wrapper.backbone, "dropout"))

        patched = patch_unpickled_hf_configs(wrapper)
        self.assertGreaterEqual(patched, 1)
        self.assertIsNot(wrapper.backbone, old_backbone)
        self.assertEqual(wrapper.backbone.dropout, "restored_dropout")
        self.assertEqual(wrapper.backbone.weight, [1.25, -2.5])
        self.assertEqual(wrapper.backbone.config.hidden_size, 384)
        self.assertIs(wrapper.backbone.training, False)
        self.assertEqual(patch_unpickled_hf_configs(wrapper), 0)


if __name__ == "__main__":
    unittest.main()
