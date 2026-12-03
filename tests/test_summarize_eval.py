#!/usr/bin/env python3
"""Pure-Python stdlib unit tests for analysis/summarize_eval.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from analysis.summarize_eval import (
    compute_iqm,
    format_markdown_report,
    seed_bootstrap_ci,
    stratified_bootstrap_ci,
    summarize_eval_files,
)


def _make_synthetic_eval_payload(seed: int) -> dict:
    base = float(seed)
    ep_succ = [1, 1, 1, 0] if seed % 2 == 0 else [1, 1, 0, 1]
    cov_final = [70.0 + base, 75.0 + base, 80.0 + base, 45.0 + base]
    cov_max = [82.0 + base, 85.0 + base, 88.0 + base, 60.0 + base]
    steps = [20, 22, 24, None]
    env_rets = [-6000.0 - 100.0 * base, -6200.0, -5800.0, -7000.0]

    return {
        "metadata": {
            "run_name": f"cjepa_cem_pusht_l2_s{seed}",
            "method": "cem",
            "policy": "pusht_videosaur_1_epoch_30",
            "reward_tag": "l2",
            "seed": seed,
            "available_video_episodes": 49,
            "device": "cuda",
        },
        "num_episodes": 4,
        "eval_budget": 50,
        "goal_offset_steps": 25,
        "episodes_idx": [seed, seed + 1, seed + 2, seed + 3],
        "start_steps": [10, 12, 14, 16],
        "success_rate": 75.0,
        "episode_successes": ep_succ,
        "coverage_pct": {
            "final_mean": sum(cov_final) / len(cov_final),
            "final_std": 10.0,
            "max_mean": sum(cov_max) / len(cov_max),
            "max_std": 10.0,
            "final_per_episode": cov_final,
            "max_per_episode": cov_max,
        },
        "steps_to_success": {
            "mean_solved": 22.0,
            "median_solved": 22.0,
            "mean_all_capped": (20 + 22 + 24 + 50) / 4.0,
            "num_solved": 3,
            "per_episode": steps,
        },
        "inference_time_ms": {
            "per_env_step_ms": 950.0 + base,
            "per_batch_step_ms": 3800.0 + 4.0 * base,
            "per_decision_ms_mean": 95000.0 + 100.0 * base,
            "per_decision_ms_std": 500.0,
            "num_decisions": 2,
            "num_steps": 50,
            "total_policy_time_sec": 190.0 + base,
            "total_eval_wall_time_sec": 200.0 + base,
        },
        "returned_reward_history": {
            "env_reward_mean_curve": [-130.0] * 50,
            "coverage_pct_mean_curve": [60.0] * 50,
            "env_return_mean": sum(env_rets) / len(env_rets),
            "env_return_std": 400.0,
            "env_return_per_episode": env_rets,
        },
    }


class TestSummarizeEval(unittest.TestCase):
    def test_compute_iqm_known_arrays(self) -> None:
        # Length 5: k = int(0.25 * 5) = 1 -> trims 1 from each end -> middle 3 values [2, 3, 4]
        self.assertAlmostEqual(compute_iqm([100.0, 2.0, 3.0, 4.0, -50.0]), 3.0, places=6)
        # Length 8: k = int(0.25 * 8) = 2 -> trims 2 from each end -> middle 4 values [3, 4, 5, 6]
        self.assertAlmostEqual(compute_iqm([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 1000.0]), 4.5, places=6)

    def test_stratified_and_seed_bootstrap_ci_determinism_and_ordering(self) -> None:
        matrix = [
            [10.0, 20.0, 30.0, 40.0],
            [15.0, 25.0, 35.0, 45.0],
            [12.0, 22.0, 32.0, 42.0],
            [14.0, 24.0, 34.0, 44.0],
            [11.0, 21.0, 31.0, 41.0],
        ]
        res1 = stratified_bootstrap_ci(matrix, compute_iqm, n_boot=1000, rng_seed=123)
        res2 = stratified_bootstrap_ci(matrix, compute_iqm, n_boot=1000, rng_seed=123)
        self.assertEqual(res1, res2)
        pt, lo, hi = res1
        self.assertLessEqual(lo, pt)
        self.assertLessEqual(pt, hi)

        seed_pt, seed_lo, seed_hi = seed_bootstrap_ci([72.0, 74.0, 76.0, 78.0, 80.0], compute_iqm, n_boot=1000, rng_seed=123)
        self.assertLessEqual(seed_lo, seed_pt)
        self.assertLessEqual(seed_pt, seed_hi)

    def test_summarize_eval_files_and_markdown_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            paths: list[Path] = []
            for s in range(5):
                p = tmp / f"cjepa_cem_pusht_l2_s{s}.json"
                p.write_text(json.dumps(_make_synthetic_eval_payload(s)), encoding="utf-8")
                paths.append(p)

            summary = summarize_eval_files(paths, n_boot=500, rng_seed=7)
            self.assertEqual(summary["num_seeds"], 5)
            self.assertEqual(summary["total_episodes"], 20)
            self.assertEqual(summary["total_solved"], 15)
            self.assertEqual(summary["available_video_episodes"], [49])
            self.assertEqual(len(summary["per_seed"]), 5)
            self.assertEqual([r["seed"] for r in summary["per_seed"]], [0, 1, 2, 3, 4])

            metrics = summary["metrics"]
            for req_key in (
                "success_rate",
                "coverage_final_pct",
                "coverage_max_pct",
                "steps_to_success_solved",
                "steps_to_success_capped",
                "inference_per_env_step_ms",
                "inference_per_decision_ms",
                "env_return_mean",
                "wall_time_sec",
            ):
                self.assertIn(req_key, metrics)
                self.assertIsNotNone(metrics[req_key])

            self.assertAlmostEqual(metrics["success_rate"]["mean"], 75.0, places=6)
            self.assertAlmostEqual(metrics["coverage_final_pct"]["mean"], 69.5, places=6)

            self.assertIsNone(metrics.get("latent_return_mean"))

            md = format_markdown_report(summary, title="Synthetic PushT Summary")
            self.assertIn("# Synthetic PushT Summary", md)
            self.assertIn("## (a) Per-Seed Results", md)
            self.assertIn("## (b) Aggregate Summary", md)
            self.assertIn("Success Rate (%)", md)
            self.assertIn("75.00%", md)
            self.assertNotIn("Latent Return", md)

    def test_summarize_eval_files_with_latent_return(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            paths: list[Path] = []
            for s in range(3):
                payload = _make_synthetic_eval_payload(s)
                payload["metadata"]["method"] = "ac"
                payload["metadata"]["reward_tag"] = "isdist"
                payload["metadata"]["run_name"] = f"cjepa_ac_pusht_isdist_s{s}"
                lat_eps = [-150.0 - s, -140.0 - s, -145.0 - s, -165.0 - s]
                payload["returned_reward_history"]["latent_return_mean"] = sum(lat_eps) / len(lat_eps)
                payload["returned_reward_history"]["latent_return_per_episode"] = lat_eps
                p = tmp / f"cjepa_ac_pusht_isdist_s{s}.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                paths.append(p)

            summary = summarize_eval_files(paths, n_boot=300, rng_seed=11)
            lat_summary = summary["metrics"]["latent_return_mean"]
            self.assertIsNotNone(lat_summary)
            self.assertAlmostEqual(lat_summary["mean"], -151.0, places=6)
            self.assertIn("episode_iqm", lat_summary)
            self.assertIn("episode_iqm_ci95", lat_summary)

            md = format_markdown_report(summary, title="Synthetic AC Summary")
            self.assertIn("Latent Return", md)


if __name__ == "__main__":
    unittest.main()
