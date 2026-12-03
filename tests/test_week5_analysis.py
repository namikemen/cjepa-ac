#!/usr/bin/env python3
"""Pure-Python stdlib unit and integration tests for analysis/week5_analysis.py."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from analysis.week5_analysis import (
    METHOD_ORDER,
    classify_failure_episode,
    compute_failure_taxonomy,
    exact_mcnemar_test,
    paired_bootstrap_diff_test,
    probability_of_improvement,
    run_week5_analysis,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestWeek5Analysis(unittest.TestCase):
    def test_exact_mcnemar_test_analytical_cases(self) -> None:
        # Zero discordant pairs -> p = 1.0
        res_zero = exact_mcnemar_test([1, 0, 1, 0], [1, 0, 1, 0])
        self.assertEqual(res_zero["discordant"], 0)
        self.assertAlmostEqual(res_zero["p_value"], 1.0, places=9)

        # Symmetric discordant (3 vs 3) -> p = 1.0
        res_tie = exact_mcnemar_test([1, 1, 1, 0, 0, 0, 1], [0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(res_tie["only_a"], 3)
        self.assertEqual(res_tie["only_b"], 3)
        self.assertAlmostEqual(res_tie["p_value"], 1.0, places=9)

        # Known analytical: only_a=5, only_b=0 -> 2 * 0.5^5 = 0.0625
        res_5_0 = exact_mcnemar_test([1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0])
        self.assertEqual(res_5_0["only_a"], 5)
        self.assertEqual(res_5_0["only_b"], 0)
        self.assertAlmostEqual(res_5_0["p_value"], 2.0 * (0.5**5), places=9)

        # Strongly skewed (54 vs 14, matching H=3 vs H=0 scale) -> p < 1e-5
        a = [1] * 54 + [0] * 14 + [1] * 10
        b = [0] * 54 + [1] * 14 + [1] * 10
        res_skew = exact_mcnemar_test(a, b)
        self.assertLess(res_skew["p_value"], 1e-5)

    def test_probability_of_improvement_bounds_identity_and_direction(self) -> None:
        x = [[10.0, 20.0, 30.0], [12.0, 22.0, 32.0], [14.0, 24.0, 34.0]]
        y_same = [[10.0, 20.0, 30.0], [12.0, 22.0, 32.0], [14.0, 24.0, 34.0]]
        y_low = [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [1.5, 2.5, 3.5]]

        res_id = probability_of_improvement(x, y_same, higher_is_better=True, n_boot=300, rng_seed=7)
        self.assertAlmostEqual(res_id["prob"], 0.5, places=6)
        self.assertGreaterEqual(res_id["ci95"][0], 0.0)
        self.assertLessEqual(res_id["ci95"][1], 1.0)

        res_dom = probability_of_improvement(x, y_low, higher_is_better=True, n_boot=300, rng_seed=7)
        self.assertAlmostEqual(res_dom["prob"], 1.0, places=6)
        self.assertAlmostEqual(res_dom["ci95"][0], 1.0, places=6)

        res_flip = probability_of_improvement(x, y_low, higher_is_better=False, n_boot=300, rng_seed=7)
        self.assertAlmostEqual(res_flip["prob"], 0.0, places=6)

    def test_paired_bootstrap_diff_test_determinism_and_ci(self) -> None:
        diffs_2d = [
            [2.0, 4.0, 6.0, 8.0],
            [3.0, 5.0, 7.0, 9.0],
            [1.0, 3.0, 5.0, 7.0],
            [2.5, 4.5, 6.5, 8.5],
            [1.5, 3.5, 5.5, 7.5],
        ]
        r1 = paired_bootstrap_diff_test(diffs_2d, n_boot=1000, rng_seed=123)
        r2 = paired_bootstrap_diff_test(diffs_2d, n_boot=1000, rng_seed=123)
        self.assertEqual(r1, r2)
        self.assertGreater(r1["mean_diff"], 0.0)
        self.assertLessEqual(r1["ci95"][0], r1["mean_diff"])
        self.assertLessEqual(r1["mean_diff"], r1["ci95"][1])
        self.assertLess(r1["p_value"], 0.01)

        # Also works on 1D seed-level scalar diffs
        r1d = paired_bootstrap_diff_test([2.0, 3.0, 4.0, 5.0, 6.0], n_boot=1000, rng_seed=123)
        self.assertAlmostEqual(r1d["mean_diff"], 4.0, places=6)

    def test_failure_taxonomy_mutual_exclusivity_and_partition(self) -> None:
        self.assertIsNone(classify_failure_episode(success=1, max_cov=90.0, final_cov=85.0, env_return=-3000.0))
        self.assertEqual(
            classify_failure_episode(success=0, max_cov=85.0, final_cov=20.0, env_return=-30000.0),
            "catastrophic_drift",
        )
        self.assertEqual(
            classify_failure_episode(success=0, max_cov=80.0, final_cov=70.0, env_return=-8000.0),
            "near_miss_overshoot",
        )
        self.assertEqual(
            classify_failure_episode(success=0, max_cov=65.0, final_cov=40.0, env_return=-8000.0),
            "near_miss_overshoot",  # overshoot = 25 >= 15
        )
        self.assertEqual(
            classify_failure_episode(success=0, max_cov=60.0, final_cov=55.0, env_return=-8000.0),
            "partial_progress",
        )
        self.assertEqual(
            classify_failure_episode(success=0, max_cov=35.0, final_cov=30.0, env_return=-8000.0),
            "stalled_low_cov",
        )

        synthetic_payload = {
            "episode_successes": [1, 0, 0, 0, 0],
            "coverage_pct": {
                "max_per_episode": [92.0, 82.0, 80.0, 60.0, 35.0],
                "final_per_episode": [90.0, 20.0, 72.0, 56.0, 32.0],
            },
            "returned_reward_history": {
                "env_return_per_episode": [-3000.0, -25000.0, -7000.0, -6000.0, -9000.0],
            },
        }
        tax = compute_failure_taxonomy([synthetic_payload])
        self.assertEqual(tax["total_episodes"], 5)
        self.assertEqual(tax["total_failed"], 4)
        self.assertEqual(sum(tax["counts"].values()), 4)
        self.assertEqual(tax["counts"]["catastrophic_drift"], 1)
        self.assertEqual(tax["counts"]["near_miss_overshoot"], 1)
        self.assertEqual(tax["counts"]["partial_progress"], 1)
        self.assertEqual(tax["counts"]["stalled_low_cov"], 1)

    def test_end_to_end_real_week1_to_week4_analysis(self) -> None:
        results_root = PROJECT_ROOT / "results"
        if not (results_root / "week4" / "cjepa_ac_pusht_uniform_offline_s2.json").is_file():
            self.skipTest("Week 1-4 results JSONs not present in workspace.")

        stats, candidates = run_week5_analysis(results_root=results_root, n_boot=500, rng_seed=42)
        self.assertTrue(stats["integrity"]["paired_exact_all_methods"])
        self.assertTrue(stats["integrity"]["all_numbers_finite"])
        self.assertEqual(tuple(stats["method_order"]), METHOD_ORDER)
        for m in METHOD_ORDER:
            self.assertIn(m, stats["methods"])
            s = stats["methods"][m]["summary"]
            self.assertGreater(s["num_seeds"], 0)
            self.assertTrue(math.isfinite(s["metrics"]["success_rate"]["mean"]))

        self.assertEqual(stats["three_way_venn_250eps"]["total_episodes"], 250)
        self.assertEqual(len(candidates["candidates"]), 5)
        self.assertEqual(len(candidates["temporal_ws_episodes"]), 3)
        self.assertEqual(len(candidates["compare_rollouts_episodes"]), 4)


if __name__ == "__main__":
    unittest.main()
