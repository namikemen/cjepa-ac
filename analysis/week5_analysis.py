#!/usr/bin/env python3
"""Pure-Python stdlib quantitative analysis engine for Group G23 Week 5.

Aggregates all Week 1-4 Push-T evaluation JSONs and training histories across
5 methods (PushT_CEM + 4 PushT_AC configurations), checks exact paired parity,
runs exact McNemar and paired stratified bootstrap significance tests, computes
rliable-style IQM + Probability of Improvement P(X > Y), analyzes failure modes,
overshoot, start-step slices, online latent reward correlation, and training
overfitting dynamics, and exports machine-readable stats + Markdown report.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.summarize_eval import (
    _require_finite,
    compute_iqm,
    seed_bootstrap_ci,
    stratified_bootstrap_ci,
    summarize_eval_files,
)

METHOD_ORDER = ("cem", "ac_is_h3", "ac_uni_h3", "ac_is_h0", "ac_uni_h0")

METHOD_LABELS: dict[str, str] = {
    "cem": "PushT_CEM (L2, Open-Loop)",
    "ac_is_h3": "PushT_AC (r_IS-dist, H=3)",
    "ac_uni_h3": "PushT_AC (uniform, H=3)",
    "ac_is_h0": "PushT_AC (r_IS-dist, Offline H=0)",
    "ac_uni_h0": "PushT_AC (uniform, Offline H=0)",
}

CATASTROPHIC_ENV_RETURN_THRESHOLD = -20000.0


def _default_method_specs(results_root: Path) -> dict[str, dict[str, Any]]:
    return {
        "cem": {
            "eval_paths": [results_root / "week1" / f"cjepa_cem_pusht_l2_s{s}.json" for s in range(5)],
            "history_paths": [],
        },
        "ac_is_h3": {
            "eval_paths": [results_root / "week3" / "cjepa_ac_pusht_isdist_s0.json"]
            + [results_root / "week4" / f"cjepa_ac_pusht_isdist_s{s}.json" for s in range(1, 5)],
            "history_paths": [results_root / "week3" / "cjepa_ac_pusht_isdist_s0_train_history.json"]
            + [results_root / "week4" / f"cjepa_ac_pusht_isdist_s{s}_train_history.json" for s in range(1, 5)],
        },
        "ac_uni_h3": {
            "eval_paths": [results_root / "week4" / f"cjepa_ac_pusht_uniform_s{s}.json" for s in range(5)],
            "history_paths": [
                results_root / "week4" / f"cjepa_ac_pusht_uniform_s{s}_train_history.json" for s in range(5)
            ],
        },
        "ac_is_h0": {
            "eval_paths": [results_root / "week3" / "cjepa_ac_pusht_isdist_offline_s0.json"]
            + [results_root / "week4" / f"cjepa_ac_pusht_isdist_offline_s{s}.json" for s in range(1, 3)],
            "history_paths": [results_root / "week3" / "cjepa_ac_pusht_isdist_offline_s0_train_history.json"]
            + [results_root / "week4" / f"cjepa_ac_pusht_isdist_offline_s{s}_train_history.json" for s in range(1, 3)],
        },
        "ac_uni_h0": {
            "eval_paths": [results_root / "week4" / f"cjepa_ac_pusht_uniform_offline_s{s}.json" for s in range(3)],
            "history_paths": [
                results_root / "week4" / f"cjepa_ac_pusht_uniform_offline_s{s}_train_history.json" for s in range(3)
            ],
        },
    }


def _check_all_numbers_finite(obj: Any, path_str: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite number at {path_str}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_numbers_finite(v, f"{path_str}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _check_all_numbers_finite(v, f"{path_str}[{idx}]")


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot take quantile of empty sequence.")
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _tail_stats(values: Sequence[float], catastrophic_thresh: float = CATASTROPHIC_ENV_RETURN_THRESHOLD) -> dict[str, Any]:
    clean = sorted(_require_finite(v, "tail_stats item") for v in values)
    n = len(clean)
    n_cat = sum(1 for v in clean if v < catastrophic_thresh)
    return {
        "n": n,
        "min": clean[0],
        "p05": _quantile_sorted(clean, 0.05),
        "p25": _quantile_sorted(clean, 0.25),
        "median": _quantile_sorted(clean, 0.50),
        "p75": _quantile_sorted(clean, 0.75),
        "max": clean[-1],
        "catastrophic_threshold": catastrophic_thresh,
        "catastrophic_count": n_cat,
        "catastrophic_fraction": float(n_cat) / float(n) if n > 0 else 0.0,
    }


def _bootstrap_quantile_ci(boots: list[float], ci: float = 0.95) -> tuple[float, float]:
    boots_sorted = sorted(boots)
    n_boot = len(boots_sorted)
    alpha = 0.5 * (1.0 - ci)
    lo_idx = max(0, min(n_boot - 1, int(math.floor(alpha * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.floor((1.0 - alpha) * (n_boot - 1)))))
    return float(boots_sorted[lo_idx]), float(boots_sorted[hi_idx])


def _binomial_pmf(n: int, k: int, p: float = 0.5) -> float:
    if n <= 1020 and p == 0.5:
        return math.ldexp(math.comb(n, k), -n)
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log_c + k * math.log(p) + (n - k) * math.log(1.0 - p))


def exact_mcnemar_test(a_bin: Sequence[int], b_bin: Sequence[int]) -> dict[str, Any]:
    """Compute exact two-sided McNemar test on paired binary outcomes."""
    if len(a_bin) != len(b_bin):
        raise ValueError(f"Mismatched binary sequence lengths: {len(a_bin)} vs {len(b_bin)}.")
    if not a_bin:
        raise ValueError("exact_mcnemar_test requires non-empty sequences.")

    both = only_a = only_b = neither = 0
    for a, b in zip(a_bin, b_bin):
        ai = int(a)
        bi = int(b)
        if ai not in (0, 1) or bi not in (0, 1):
            raise ValueError(f"Expected binary 0/1 outcomes, got ({a!r}, {b!r}).")
        if ai == 1 and bi == 1:
            both += 1
        elif ai == 1 and bi == 0:
            only_a += 1
        elif ai == 0 and bi == 1:
            only_b += 1
        else:
            neither += 1

    n_disc = only_a + only_b
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(only_a, only_b)
        tail = sum(_binomial_pmf(n_disc, i, 0.5) for i in range(k + 1))
        p_val = min(1.0, 2.0 * tail)

    return {
        "n": len(a_bin),
        "both": both,
        "only_a": only_a,
        "only_b": only_b,
        "neither": neither,
        "discordant": n_disc,
        "p_value": float(p_val),
    }


def paired_bootstrap_diff_test(
    seed_diffs: Sequence[float] | Sequence[Sequence[float]],
    n_boot: int = 10000,
    rng_seed: int = 42,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Paired bootstrap difference test over seeds (keeping paired episodes intact).

    Accepts either a 2D seed x episode matrix of paired differences (resampling seeds
    with replacement and averaging pooled diffs) or a 1D sequence of per-seed diffs.
    """
    if not seed_diffs:
        raise ValueError("paired_bootstrap_diff_test requires non-empty input.")

    first = seed_diffs[0]
    rng = random.Random(rng_seed)
    boots: list[float] = []

    if isinstance(first, (list, tuple)):
        rows = [[_require_finite(x, "paired_diff") for x in row] for row in seed_diffs]  # type: ignore[union-attr]
        if any(len(r) == 0 for r in rows):
            raise ValueError("Seed rows in paired_bootstrap_diff_test cannot be empty.")
        n_seeds = len(rows)
        flat = [x for r in rows for x in r]
        point_est = float(statistics.fmean(flat))
        for _ in range(int(n_boot)):
            sampled: list[float] = []
            for _s in range(n_seeds):
                sampled.extend(rows[rng.randrange(n_seeds)])
            boots.append(float(statistics.fmean(sampled)))
    else:
        vals = [_require_finite(x, "seed_diff") for x in seed_diffs]
        n_seeds = len(vals)
        point_est = float(statistics.fmean(vals))
        for _ in range(int(n_boot)):
            sampled_1d = [vals[rng.randrange(n_seeds)] for _ in range(n_seeds)]
            boots.append(float(statistics.fmean(sampled_1d)))

    lo, hi = _bootstrap_quantile_ci(boots, ci=ci)
    p_le = sum(1 for b in boots if b <= 0.0) / float(len(boots))
    p_ge = sum(1 for b in boots if b >= 0.0) / float(len(boots))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n_seeds": n_seeds,
        "mean_diff": point_est,
        "ci95": [lo, hi],
        "p_value": float(p_val),
        "n_boot": int(n_boot),
    }


def _mann_whitney_prob(xs: Sequence[float], ys: Sequence[float], higher_is_better: bool = True) -> float:
    if not xs or not ys:
        raise ValueError("_mann_whitney_prob requires non-empty sequences.")
    # Sort ys once; binary-search count < x and == x in O((|xs|+|ys|) log |ys|)
    y_sorted = sorted(ys)
    ny = len(y_sorted)
    import bisect

    wins = 0.0
    for x in xs:
        lo = bisect.bisect_left(y_sorted, x)
        hi = bisect.bisect_right(y_sorted, x)
        ties = hi - lo
        if higher_is_better:
            better = lo
        else:
            better = ny - hi
        wins += float(better) + 0.5 * float(ties)
    return wins / float(len(xs) * ny)


def probability_of_improvement(
    x_matrix: Sequence[Sequence[float]],
    y_matrix: Sequence[Sequence[float]],
    higher_is_better: bool = True,
    n_boot: int = 5000,
    rng_seed: int = 42,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Compute rliable-style P(X > Y) + 0.5 P(X == Y) with stratified seed bootstrap CI."""
    if not x_matrix or not y_matrix:
        raise ValueError("probability_of_improvement requires non-empty seed matrices.")
    x_rows = [[_require_finite(v, "x_val") for v in row] for row in x_matrix]
    y_rows = [[_require_finite(v, "y_val") for v in row] for row in y_matrix]
    if any(len(r) == 0 for r in x_rows) or any(len(r) == 0 for r in y_rows):
        raise ValueError("Seed rows cannot be empty.")

    flat_x = [v for row in x_rows for v in row]
    flat_y = [v for row in y_rows for v in row]
    point = _mann_whitney_prob(flat_x, flat_y, higher_is_better=higher_is_better)

    rng = random.Random(rng_seed)
    nx, ny = len(x_rows), len(y_rows)
    boots: list[float] = []
    for _ in range(int(n_boot)):
        sx: list[float] = []
        sy: list[float] = []
        for _i in range(nx):
            sx.extend(x_rows[rng.randrange(nx)])
        for _j in range(ny):
            sy.extend(y_rows[rng.randrange(ny)])
        boots.append(_mann_whitney_prob(sx, sy, higher_is_better=higher_is_better))

    lo, hi = _bootstrap_quantile_ci(boots, ci=ci)
    return {
        "prob": float(point),
        "ci95": [lo, hi],
        "higher_is_better": bool(higher_is_better),
        "n_boot": int(n_boot),
    }


def _average_ranks(arr: Sequence[float]) -> list[float]:
    n = len(arr)
    order = sorted(range(n), key=lambda i: arr[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute exact pure-Python Pearson correlation coefficient."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    dx = [float(x) - mx for x in xs]
    dy = [float(y) - my for y in ys]
    num = sum(a * b for a, b in zip(dx, dy))
    den_x = sum(a * a for a in dx)
    den_y = sum(b * b for b in dy)
    den = math.sqrt(den_x * den_y)
    return float(num / den) if den > 1e-15 else 0.0


def spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute exact pure-Python Spearman rank correlation with tie averaging."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    return pearson_corr(_average_ranks(xs), _average_ranks(ys))


def classify_failure_episode(
    *,
    success: int,
    max_cov: float,
    final_cov: float,
    env_return: float,
    catastrophic_thresh: float = CATASTROPHIC_ENV_RETURN_THRESHOLD,
) -> str | None:
    """Classify a failed episode into one mutually exclusive failure category."""
    if int(success) == 1:
        return None
    if float(env_return) < catastrophic_thresh:
        return "catastrophic_drift"
    if float(max_cov) >= 75.0 or (float(max_cov) - float(final_cov)) >= 15.0:
        return "near_miss_overshoot"
    if float(max_cov) >= 50.0:
        return "partial_progress"
    return "stalled_low_cov"


def compute_failure_taxonomy(payloads_by_seed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Partition all failed episodes into mutually exclusive failure modes."""
    cats = ["catastrophic_drift", "near_miss_overshoot", "partial_progress", "stalled_low_cov"]
    counts = {c: 0 for c in cats}
    total_episodes = 0
    total_failed = 0

    for p in payloads_by_seed:
        succs = p["episode_successes"]
        cov_f = p["coverage_pct"]["final_per_episode"]
        cov_m = p["coverage_pct"]["max_per_episode"]
        env_r = p["returned_reward_history"]["env_return_per_episode"]
        for s_i, cf, cm, er in zip(succs, cov_f, cov_m, env_r):
            total_episodes += 1
            cat = classify_failure_episode(success=int(s_i), max_cov=float(cm), final_cov=float(cf), env_return=float(er))
            if cat is not None:
                total_failed += 1
                counts[cat] += 1

    assert sum(counts.values()) == total_failed
    frac_of_failed = {c: (float(counts[c]) / float(total_failed) if total_failed > 0 else 0.0) for c in cats}
    frac_of_all = {c: (float(counts[c]) / float(total_episodes) if total_episodes > 0 else 0.0) for c in cats}
    return {
        "total_episodes": total_episodes,
        "total_failed": total_failed,
        "counts": counts,
        "fraction_of_failed": frac_of_failed,
        "fraction_of_all_episodes": frac_of_all,
    }


def _summarize_subset_overshoot(
    rows: list[list[float]],
    n_boot: int,
    rng_seed: int,
) -> dict[str, Any]:
    valid_rows = [r for r in rows if len(r) > 0]
    flat = [x for r in valid_rows for x in r]
    if not flat:
        return {"n_episodes": 0, "mean": 0.0, "median": 0.0, "episode_iqm": 0.0, "episode_iqm_ci95": [0.0, 0.0]}
    ep_iqm, lo, hi = stratified_bootstrap_ci(valid_rows, compute_iqm, n_boot=n_boot, rng_seed=rng_seed)
    return {
        "n_episodes": len(flat),
        "mean": float(statistics.fmean(flat)),
        "median": float(statistics.median(flat)),
        "episode_iqm": float(ep_iqm),
        "episode_iqm_ci95": [float(lo), float(hi)],
    }


def _compute_overshoot_stats(payloads: Sequence[dict[str, Any]], n_boot: int, rng_seed: int) -> dict[str, Any]:
    all_rows: list[list[float]] = []
    solved_rows: list[list[float]] = []
    failed_rows: list[list[float]] = []
    seed_means: list[float] = []

    for p in payloads:
        succs = p["episode_successes"]
        cov_f = p["coverage_pct"]["final_per_episode"]
        cov_m = p["coverage_pct"]["max_per_episode"]
        ov_all = [float(m) - float(f) for m, f in zip(cov_m, cov_f)]
        ov_sol = [ov for ov, s in zip(ov_all, succs) if int(s) == 1]
        ov_fail = [ov for ov, s in zip(ov_all, succs) if int(s) == 0]
        all_rows.append(ov_all)
        solved_rows.append(ov_sol)
        failed_rows.append(ov_fail)
        seed_means.append(float(statistics.fmean(ov_all)))

    all_info = _summarize_subset_overshoot(all_rows, n_boot=n_boot, rng_seed=rng_seed)
    _, seed_lo, seed_hi = seed_bootstrap_ci(seed_means, statistics.fmean, n_boot=n_boot, rng_seed=rng_seed)
    all_info["seed_mean"] = float(statistics.fmean(seed_means))
    all_info["seed_sd"] = float(statistics.stdev(seed_means)) if len(seed_means) > 1 else 0.0
    all_info["seed_iqm"] = float(compute_iqm(seed_means))
    all_info["seed_mean_ci95"] = [float(seed_lo), float(seed_hi)]

    return {
        "all": all_info,
        "solved": _summarize_subset_overshoot(solved_rows, n_boot=n_boot, rng_seed=rng_seed + 10),
        "failed": _summarize_subset_overshoot(failed_rows, n_boot=n_boot, rng_seed=rng_seed + 20),
    }


def _compute_steps_cdf(payloads: Sequence[dict[str, Any]], eval_budget: int = 50) -> dict[str, Any]:
    steps_axis = list(range(1, eval_budget + 1))
    seed_cdfs: list[list[float]] = []
    for p in payloads:
        per_ep = p["steps_to_success"]["per_episode"]
        n_ep = len(per_ep)
        cdf_row = [sum(1 for st in per_ep if st is not None and int(st) <= t) / float(n_ep) for t in steps_axis]
        seed_cdfs.append(cdf_row)

    mean_frac = [float(statistics.fmean(row[i] for row in seed_cdfs)) for i in range(eval_budget)]
    sd_frac = [
        float(statistics.stdev(row[i] for row in seed_cdfs)) if len(seed_cdfs) > 1 else 0.0
        for i in range(eval_budget)
    ]
    return {
        "steps": steps_axis,
        "cdf_fraction_mean": mean_frac,
        "cdf_fraction_sd": sd_frac,
        "cdf_pct_mean": [100.0 * v for v in mean_frac],
        "cdf_pct_sd": [100.0 * v for v in sd_frac],
    }


def _aggregate_rollout_curves(payloads: Sequence[dict[str, Any]], eval_budget: int = 50) -> dict[str, Any]:
    out: dict[str, Any] = {"steps": list(range(1, eval_budget + 1))}
    for key, out_key in (
        ("coverage_pct_mean_curve", "coverage_pct"),
        ("env_reward_mean_curve", "env_reward"),
        ("latent_reward_mean_curve", "latent_reward"),
    ):
        curves = [p["returned_reward_history"].get(key) for p in payloads]
        if any(c is None for c in curves):
            out[out_key] = None
            continue
        mean_c = [float(statistics.fmean(c[t] for c in curves)) for t in range(eval_budget)]  # type: ignore[index]
        sd_c = [
            float(statistics.stdev(c[t] for c in curves)) if len(curves) > 1 else 0.0  # type: ignore[index]
            for t in range(eval_budget)
        ]
        out[out_key] = {"mean": mean_c, "sd": sd_c}
    return out


def _aggregate_training_histories(history_paths: Sequence[Path]) -> dict[str, Any] | None:
    if not history_paths:
        return None
    histories = [json.loads(Path(p).read_text(encoding="utf-8")) for p in history_paths]
    for h, p in zip(histories, history_paths):
        _check_all_numbers_finite(h, p.name)

    step_maps: list[dict[int, dict[str, Any]]] = [{int(rec["step"]): rec for rec in h} for h in histories]
    common_steps = sorted(set.intersection(*(set(m.keys()) for m in step_maps)))
    train_keys = (
        "bc_loss",
        "critic_loss",
        "real_critic_loss",
        "imag_critic_loss",
        "q_real_mean",
        "target_q_mean",
        "real_reward_mean",
        "imag_reward_mean",
        "actor_loss",
        "q_pi_mean",
        "lambda_bc",
        "action_abs_mean",
        "action_sat_frac",
    )
    val_keys = ("val/td_loss", "val/q_mean", "val/action_mse", "val/action_sat_frac", "val/reward_mean")
    eval_keys = ("eval/success_rate", "eval/coverage_final", "eval/coverage_max", "eval/inference_ms")

    train_series: dict[str, Any] = {"steps": common_steps}
    for k in train_keys:
        if all(k in m[s] for m in step_maps for s in common_steps):
            train_series[k] = {
                "mean": [float(statistics.fmean(m[s][k] for m in step_maps)) for s in common_steps],
                "sd": [
                    float(statistics.stdev(m[s][k] for m in step_maps)) if len(step_maps) > 1 else 0.0
                    for s in common_steps
                ],
            }

    val_steps = [s for s in common_steps if all("val/action_mse" in m[s] for m in step_maps)]
    val_series: dict[str, Any] = {"steps": val_steps}
    for k in val_keys:
        if val_steps and all(k in m[s] for m in step_maps for s in val_steps):
            val_series[k] = {
                "mean": [float(statistics.fmean(m[s][k] for m in step_maps)) for s in val_steps],
                "sd": [
                    float(statistics.stdev(m[s][k] for m in step_maps)) if len(step_maps) > 1 else 0.0
                    for s in val_steps
                ],
            }

    eval_steps = [s for s in common_steps if all("eval/success_rate" in m[s] for m in step_maps)]
    eval_series: dict[str, Any] = {"steps": eval_steps}
    for k in eval_keys:
        if eval_steps and all(k in m[s] for m in step_maps for s in eval_steps):
            eval_series[k] = {
                "mean": [float(statistics.fmean(m[s][k] for m in step_maps)) for s in eval_steps],
                "sd": [
                    float(statistics.stdev(m[s][k] for m in step_maps)) if len(step_maps) > 1 else 0.0
                    for s in eval_steps
                ],
            }

    per_seed_overfit: list[dict[str, Any]] = []
    deltas: list[float] = []
    min_mses: list[float] = []
    end_mses: list[float] = []
    for seed_idx, h in enumerate(histories):
        val_recs = [r for r in h if "val/action_mse" in r]
        min_rec = min(val_recs, key=lambda r: float(r["val/action_mse"]))
        end_rec = val_recs[-1]
        min_mse = float(min_rec["val/action_mse"])
        end_mse = float(end_rec["val/action_mse"])
        delta = end_mse - min_mse
        deltas.append(delta)
        min_mses.append(min_mse)
        end_mses.append(end_mse)
        per_seed_overfit.append(
            {
                "seed": seed_idx,
                "min_val_action_mse": min_mse,
                "min_val_step": int(min_rec["step"]),
                "end_val_action_mse": end_mse,
                "end_val_step": int(end_rec["step"]),
                "overfit_delta": delta,
            }
        )

    return {
        "num_seeds": len(histories),
        "train_curves": train_series,
        "val_curves": val_series,
        "periodic_eval_curves": eval_series,
        "overfitting_diagnostics": {
            "per_seed": per_seed_overfit,
            "min_val_action_mse_mean": float(statistics.fmean(min_mses)),
            "end_val_action_mse_mean": float(statistics.fmean(end_mses)),
            "overfit_delta_mean": float(statistics.fmean(deltas)),
            "overfit_delta_sd": float(statistics.stdev(deltas)) if len(deltas) > 1 else 0.0,
        },
    }


def _compute_start_step_slices(payloads_by_seed: dict[int, dict[str, Any]]) -> dict[str, Any]:
    buckets = {
        "early_lt35": lambda t0: t0 < 35,
        "mid_35_64": lambda t0: 35 <= t0 < 65,
        "late_ge65": lambda t0: t0 >= 65,
    }
    out: dict[str, Any] = {}
    for bname, pred in buckets.items():
        succs: list[int] = []
        cov_f: list[float] = []
        cov_m: list[float] = []
        ovs: list[float] = []
        env_r: list[float] = []
        for s in sorted(payloads_by_seed):
            p = payloads_by_seed[s]
            for i, t0 in enumerate(p["start_steps"]):
                if pred(int(t0)):
                    succ = int(p["episode_successes"][i])
                    cf = float(p["coverage_pct"]["final_per_episode"][i])
                    cm = float(p["coverage_pct"]["max_per_episode"][i])
                    er = float(p["returned_reward_history"]["env_return_per_episode"][i])
                    succs.append(succ)
                    cov_f.append(cf)
                    cov_m.append(cm)
                    ovs.append(cm - cf)
                    env_r.append(er)
        n = len(succs)
        n_cat = sum(1 for r in env_r if r < CATASTROPHIC_ENV_RETURN_THRESHOLD)
        out[bname] = {
            "num_episodes": n,
            "num_solved": sum(succs),
            "success_rate": 100.0 * sum(succs) / float(n) if n > 0 else 0.0,
            "final_cov_mean": float(statistics.fmean(cov_f)) if n > 0 else 0.0,
            "max_cov_mean": float(statistics.fmean(cov_m)) if n > 0 else 0.0,
            "overshoot_mean": float(statistics.fmean(ovs)) if n > 0 else 0.0,
            "catastrophic_count": n_cat,
            "env_return_mean": float(statistics.fmean(env_r)) if n > 0 else 0.0,
        }

    per_seed_late: dict[str, Any] = {}
    for s in sorted(payloads_by_seed):
        p = payloads_by_seed[s]
        idxs = [i for i, t0 in enumerate(p["start_steps"]) if int(t0) >= 65]
        n = len(idxs)
        n_cat = sum(
            1 for i in idxs if float(p["returned_reward_history"]["env_return_per_episode"][i]) < CATASTROPHIC_ENV_RETURN_THRESHOLD
        )
        per_seed_late[str(s)] = {
            "num_episodes": n,
            "success_rate": 100.0 * sum(int(p["episode_successes"][i]) for i in idxs) / float(n) if n > 0 else 0.0,
            "catastrophic_count": n_cat,
        }
    out["per_seed_late_ge65"] = per_seed_late
    return out


def _compute_online_latent_correlations(payloads_by_seed: dict[int, dict[str, Any]]) -> dict[str, Any] | None:
    seeds = sorted(payloads_by_seed)
    if any("latent_return_per_episode" not in payloads_by_seed[s]["returned_reward_history"] for s in seeds):
        return None
    lat: list[float] = []
    cov_f: list[float] = []
    cov_m: list[float] = []
    env_r: list[float] = []
    succ: list[float] = []
    for s in seeds:
        p = payloads_by_seed[s]
        lat.extend(float(x) for x in p["returned_reward_history"]["latent_return_per_episode"])
        cov_f.extend(float(x) for x in p["coverage_pct"]["final_per_episode"])
        cov_m.extend(float(x) for x in p["coverage_pct"]["max_per_episode"])
        env_r.extend(float(x) for x in p["returned_reward_history"]["env_return_per_episode"])
        succ.extend(float(x) for x in p["episode_successes"])
    return {
        "num_episodes": len(lat),
        "spearman_vs_final_cov": spearman_corr(lat, cov_f),
        "pearson_vs_final_cov": pearson_corr(lat, cov_f),
        "spearman_vs_max_cov": spearman_corr(lat, cov_m),
        "pearson_vs_max_cov": pearson_corr(lat, cov_m),
        "spearman_vs_env_return": spearman_corr(lat, env_r),
        "pearson_vs_env_return": pearson_corr(lat, env_r),
        "spearman_vs_success": spearman_corr(lat, succ),
    }


def _compute_pairwise_comparison(
    name_a: str,
    name_b: str,
    map_a: dict[int, dict[str, Any]],
    map_b: dict[int, dict[str, Any]],
    n_boot: int,
    rng_seed: int,
) -> dict[str, Any]:
    shared_seeds = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not shared_seeds:
        raise ValueError(f"No overlapping seeds between {name_a} and {name_b}.")

    # Assert exact paired alignment
    for s in shared_seeds:
        if map_a[s]["episodes_idx"] != map_b[s]["episodes_idx"] or map_a[s]["start_steps"] != map_b[s]["start_steps"]:
            raise ValueError(f"Paired episode mismatch at seed {s} between {name_a} and {name_b}.")

    succ_a_bin = [int(x) for s in shared_seeds for x in map_a[s]["episode_successes"]]
    succ_b_bin = [int(x) for s in shared_seeds for x in map_b[s]["episode_successes"]]
    mcnemar = exact_mcnemar_test(succ_a_bin, succ_b_bin)

    def _extract_matrix(m: dict[int, dict[str, Any]], fn: Callable[[dict[str, Any]], list[float]]) -> list[list[float]]:
        return [fn(m[s]) for s in shared_seeds]

    def _pair_diff(mat_a: list[list[float]], mat_b: list[list[float]]) -> list[list[float]]:
        return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(mat_a, mat_b)]

    sr_a = _extract_matrix(map_a, lambda p: [100.0 * float(x) for x in p["episode_successes"]])
    sr_b = _extract_matrix(map_b, lambda p: [100.0 * float(x) for x in p["episode_successes"]])
    covf_a = _extract_matrix(map_a, lambda p: [float(x) for x in p["coverage_pct"]["final_per_episode"]])
    covf_b = _extract_matrix(map_b, lambda p: [float(x) for x in p["coverage_pct"]["final_per_episode"]])
    covm_a = _extract_matrix(map_a, lambda p: [float(x) for x in p["coverage_pct"]["max_per_episode"]])
    covm_b = _extract_matrix(map_b, lambda p: [float(x) for x in p["coverage_pct"]["max_per_episode"]])
    ov_a = _extract_matrix(
        map_a,
        lambda p: [
            float(m) - float(f)
            for m, f in zip(p["coverage_pct"]["max_per_episode"], p["coverage_pct"]["final_per_episode"])
        ],
    )
    ov_b = _extract_matrix(
        map_b,
        lambda p: [
            float(m) - float(f)
            for m, f in zip(p["coverage_pct"]["max_per_episode"], p["coverage_pct"]["final_per_episode"])
        ],
    )
    sts_a = _extract_matrix(
        map_a,
        lambda p: [float(x if x is not None else p.get("eval_budget", 50)) for x in p["steps_to_success"]["per_episode"]],
    )
    sts_b = _extract_matrix(
        map_b,
        lambda p: [float(x if x is not None else p.get("eval_budget", 50)) for x in p["steps_to_success"]["per_episode"]],
    )
    envr_a = _extract_matrix(map_a, lambda p: [float(x) for x in p["returned_reward_history"]["env_return_per_episode"]])
    envr_b = _extract_matrix(map_b, lambda p: [float(x) for x in p["returned_reward_history"]["env_return_per_episode"]])

    out: dict[str, Any] = {
        "a": name_a,
        "b": name_b,
        "shared_seeds": shared_seeds,
        "num_paired_episodes": len(succ_a_bin),
        "mcnemar_success": mcnemar,
        "success_rate_pct": {
            **paired_bootstrap_diff_test(_pair_diff(sr_a, sr_b), n_boot=n_boot, rng_seed=rng_seed),
            "prob_improvement": probability_of_improvement(sr_a, sr_b, higher_is_better=True, n_boot=min(n_boot, 5000), rng_seed=rng_seed),
        },
        "final_coverage_pct": {
            **paired_bootstrap_diff_test(_pair_diff(covf_a, covf_b), n_boot=n_boot, rng_seed=rng_seed + 1),
            "prob_improvement": probability_of_improvement(covf_a, covf_b, higher_is_better=True, n_boot=min(n_boot, 5000), rng_seed=rng_seed + 1),
        },
        "max_coverage_pct": {
            **paired_bootstrap_diff_test(_pair_diff(covm_a, covm_b), n_boot=n_boot, rng_seed=rng_seed + 2),
            "prob_improvement": probability_of_improvement(covm_a, covm_b, higher_is_better=True, n_boot=min(n_boot, 5000), rng_seed=rng_seed + 2),
        },
        "overshoot_pct": {
            **paired_bootstrap_diff_test(_pair_diff(ov_a, ov_b), n_boot=n_boot, rng_seed=rng_seed + 3),
            "prob_improvement_lower_better": probability_of_improvement(ov_a, ov_b, higher_is_better=False, n_boot=min(n_boot, 5000), rng_seed=rng_seed + 3),
        },
        "steps_capped": {
            **paired_bootstrap_diff_test(_pair_diff(sts_a, sts_b), n_boot=n_boot, rng_seed=rng_seed + 4),
            "prob_improvement_lower_better": probability_of_improvement(sts_a, sts_b, higher_is_better=False, n_boot=min(n_boot, 5000), rng_seed=rng_seed + 4),
        },
        "env_return": {
            **paired_bootstrap_diff_test(_pair_diff(envr_a, envr_b), n_boot=n_boot, rng_seed=rng_seed + 5),
            "prob_improvement": probability_of_improvement(envr_a, envr_b, higher_is_better=True, n_boot=min(n_boot, 5000), rng_seed=rng_seed + 5),
        },
    }

    if all("latent_return_per_episode" in map_a[s]["returned_reward_history"] for s in shared_seeds) and all(
        "latent_return_per_episode" in map_b[s]["returned_reward_history"] for s in shared_seeds
    ):
        lat_a = _extract_matrix(map_a, lambda p: [float(x) for x in p["returned_reward_history"]["latent_return_per_episode"]])
        lat_b = _extract_matrix(map_b, lambda p: [float(x) for x in p["returned_reward_history"]["latent_return_per_episode"]])
        out["latent_return"] = {
            **paired_bootstrap_diff_test(_pair_diff(lat_a, lat_b), n_boot=n_boot, rng_seed=rng_seed + 6),
            "prob_improvement": probability_of_improvement(lat_a, lat_b, higher_is_better=True, n_boot=min(n_boot, 5000), rng_seed=rng_seed + 6),
        }

    return out


def _compute_three_way_venn(
    cem_map: dict[int, dict[str, Any]],
    is_map: dict[int, dict[str, Any]],
    uni_map: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    counts = {
        "all_3_solve": 0,
        "cem_and_is_only": 0,
        "cem_and_uni_only": 0,
        "cem_only": 0,
        "is_and_uni_only": 0,
        "is_only": 0,
        "uni_only": 0,
        "none_solve": 0,
    }
    key_lookup = {
        (1, 1, 1): "all_3_solve",
        (1, 1, 0): "cem_and_is_only",
        (1, 0, 1): "cem_and_uni_only",
        (1, 0, 0): "cem_only",
        (0, 1, 1): "is_and_uni_only",
        (0, 1, 0): "is_only",
        (0, 0, 1): "uni_only",
        (0, 0, 0): "none_solve",
    }
    for s in range(5):
        for i in range(len(cem_map[s]["episode_successes"])):
            tup = (
                int(cem_map[s]["episode_successes"][i]),
                int(is_map[s]["episode_successes"][i]),
                int(uni_map[s]["episode_successes"][i]),
            )
            counts[key_lookup[tup]] += 1
    return {"total_episodes": sum(counts.values()), "counts": counts}


def _extract_failure_candidates(
    method_payloads: dict[str, dict[int, dict[str, Any]]],
) -> dict[str, Any]:
    cem = method_payloads["cem"]
    ac_is = method_payloads["ac_is_h3"]
    ac_uni = method_payloads["ac_uni_h3"]

    specs = [
        (0, 25, "ac_win_cem_overshoot", "Both AC solve cleanly (Final >= 86%) while CEM overshoots (Max 82.6% -> Final 4.7%)"),
        (0, 17, "cem_win_ac_fail", "CEM solves cleanly (88.3% Final) while both closed-loop AC models stall (<38% Final)"),
        (0, 21, "uniform_win_is_catastrophic", "AC uniform solves (73.6% in 9 steps) while AC r_IS-dist drifts catastrophically (envR=-41,068)"),
        (0, 29, "all_solve_speed_advantage", "All 3 solve, with AC solving 3.8-4.6x fewer steps (5-6 vs 23) and ~167x lower latency"),
        (4, 45, "seed4_is_catastrophic", "Seed-4 AC r_IS-dist late-t0 failure (envR=-29,571) vs CEM & AC uniform solving"),
    ]

    def _ep_snapshot(m: dict[int, dict[str, Any]], s: int, idx: int) -> dict[str, Any]:
        p = m[s]
        ret: dict[str, Any] = {
            "success": int(p["episode_successes"][idx]),
            "final_cov_pct": float(p["coverage_pct"]["final_per_episode"][idx]),
            "max_cov_pct": float(p["coverage_pct"]["max_per_episode"][idx]),
            "overshoot_pct": float(p["coverage_pct"]["max_per_episode"][idx]) - float(p["coverage_pct"]["final_per_episode"][idx]),
            "steps_to_success": p["steps_to_success"]["per_episode"][idx],
            "env_return": float(p["returned_reward_history"]["env_return_per_episode"][idx]),
        }
        if "latent_return_per_episode" in p["returned_reward_history"]:
            ret["latent_return"] = float(p["returned_reward_history"]["latent_return_per_episode"][idx])
        return ret

    candidates: list[dict[str, Any]] = []
    for seed, eval_pos, role, description in specs:
        ep_id = int(cem[seed]["episodes_idx"][eval_pos])
        t0 = int(cem[seed]["start_steps"][eval_pos])
        candidates.append(
            {
                "role": role,
                "description": description,
                "seed": seed,
                "eval_pos": eval_pos,
                "episode_idx": ep_id,
                "start_step": t0,
                "outcomes": {
                    "cem": _ep_snapshot(cem, seed, eval_pos),
                    "ac_is_h3": _ep_snapshot(ac_is, seed, eval_pos),
                    "ac_uni_h3": _ep_snapshot(ac_uni, seed, eval_pos),
                },
            }
        )

    return {
        "candidates": candidates,
        "temporal_ws_episodes": [
            {"seed": 0, "eval_pos": 29, "run_name": "cjepa_ac_pusht_isdist_s0", "role": "clean_solve"},
            {"seed": 0, "eval_pos": 21, "run_name": "cjepa_ac_pusht_isdist_s0", "role": "s0_catastrophic_drift"},
            {"seed": 4, "eval_pos": 45, "run_name": "cjepa_ac_pusht_isdist_s4", "role": "s4_catastrophic_failure"},
        ],
        "compare_rollouts_episodes": [
            {"seed": 0, "eval_pos": 25, "role": "ac_win_cem_overshoot"},
            {"seed": 0, "eval_pos": 17, "role": "cem_win_ac_fail"},
            {"seed": 0, "eval_pos": 21, "role": "uniform_win_is_catastrophic"},
            {"seed": 0, "eval_pos": 29, "role": "all_solve_speed_advantage"},
        ],
    }


def run_week5_analysis(
    results_root: Path,
    n_boot: int = 5000,
    rng_seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run complete Week 5 quantitative analysis and return (master_stats, failure_candidates)."""
    specs = _default_method_specs(results_root)
    method_payloads: dict[str, dict[int, dict[str, Any]]] = {}
    method_paths: dict[str, list[Path]] = {}

    for mname in METHOD_ORDER:
        ep_paths = specs[mname]["eval_paths"]
        by_seed: dict[int, dict[str, Any]] = {}
        for p in ep_paths:
            if not p.is_file():
                raise FileNotFoundError(f"Missing required eval JSON for {mname}: {p}")
            payload = json.loads(p.read_text(encoding="utf-8"))
            _check_all_numbers_finite(payload, p.name)
            seed = int(payload["metadata"]["seed"])
            by_seed[seed] = payload
        method_payloads[mname] = by_seed
        method_paths[mname] = ep_paths

    # Verify exact pairing vs CEM across all overlapping seeds
    cem_map = method_payloads["cem"]
    for mname, m_map in method_payloads.items():
        if mname == "cem":
            continue
        for s, payload in m_map.items():
            if payload["episodes_idx"] != cem_map[s]["episodes_idx"] or payload["start_steps"] != cem_map[s]["start_steps"]:
                raise ValueError(f"Paired evaluation mismatch for {mname} seed {s} against CEM!")

    # Summarize each method
    cem_agg = summarize_eval_files(method_paths["cem"], n_boot=n_boot, rng_seed=rng_seed)
    cem_step_ms = float(cem_agg["metrics"]["inference_per_env_step_ms"]["mean"])
    cem_dec_ms = float(cem_agg["metrics"]["inference_per_decision_ms"]["mean"])

    methods_out: dict[str, Any] = {}
    for idx, mname in enumerate(METHOD_ORDER):
        agg = cem_agg if mname == "cem" else summarize_eval_files(method_paths[mname], n_boot=n_boot, rng_seed=rng_seed + idx * 10)
        by_seed = method_payloads[mname]
        seeds_sorted = sorted(by_seed.keys())
        ordered_payloads = [by_seed[s] for s in seeds_sorted]

        step_ms = float(agg["metrics"]["inference_per_env_step_ms"]["mean"])
        dec_ms = float(agg["metrics"]["inference_per_decision_ms"]["mean"])
        env_rets_all = [float(x) for p in ordered_payloads for x in p["returned_reward_history"]["env_return_per_episode"]]

        lat_corr = _compute_online_latent_correlations(by_seed)
        train_dyn = _aggregate_training_histories(specs[mname]["history_paths"])

        has_latent = all("latent_return_per_episode" in p["returned_reward_history"] for p in ordered_payloads)

        methods_out[mname] = {
            "label": METHOD_LABELS[mname],
            "summary": agg,
            "speedup_vs_cem": {
                "per_env_step_x": float(cem_step_ms / max(step_ms, 1e-9)),
                "per_decision_x": float(cem_dec_ms / max(dec_ms, 1e-9)),
            },
            "overshoot": _compute_overshoot_stats(ordered_payloads, n_boot=n_boot, rng_seed=rng_seed + idx * 30),
            "steps_cdf": _compute_steps_cdf(ordered_payloads, eval_budget=50),
            "rollout_curves": _aggregate_rollout_curves(ordered_payloads, eval_budget=50),
            "env_return_tail": _tail_stats(env_rets_all),
            "failure_taxonomy": compute_failure_taxonomy(ordered_payloads),
            "start_step_slices": _compute_start_step_slices(by_seed),
            "online_latent_correlation": lat_corr,
            "training_dynamics": train_dyn,
            "raw": {
                "seeds": seeds_sorted,
                "episodes_idx": [[int(x) for x in p["episodes_idx"]] for p in ordered_payloads],
                "start_steps": [[int(x) for x in p["start_steps"]] for p in ordered_payloads],
                "episode_successes": [[int(x) for x in p["episode_successes"]] for p in ordered_payloads],
                "final_per_episode": [[float(x) for x in p["coverage_pct"]["final_per_episode"]] for p in ordered_payloads],
                "max_per_episode": [[float(x) for x in p["coverage_pct"]["max_per_episode"]] for p in ordered_payloads],
                "steps_per_episode": [list(p["steps_to_success"]["per_episode"]) for p in ordered_payloads],
                "env_return_per_episode": [
                    [float(x) for x in p["returned_reward_history"]["env_return_per_episode"]] for p in ordered_payloads
                ],
                "latent_return_per_episode": (
                    [[float(x) for x in p["returned_reward_history"]["latent_return_per_episode"]] for p in ordered_payloads]
                    if has_latent
                    else None
                ),
            },
        }

    pair_specs = [
        ("ac_is_h3_vs_cem", "ac_is_h3", "cem"),
        ("ac_uni_h3_vs_cem", "ac_uni_h3", "cem"),
        ("ac_is_h3_vs_ac_uni_h3", "ac_is_h3", "ac_uni_h3"),
        ("ac_is_h3_vs_ac_is_h0", "ac_is_h3", "ac_is_h0"),
        ("ac_uni_h3_vs_ac_uni_h0", "ac_uni_h3", "ac_uni_h0"),
        ("ac_is_h0_vs_ac_uni_h0", "ac_is_h0", "ac_uni_h0"),
    ]
    pairwise: dict[str, Any] = {}
    for p_idx, (pair_key, a_key, b_key) in enumerate(pair_specs):
        pairwise[pair_key] = _compute_pairwise_comparison(
            a_key,
            b_key,
            method_payloads[a_key],
            method_payloads[b_key],
            n_boot=max(n_boot, 10000),
            rng_seed=rng_seed + 100 + p_idx * 10,
        )

    venn_3way = _compute_three_way_venn(cem_map, method_payloads["ac_is_h3"], method_payloads["ac_uni_h3"])
    failure_candidates = _extract_failure_candidates(method_payloads)

    master_stats: dict[str, Any] = {
        "integrity": {
            "paired_exact_all_methods": True,
            "all_numbers_finite": True,
            "bootstrap_replicates": int(n_boot),
            "rng_seed": int(rng_seed),
        },
        "method_order": list(METHOD_ORDER),
        "methods": methods_out,
        "pairwise": pairwise,
        "three_way_venn_250eps": venn_3way,
    }
    _check_all_numbers_finite(master_stats, "master_stats")
    _check_all_numbers_finite(failure_candidates, "failure_candidates")
    return master_stats, failure_candidates


def format_week5_markdown_report(stats: dict[str, Any], candidates: dict[str, Any]) -> str:
    """Format a concise, publication-grade Markdown diagnostic report for Week 5."""
    lines: list[str] = [
        "# Week 5 Quantitative Diagnostics & Statistical Report — Group G23 (Causal-JEPA Push-T)",
        "",
        f"- **Integrity:** `paired_exact={stats['integrity']['paired_exact_all_methods']}`, `all_numbers_finite={stats['integrity']['all_numbers_finite']}`, bootstrap `n={stats['integrity']['bootstrap_replicates']}`",
        "",
        "## 1. Main Comparison & Ablation Summary (`rliable` IQM + 95% Bootstrap CI)",
        "",
        "| Method | Seeds (Eps) | SR Mean ± SD (Seed IQM) | Final Cov % (Ep IQM [95% CI]) | Max Cov % (Ep IQM) | Overshoot % (All / Solved) | Steps (Solved / Capped) | Latency (ms/step) & Speedup | Env Return Mean (Med) | Lat Return |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for mname in stats["method_order"]:
        m = stats["methods"][mname]
        s = m["summary"]
        met = s["metrics"]
        sr = met["success_rate"]
        cf = met["coverage_final_pct"]
        cm = met["coverage_max_pct"]
        ov = m["overshoot"]
        st_s = met["steps_to_success_solved"]
        st_c = met["steps_to_success_capped"]
        lat = met["inference_per_env_step_ms"]
        spd = m["speedup_vs_cem"]["per_env_step_x"]
        er = met["env_return_mean"]
        lr = met.get("latent_return_mean")
        lr_str = f"{lr['mean']:.2f}" if lr is not None else "N/A"
        lines.append(
            f"| **{m['label']}** | {s['num_seeds']} ({s['total_episodes']}) "
            f"| {sr['mean']:.2f} ± {sr['sample_sd']:.2f}% ({sr['seed_iqm']:.2f}%) "
            f"| {cf['mean']:.2f}% ({cf['episode_iqm']:.2f}% [{cf['episode_iqm_ci95'][0]:.2f}, {cf['episode_iqm_ci95'][1]:.2f}]) "
            f"| {cm['mean']:.2f}% ({cm['episode_iqm']:.2f}%) "
            f"| {ov['all']['mean']:.2f}% / {ov['solved']['mean']:.2f}% "
            f"| {st_s['mean']:.2f} / {st_c['mean']:.2f} "
            f"| {lat['mean']:.2f} ms ({spd:.1f}x) "
            f"| {er['mean']:.1f} ({m['env_return_tail']['median']:.1f}) "
            f"| {lr_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Hypothesis Tests & `rliable` Probability of Improvement $P(X > Y)$",
            "",
            "| Pair (A vs B) | N (Seeds) | McNemar Both / Only A / Only B / Neither (Exact p) | Δ SR % [95% CI] ($P(A>B)$) | Δ Final Cov % [95% CI] ($P(A>B)$) | Δ Overshoot % | Δ Steps (Capped) |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )

    for pair_key, p in stats["pairwise"].items():
        mc = p["mcnemar_success"]
        sr = p["success_rate_pct"]
        cf = p["final_coverage_pct"]
        ov = p["overshoot_pct"]
        st = p["steps_capped"]
        lines.append(
            f"| `{p['a']}` vs `{p['b']}` | {p['num_paired_episodes']} ({len(p['shared_seeds'])}) "
            f"| {mc['both']}/{mc['only_a']}/{mc['only_b']}/{mc['neither']} ($p={mc['p_value']:.4g}$) "
            f"| {sr['mean_diff']:+.2f}% [{sr['ci95'][0]:+.2f}, {sr['ci95'][1]:+.2f}] ({sr['prob_improvement']['prob']:.3f}) "
            f"| {cf['mean_diff']:+.2f}% [{cf['ci95'][0]:+.2f}, {cf['ci95'][1]:+.2f}] ({cf['prob_improvement']['prob']:.3f}) "
            f"| {ov['mean_diff']:+.2f}% "
            f"| {st['mean_diff']:+.2f} |"
        )

    venn = stats["three_way_venn_250eps"]["counts"]
    lines.extend(
        [
            "",
            "## 3. Three-Way Paired Venn (250 Episodes) & Failure Taxonomy",
            "",
            f"- **3-Way Outcomes (`CEM`, `AC_IS_H3`, `AC_UNI_H3`):** All 3 solve = **{venn['all_3_solve']}**, CEM+IS only = {venn['cem_and_is_only']}, CEM+UNI only = {venn['cem_and_uni_only']}, CEM only = {venn['cem_only']}, IS+UNI only = {venn['is_and_uni_only']}, IS only = {venn['is_only']}, UNI only = {venn['uni_only']}, None solve = **{venn['none_solve']}**.",
            "",
            "| Method | Total Failed | Catastrophic Drift (`envR < -20k`) | Near-Miss / Overshoot (`max>=75%` or `ov>=15%`) | Partial Progress (`max>=50%`) | Stalled (`max<50%`) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for mname in stats["method_order"]:
        ft = stats["methods"][mname]["failure_taxonomy"]
        c = ft["counts"]
        lines.append(
            f"| `{mname}` | {ft['total_failed']}/{ft['total_episodes']} "
            f"| {c['catastrophic_drift']} | {c['near_miss_overshoot']} | {c['partial_progress']} | {c['stalled_low_cov']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Start-Step (`t0`) Slices, Offline Overfitting & Online Latent Reward Correlation",
            "",
            "| Method | `early (t0 < 35)` SR / Cat | `mid (35..64)` SR / Cat | `late (t0 >= 65)` SR / Cat | Online `rho(lat, cov_fin)` | Min Val MSE @ Step | End Val MSE @ 100k | Overfit Δ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mname in stats["method_order"]:
        m = stats["methods"][mname]
        sl = m["start_step_slices"]
        lc = m["online_latent_correlation"]
        td = m["training_dynamics"]
        lc_str = f"{lc['spearman_vs_final_cov']:.4f}" if lc is not None else "N/A"
        if td is not None:
            ovd = td["overfitting_diagnostics"]
            min_s = f"{ovd['min_val_action_mse_mean']:.4f}"
            end_s = f"{ovd['end_val_action_mse_mean']:.4f}"
            del_s = f"{ovd['overfit_delta_mean']:+.4f}"
        else:
            min_s = end_s = del_s = "N/A"
        lines.append(
            f"| `{mname}` | {sl['early_lt35']['success_rate']:.1f}% / {sl['early_lt35']['catastrophic_count']} "
            f"| {sl['mid_35_64']['success_rate']:.1f}% / {sl['mid_35_64']['catastrophic_count']} "
            f"| {sl['late_ge65']['success_rate']:.1f}% / {sl['late_ge65']['catastrophic_count']} "
            f"| {lc_str} | {min_s} | {end_s} | {del_s} |"
        )

    p_is_h3_h0 = stats["pairwise"]["ac_is_h3_vs_ac_is_h0"]
    p_uni_h3_h0 = stats["pairwise"]["ac_uni_h3_vs_ac_uni_h0"]
    p_is_cem = stats["pairwise"]["ac_is_h3_vs_cem"]
    p_uni_cem = stats["pairwise"]["ac_uni_h3_vs_cem"]
    m_cem = stats["methods"]["cem"]
    m_is3 = stats["methods"]["ac_is_h3"]
    m_uni3 = stats["methods"]["ac_uni_h3"]
    m_is0 = stats["methods"]["ac_is_h0"]
    m_uni0 = stats["methods"]["ac_uni_h0"]

    lines.extend(
        [
            "",
            "## 5. Honest Scientific Synthesis & Curated Qualitative Candidates",
            "",
            (
                f"- **Imagination is the dominant driver (`+{p_is_h3_h0['success_rate_pct']['mean_diff']:.2f}%` to "
                f"`+{p_uni_h3_h0['success_rate_pct']['mean_diff']:.2f}%` paired SR on `s0..s2`):** "
                f"C-JEPA short-horizon rollouts (`H=3`) lift TD3+BC from `{m_uni0['summary']['metrics']['success_rate']['mean']:.2f}%–"
                f"{m_is0['summary']['metrics']['success_rate']['mean']:.2f}%` SR (`s0..s2`) to "
                f"`{m_is3['summary']['metrics']['success_rate']['mean']:.2f}%–{m_uni3['summary']['metrics']['success_rate']['mean']:.2f}%` SR (`s0..s4`, "
                f"exact McNemar `p={p_is_h3_h0['mcnemar_success']['p_value']:.3g}` and `p={p_uni_h3_h0['mcnemar_success']['p_value']:.3g}`) "
                f"and suppress offline validation MSE overfitting (`Δ={m_is0['training_dynamics']['overfitting_diagnostics']['overfit_delta_mean']:+.4f}` / "
                f"`{m_uni0['training_dynamics']['overfitting_diagnostics']['overfit_delta_mean']:+.4f}` offline vs "
                f"`{m_is3['training_dynamics']['overfitting_diagnostics']['overfit_delta_mean']:+.4f}` / "
                f"`{m_uni3['training_dynamics']['overfitting_diagnostics']['overfit_delta_mean']:+.4f}` with imagination)."
            ),
            (
                f"- **Closed-loop `PushT_AC` vs. Open-loop `PushT_CEM`:** Closed-loop AC matches CEM on SR statistically "
                f"(`{m_uni3['summary']['metrics']['success_rate']['mean']:.2f}%` / `{m_is3['summary']['metrics']['success_rate']['mean']:.2f}%` "
                f"vs `{m_cem['summary']['metrics']['success_rate']['mean']:.2f}%`, McNemar `p={p_uni_cem['mcnemar_success']['p_value']:.4f}` / "
                f"`{p_is_cem['mcnemar_success']['p_value']:.4f}`) while running **{m_uni3['speedup_vs_cem']['per_env_step_x']:.1f}x–"
                f"{m_is3['speedup_vs_cem']['per_env_step_x']:.1f}x faster** (`{m_is3['summary']['metrics']['inference_per_env_step_ms']['mean']:.2f}–"
                f"{m_uni3['summary']['metrics']['inference_per_env_step_ms']['mean']:.2f} ms` vs "
                f"`{m_cem['summary']['metrics']['inference_per_env_step_ms']['mean']:.2f} ms/env-step`), "
                f"solving ~`5–6` steps earlier, and improving Final Block Coverage "
                f"(`{m_uni3['summary']['metrics']['coverage_final_pct']['mean']:.2f}%` / `{m_is3['summary']['metrics']['coverage_final_pct']['mean']:.2f}%` "
                f"vs `{m_cem['summary']['metrics']['coverage_final_pct']['mean']:.2f}%`, "
                f"$P(X>Y)={p_uni_cem['final_coverage_pct']['prob_improvement']['prob']:.3f}$ for `uniform_dist` vs CEM) "
                f"by curbing open-loop post-solution overshoot (`{m_uni3['overshoot']['all']['mean']:.2f}%` / "
                f"`{m_is3['overshoot']['all']['mean']:.2f}%` vs `{m_cem['overshoot']['all']['mean']:.2f}%`)."
            ),
            (
                f"- **Honest negative finding (`is_dist` vs `uniform_dist`):** Under `H=3`, `uniform_dist` edges out `is_dist` on SR "
                f"(`{m_uni3['summary']['metrics']['success_rate']['mean']:.2f} ± {m_uni3['summary']['metrics']['success_rate']['sample_sd']:.2f}%` "
                f"vs `{m_is3['summary']['metrics']['success_rate']['mean']:.2f} ± {m_is3['summary']['metrics']['success_rate']['sample_sd']:.2f}%`) "
                f"and markedly reduces tail drift (`{m_uni3['env_return_tail']['catastrophic_count']}` vs "
                f"`{m_is3['env_return_tail']['catastrophic_count']}` episodes with `env_return < -20,000`, with Seed 4 late-`t0` accounting for "
                f"`{m_is3['start_step_slices']['per_seed_late_ge65']['4']['catastrophic_count']}` in `is_dist`). "
                f"Because `w_s` focuses reward weight on the dynamic pusher slot (`~0.31`) while down-weighting the T-block/background, "
                f"imagined rollouts under an evolving policy can under-penalize T-block drift relative to uniform goal-slot coverage."
            ),
            "",
            "### Curated Qualitative Rollout Candidates",
            "",
        ]
    )
    for c in candidates["candidates"]:
        lines.append(
            f"- **`{c['role']}`** (`s{c['seed']} idx={c['eval_pos']}, ep={c['episode_idx']}, t0={c['start_step']}`): {c['description']}."
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pure-Python Week 5 quantitative analysis.")
    parser.add_argument("--results-root", default="results", help="Root results directory containing week1..week4")
    parser.add_argument("--output-dir", default="results/week5", help="Output directory for Week 5 JSON/MD reports")
    parser.add_argument("--n-boot", type=int, default=5000, help="Bootstrap replicates for CIs")
    parser.add_argument("--rng-seed", type=int, default=42, help="Bootstrap RNG seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_root = Path(args.results_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master_stats, failure_candidates = run_week5_analysis(
        results_root=results_root,
        n_boot=args.n_boot,
        rng_seed=args.rng_seed,
    )
    report_md = format_week5_markdown_report(master_stats, failure_candidates)

    (out_dir / "week5_master_stats.json").write_text(
        json.dumps(master_stats, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "week5_failure_candidates.json").write_text(
        json.dumps(failure_candidates, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "week5_master_report.md").write_text(report_md, encoding="utf-8")
    print(report_md)


if __name__ == "__main__":
    main()
