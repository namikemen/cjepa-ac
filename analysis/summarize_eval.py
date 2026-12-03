#!/usr/bin/env python3
"""Pure-Python stdlib summarizer and rliable-style aggregator for Push-T eval JSONs."""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Callable, Sequence

MANDATORY_TOP_LEVEL_KEYS = (
    "success_rate",
    "coverage_pct",
    "steps_to_success",
    "inference_time_ms",
    "returned_reward_history",
)


def _require_finite(value: Any, field_name: str) -> float:
    """Validate that a numeric value is finite and return it as float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric value for '{field_name}', got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value for '{field_name}': {value!r}.")
    return fval


def compute_iqm(values: Sequence[float]) -> float:
    """Compute the 25% interquartile mean (matching scipy/rliable trim_mean(a, 0.25))."""
    if not values:
        raise ValueError("compute_iqm requires a non-empty sequence.")
    clean = sorted(_require_finite(v, "compute_iqm item") for v in values)
    n = len(clean)
    k = int(0.25 * n)
    trimmed = clean[k : n - k] if (n - 2 * k) > 0 else clean
    return float(statistics.fmean(trimmed))


def _bootstrap_quantiles(boots: list[float], ci: float) -> tuple[float, float]:
    if not boots:
        raise ValueError("Bootstrap sample list cannot be empty.")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}.")
    boots_sorted = sorted(boots)
    n_boot = len(boots_sorted)
    alpha = 0.5 * (1.0 - ci)
    lo_idx = max(0, min(n_boot - 1, int(math.floor(alpha * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.floor((1.0 - alpha) * (n_boot - 1)))))
    return float(boots_sorted[lo_idx]), float(boots_sorted[hi_idx])


def stratified_bootstrap_ci(
    seed_episode_matrix: Sequence[Sequence[float]],
    stat_fn: Callable[[Sequence[float]], float],
    n_boot: int = 5000,
    ci: float = 0.95,
    rng_seed: int = 42,
) -> tuple[float, float, float]:
    """Stratified bootstrap over seeds (resampling seeds with replacement, concatenating episodes)."""
    if not seed_episode_matrix:
        raise ValueError("seed_episode_matrix must be non-empty.")
    cleaned_rows = [[_require_finite(x, "episode metric") for x in row] for row in seed_episode_matrix]
    if any(len(row) == 0 for row in cleaned_rows):
        raise ValueError("Each seed row in seed_episode_matrix must be non-empty.")

    flat = [x for row in cleaned_rows for x in row]
    point_est = float(stat_fn(flat))

    rng = random.Random(rng_seed)
    n_seeds = len(cleaned_rows)
    boots: list[float] = []
    for _ in range(int(n_boot)):
        sampled: list[float] = []
        for _s in range(n_seeds):
            sampled.extend(cleaned_rows[rng.randrange(n_seeds)])
        boots.append(float(stat_fn(sampled)))

    lo, hi = _bootstrap_quantiles(boots, ci)
    return point_est, lo, hi


def seed_bootstrap_ci(
    seed_values: Sequence[float],
    stat_fn: Callable[[Sequence[float]], float],
    n_boot: int = 5000,
    ci: float = 0.95,
    rng_seed: int = 42,
) -> tuple[float, float, float]:
    """Non-parametric bootstrap over per-seed scalar values."""
    if not seed_values:
        raise ValueError("seed_values must be non-empty.")
    clean = [_require_finite(x, "seed metric") for x in seed_values]
    point_est = float(stat_fn(clean))

    rng = random.Random(rng_seed)
    n = len(clean)
    boots: list[float] = []
    for _ in range(int(n_boot)):
        sampled = [clean[rng.randrange(n)] for _ in range(n)]
        boots.append(float(stat_fn(sampled)))

    lo, hi = _bootstrap_quantiles(boots, ci)
    return point_est, lo, hi


def _validate_eval_payload(payload: dict[str, Any], source_name: str) -> None:
    for key in MANDATORY_TOP_LEVEL_KEYS:
        if key not in payload:
            raise ValueError(f"Missing mandatory metric key '{key}' in {source_name}.")

    _require_finite(payload["success_rate"], f"{source_name}.success_rate")

    cov = payload["coverage_pct"]
    if not isinstance(cov, dict):
        raise ValueError(f"'coverage_pct' must be a dict in {source_name}.")
    _require_finite(cov.get("final_mean"), f"{source_name}.coverage_pct.final_mean")
    _require_finite(cov.get("max_mean"), f"{source_name}.coverage_pct.max_mean")

    sts = payload["steps_to_success"]
    if not isinstance(sts, dict):
        raise ValueError(f"'steps_to_success' must be a dict in {source_name}.")
    if sts.get("mean_solved") is not None:
        _require_finite(sts["mean_solved"], f"{source_name}.steps_to_success.mean_solved")
    _require_finite(sts.get("mean_all_capped"), f"{source_name}.steps_to_success.mean_all_capped")
    if "num_solved" not in sts or isinstance(sts["num_solved"], bool):
        raise ValueError(f"Missing 'num_solved' in {source_name}.steps_to_success.")

    timing = payload["inference_time_ms"]
    if not isinstance(timing, dict):
        raise ValueError(f"'inference_time_ms' must be a dict in {source_name}.")
    _require_finite(timing.get("per_env_step_ms"), f"{source_name}.inference_time_ms.per_env_step_ms")
    _require_finite(timing.get("per_decision_ms_mean"), f"{source_name}.inference_time_ms.per_decision_ms_mean")
    _require_finite(timing.get("total_eval_wall_time_sec"), f"{source_name}.inference_time_ms.total_eval_wall_time_sec")

    rew = payload["returned_reward_history"]
    if not isinstance(rew, dict):
        raise ValueError(f"'returned_reward_history' must be a dict in {source_name}.")
    _require_finite(rew.get("env_return_mean"), f"{source_name}.returned_reward_history.env_return_mean")
    if rew.get("latent_return_mean") is not None:
        _require_finite(rew.get("latent_return_mean"), f"{source_name}.returned_reward_history.latent_return_mean")


def _summarize_metric(
    seed_vals: Sequence[float],
    ep_matrix: Sequence[Sequence[float]] | None,
    n_boot: int,
    rng_seed: int,
) -> dict[str, Any]:
    clean_seeds = [_require_finite(v, "seed value") for v in seed_vals]
    mean_val = float(statistics.fmean(clean_seeds))
    sd_val = float(statistics.stdev(clean_seeds)) if len(clean_seeds) > 1 else 0.0
    seed_iqm_val = compute_iqm(clean_seeds)
    _, seed_lo, seed_hi = seed_bootstrap_ci(
        clean_seeds, statistics.fmean, n_boot=n_boot, rng_seed=rng_seed
    )

    out: dict[str, Any] = {
        "n_seeds": len(clean_seeds),
        "mean": mean_val,
        "sample_sd": sd_val,
        "seed_iqm": seed_iqm_val,
        "seed_mean_ci95": [seed_lo, seed_hi],
    }

    if ep_matrix is not None and len(ep_matrix) == len(clean_seeds) and all(len(r) > 0 for r in ep_matrix):
        ep_mean, ep_mean_lo, ep_mean_hi = stratified_bootstrap_ci(
            ep_matrix, statistics.fmean, n_boot=n_boot, rng_seed=rng_seed
        )
        ep_iqm, ep_iqm_lo, ep_iqm_hi = stratified_bootstrap_ci(
            ep_matrix, compute_iqm, n_boot=n_boot, rng_seed=rng_seed + 1
        )
        out.update(
            {
                "num_episodes_total": sum(len(r) for r in ep_matrix),
                "episode_mean": ep_mean,
                "episode_mean_ci95": [ep_mean_lo, ep_mean_hi],
                "episode_iqm": ep_iqm,
                "episode_iqm_ci95": [ep_iqm_lo, ep_iqm_hi],
            }
        )
    return out


def summarize_eval_files(
    json_paths: Sequence[Path],
    n_boot: int = 5000,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Load, validate, and summarize a collection of unified eval JSON files."""
    if not json_paths:
        raise ValueError("summarize_eval_files requires at least one JSON file path.")

    loaded_records: list[tuple[int, str, dict[str, Any], Path]] = []
    for path in json_paths:
        p = Path(path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        _validate_eval_payload(payload, p.name)
        meta = payload.get("metadata", {})
        raw_seed = meta.get("seed", 0)
        seed_val = int(raw_seed) if raw_seed is not None else 0
        run_name = str(meta.get("run_name", p.stem))
        loaded_records.append((seed_val, run_name, payload, p))

    loaded_records.sort(key=lambda item: (item[0], item[1]))

    per_seed_rows: list[dict[str, Any]] = []
    sr_seeds: list[float] = []
    sr_eps: list[list[float]] = []

    cov_fin_seeds: list[float] = []
    cov_fin_eps: list[list[float]] = []

    cov_max_seeds: list[float] = []
    cov_max_eps: list[list[float]] = []

    sts_solved_seeds: list[float] = []
    sts_capped_seeds: list[float] = []
    sts_capped_eps: list[list[float]] = []

    ms_step_seeds: list[float] = []
    ms_dec_seeds: list[float] = []
    env_ret_seeds: list[float] = []
    env_ret_eps: list[list[float]] = []
    lat_ret_seeds: list[float] = []
    lat_ret_eps: list[list[float]] = []
    wall_seeds: list[float] = []

    total_solved = 0
    total_episodes = 0
    avail_video_counts: set[int] = set()
    all_unique_eps: set[int] = set()
    all_unique_pairs: set[tuple[int, int]] = set()

    for seed_val, run_name, payload, p in loaded_records:
        meta = payload.get("metadata", {})
        cov = payload["coverage_pct"]
        sts = payload["steps_to_success"]
        timing = payload["inference_time_ms"]
        rew = payload["returned_reward_history"]

        num_episodes = int(payload["num_episodes"])
        eval_budget = int(payload.get("eval_budget", 50))
        num_solved = int(sts["num_solved"])
        total_solved += num_solved
        total_episodes += num_episodes

        if "available_video_episodes" in meta and meta["available_video_episodes"] is not None:
            avail_video_counts.add(int(meta["available_video_episodes"]))

        ep_ids = [int(x) for x in payload.get("episodes_idx", [])]
        start_steps = [int(x) for x in payload.get("start_steps", [])]
        seed_unique_eps = set(ep_ids)
        seed_unique_pairs = set(zip(ep_ids, start_steps)) if len(ep_ids) == len(start_steps) else set()
        all_unique_eps.update(seed_unique_eps)
        all_unique_pairs.update(seed_unique_pairs)

        sr_val = float(payload["success_rate"])
        cov_fin_val = float(cov["final_mean"])
        cov_max_val = float(cov["max_mean"])
        sts_solved_val = float(sts["mean_solved"]) if sts["mean_solved"] is not None else None
        sts_capped_val = float(sts["mean_all_capped"])
        ms_step_val = float(timing["per_env_step_ms"])
        ms_dec_val = float(timing["per_decision_ms_mean"])
        env_ret_val = float(rew["env_return_mean"])
        lat_ret_raw = rew.get("latent_return_mean")
        lat_ret_val = float(lat_ret_raw) if lat_ret_raw is not None else None
        wall_val = float(timing["total_eval_wall_time_sec"])

        per_seed_rows.append(
            {
                "seed": seed_val,
                "run_name": run_name,
                "source_file": p.name,
                "method": meta.get("method"),
                "policy": meta.get("policy"),
                "reward_tag": meta.get("reward_tag"),
                "device": meta.get("device"),
                "num_episodes": num_episodes,
                "num_solved": num_solved,
                "unique_episodes": len(seed_unique_eps),
                "unique_episode_start_pairs": len(seed_unique_pairs),
                "available_video_episodes": meta.get("available_video_episodes"),
                "success_rate": sr_val,
                "coverage_final_pct": cov_fin_val,
                "coverage_max_pct": cov_max_val,
                "steps_to_success_solved": sts_solved_val,
                "steps_to_success_capped": sts_capped_val,
                "inference_per_env_step_ms": ms_step_val,
                "inference_per_decision_ms": ms_dec_val,
                "env_return_mean": env_ret_val,
                "latent_return_mean": lat_ret_val,
                "wall_time_sec": wall_val,
            }
        )

        sr_seeds.append(sr_val)
        cov_fin_seeds.append(cov_fin_val)
        cov_max_seeds.append(cov_max_val)
        if sts_solved_val is not None:
            sts_solved_seeds.append(sts_solved_val)
        sts_capped_seeds.append(sts_capped_val)
        ms_step_seeds.append(ms_step_val)
        ms_dec_seeds.append(ms_dec_val)
        env_ret_seeds.append(env_ret_val)
        if lat_ret_val is not None:
            lat_ret_seeds.append(lat_ret_val)
        wall_seeds.append(wall_val)

        if "episode_successes" in payload and len(payload["episode_successes"]) == num_episodes:
            sr_eps.append([100.0 * _require_finite(x, "episode_success") for x in payload["episode_successes"]])
        if "final_per_episode" in cov and len(cov["final_per_episode"]) == num_episodes:
            cov_fin_eps.append([_require_finite(x, "final_per_episode") for x in cov["final_per_episode"]])
        if "max_per_episode" in cov and len(cov["max_per_episode"]) == num_episodes:
            cov_max_eps.append([_require_finite(x, "max_per_episode") for x in cov["max_per_episode"]])
        if "per_episode" in sts and len(sts["per_episode"]) == num_episodes:
            sts_capped_eps.append(
                [float(x if x is not None else eval_budget) for x in sts["per_episode"]]
            )
        if "env_return_per_episode" in rew and len(rew["env_return_per_episode"]) == num_episodes:
            env_ret_eps.append([_require_finite(x, "env_return_per_episode") for x in rew["env_return_per_episode"]])
        if "latent_return_per_episode" in rew and len(rew["latent_return_per_episode"]) == num_episodes:
            lat_ret_eps.append([_require_finite(x, "latent_return_per_episode") for x in rew["latent_return_per_episode"]])

    sr_summary = _summarize_metric(sr_seeds, sr_eps if len(sr_eps) == len(loaded_records) else None, n_boot, rng_seed)
    sr_summary["total_solved"] = total_solved
    sr_summary["total_episodes"] = total_episodes

    metrics_summary: dict[str, Any] = {
        "success_rate": sr_summary,
        "coverage_final_pct": _summarize_metric(
            cov_fin_seeds, cov_fin_eps if len(cov_fin_eps) == len(loaded_records) else None, n_boot, rng_seed
        ),
        "coverage_max_pct": _summarize_metric(
            cov_max_seeds, cov_max_eps if len(cov_max_eps) == len(loaded_records) else None, n_boot, rng_seed
        ),
        "steps_to_success_solved": (
            _summarize_metric(sts_solved_seeds, None, n_boot, rng_seed) if sts_solved_seeds else None
        ),
        "steps_to_success_capped": _summarize_metric(
            sts_capped_seeds, sts_capped_eps if len(sts_capped_eps) == len(loaded_records) else None, n_boot, rng_seed
        ),
        "inference_per_env_step_ms": _summarize_metric(ms_step_seeds, None, n_boot, rng_seed),
        "inference_per_decision_ms": _summarize_metric(ms_dec_seeds, None, n_boot, rng_seed),
        "env_return_mean": _summarize_metric(
            env_ret_seeds, env_ret_eps if len(env_ret_eps) == len(loaded_records) else None, n_boot, rng_seed
        ),
        "latent_return_mean": (
            _summarize_metric(
                lat_ret_seeds, lat_ret_eps if len(lat_ret_eps) == len(loaded_records) else None, n_boot, rng_seed
            )
            if len(lat_ret_seeds) == len(loaded_records)
            else None
        ),
        "wall_time_sec": _summarize_metric(wall_seeds, None, n_boot, rng_seed),
    }

    return {
        "num_seeds": len(loaded_records),
        "total_episodes": total_episodes,
        "total_solved": total_solved,
        "available_video_episodes": sorted(avail_video_counts),
        "unique_episodes_across_seeds": len(all_unique_eps),
        "unique_episode_start_pairs_across_seeds": len(all_unique_pairs),
        "bootstrap_config": {"n_boot": int(n_boot), "ci": 0.95, "rng_seed": int(rng_seed)},
        "per_seed": per_seed_rows,
        "metrics": metrics_summary,
    }


def _fmt_ci(ci: Sequence[float] | None, decimals: int = 2) -> str:
    if ci is None or len(ci) != 2:
        return "N/A"
    return f"[{ci[0]:.{decimals}f}, {ci[1]:.{decimals}f}]"


def format_markdown_report(summary: dict[str, Any], title: str) -> str:
    """Render a concise Markdown report with per-seed and aggregate tables."""
    lines: list[str] = [f"# {title}", ""]

    avail = summary.get("available_video_episodes", [])
    avail_str = ", ".join(str(x) for x in avail) if avail else "N/A"
    lines.append(
        f"- **Seeds:** {summary['num_seeds']} | **Total Episodes:** {summary['total_episodes']} "
        f"| **Total Solved:** {summary['total_solved']}/{summary['total_episodes']} "
        f"| **Available Video Episodes:** {avail_str} "
        f"| **Unique Episode IDs:** {summary['unique_episodes_across_seeds']} "
        f"| **Unique `(ep, start)` Pairs:** {summary['unique_episode_start_pairs_across_seeds']}"
    )
    lines.append("")
    lines.append("## (a) Per-Seed Results")
    lines.append("")
    lines.append(
        "| Seed | Episodes | Success Rate | Final Cov (%) | Max Cov (%) | "
        "Steps (Solved / Capped) | Latency (ms/step) | Decision (ms) | Env Return | Wall (s) |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for row in summary["per_seed"]:
        sts_solved = f"{row['steps_to_success_solved']:.2f}" if row["steps_to_success_solved"] is not None else "N/A"
        lines.append(
            f"| {row['seed']} "
            f"| {row['num_solved']}/{row['num_episodes']} "
            f"| {row['success_rate']:.2f}% "
            f"| {row['coverage_final_pct']:.2f}% "
            f"| {row['coverage_max_pct']:.2f}% "
            f"| {sts_solved} / {row['steps_to_success_capped']:.2f} "
            f"| {row['inference_per_env_step_ms']:.2f} "
            f"| {row['inference_per_decision_ms']:.1f} "
            f"| {row['env_return_mean']:.2f} "
            f"| {row['wall_time_sec']:.1f} |"
        )

    lines.append("")
    lines.append("## (b) Aggregate Summary (`rliable`-style IQM & 95% Bootstrap CI)")
    lines.append("")
    lines.append(
        "| Metric | Mean ± SD (Seeds) | Seed IQM | 95% Seed-Mean CI | Episode IQM | 95% Stratified Ep-IQM CI |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")

    metric_specs = [
        ("success_rate", "Success Rate (%)", 2),
        ("coverage_final_pct", "Final Coverage (%)", 2),
        ("coverage_max_pct", "Max Coverage (%)", 2),
        ("steps_to_success_solved", "Steps to Success (Solved)", 2),
        ("steps_to_success_capped", "Steps to Success (Capped)", 2),
        ("inference_per_env_step_ms", "Inference Latency (ms/env-step)", 2),
        ("inference_per_decision_ms", "Decision Latency (ms/decision)", 1),
        ("env_return_mean", "Env Return", 2),
        ("latent_return_mean", "Latent Return", 2),
        ("wall_time_sec", "Wall Time / Seed (s)", 1),
    ]

    metrics = summary["metrics"]
    for key, label, dec in metric_specs:
        m = metrics.get(key)
        if key == "latent_return_mean" and m is None:
            continue
        if m is None:
            lines.append(f"| {label} | N/A | N/A | N/A | N/A | N/A |")
            continue
        mean_sd = f"{m['mean']:.{dec}f} ± {m['sample_sd']:.{dec}f}"
        seed_iqm = f"{m['seed_iqm']:.{dec}f}"
        seed_ci = _fmt_ci(m.get("seed_mean_ci95"), dec)
        if "episode_iqm" in m:
            ep_iqm = f"{m['episode_iqm']:.{dec}f}"
            ep_ci = _fmt_ci(m.get("episode_iqm_ci95"), dec)
        else:
            ep_iqm = "—"
            ep_ci = "—"
        lines.append(f"| {label} | {mean_sd} | {seed_iqm} | {seed_ci} | {ep_iqm} | {ep_ci} |")

    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize multi-seed unified Push-T evaluation JSONs.")
    parser.add_argument("--input-dir", required=True, help="Directory containing evaluation JSON files")
    parser.add_argument("--pattern", default="cjepa_*_s[0-9].json", help="Glob pattern to match JSON filenames")
    parser.add_argument("--out-json", required=True, help="Output path for machine-readable summary JSON")
    parser.add_argument("--out-md", required=True, help="Output path for Markdown summary table")
    parser.add_argument("--title", default="Unified Push-T Evaluation Summary", help="Markdown report title")
    parser.add_argument("--n-boot", type=int, default=5000, help="Number of bootstrap replicates")
    parser.add_argument("--rng-seed", type=int, default=42, help="Bootstrap RNG seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {in_dir}")

    matched = sorted(p for p in in_dir.iterdir() if p.is_file() and fnmatch.fnmatch(p.name, args.pattern))
    if not matched:
        raise FileNotFoundError(f"No files matching '{args.pattern}' in {in_dir}")

    summary = summarize_eval_files(matched, n_boot=args.n_boot, rng_seed=args.rng_seed)
    md_text = format_markdown_report(summary, title=args.title)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    print(md_text)


if __name__ == "__main__":
    main()
