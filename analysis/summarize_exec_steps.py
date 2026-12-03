#!/usr/bin/env python3
"""Pure-Python stdlib aggregator for closed-loop exec_steps ablation ({1, 2, 5})."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.summarize_eval import compute_iqm, stratified_bootstrap_ci, summarize_eval_files


def _summarize_group(paths: list[Path]) -> dict[str, Any]:
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing eval JSON: {p}")
    agg = summarize_eval_files(paths, n_boot=3000, rng_seed=42)
    payloads = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    ov_rows = [
        [
            float(m) - float(f)
            for m, f in zip(p["coverage_pct"]["max_per_episode"], p["coverage_pct"]["final_per_episode"])
        ]
        for p in payloads
    ]
    ov_flat = [x for r in ov_rows for x in r]
    ov_iqm, ov_lo, ov_hi = stratified_bootstrap_ci(ov_rows, compute_iqm, n_boot=3000, rng_seed=43)

    met = agg["metrics"]
    return {
        "num_seeds": agg["num_seeds"],
        "total_episodes": agg["total_episodes"],
        "success_rate_mean": float(met["success_rate"]["mean"]),
        "success_rate_sd": float(met["success_rate"]["sample_sd"]),
        "success_rate_iqm": float(met["success_rate"]["seed_iqm"]),
        "success_rate_ci95": met["success_rate"]["seed_mean_ci95"],
        "final_cov_mean": float(met["coverage_final_pct"]["mean"]),
        "final_cov_sd": float(met["coverage_final_pct"]["sample_sd"]),
        "final_cov_iqm": float(met["coverage_final_pct"]["episode_iqm"]),
        "final_cov_ci95": met["coverage_final_pct"]["episode_iqm_ci95"],
        "max_cov_mean": float(met["coverage_max_pct"]["mean"]),
        "max_cov_iqm": float(met["coverage_max_pct"]["episode_iqm"]),
        "overshoot_mean": float(statistics.fmean(ov_flat)),
        "overshoot_iqm": float(ov_iqm),
        "overshoot_ci95": [float(ov_lo), float(ov_hi)],
        "steps_solved_mean": float(met["steps_to_success_solved"]["mean"]),
        "steps_capped_mean": float(met["steps_to_success_capped"]["mean"]),
        "latency_ms_mean": float(met["inference_per_env_step_ms"]["mean"]),
        "latency_ms_sd": float(met["inference_per_env_step_ms"]["sample_sd"]),
        "decision_ms_mean": float(met["inference_per_decision_ms"]["mean"]),
        "env_return_mean": float(met["env_return_mean"]["mean"]),
        "latent_return_mean": (
            float(met["latent_return_mean"]["mean"]) if met.get("latent_return_mean") is not None else None
        ),
    }


def summarize_exec_steps_ablation(
    results_root: Path,
    exec_eval_dir: Path,
    exec_values: tuple[int, ...] = (1, 2, 5),
) -> dict[str, Any]:
    cem_paths = [results_root / "week1" / f"cjepa_cem_pusht_l2_s{s}.json" for s in range(5)]
    cem_ref = _summarize_group(cem_paths)

    methods: dict[str, dict[str, Any]] = {"ac_is_h3": {}, "ac_uni_h3": {}}
    for ex in exec_values:
        if ex == 1:
            is_paths = [results_root / "week3" / "cjepa_ac_pusht_isdist_s0.json"] + [
                results_root / "week4" / f"cjepa_ac_pusht_isdist_s{s}.json" for s in range(1, 5)
            ]
            uni_paths = [results_root / "week4" / f"cjepa_ac_pusht_uniform_s{s}.json" for s in range(5)]
        else:
            is_paths = [exec_eval_dir / f"cjepa_ac_pusht_isdist_exec{ex}_s{s}.json" for s in range(5)]
            uni_paths = [exec_eval_dir / f"cjepa_ac_pusht_uniform_exec{ex}_s{s}.json" for s in range(5)]
        methods["ac_is_h3"][str(ex)] = _summarize_group(is_paths)
        methods["ac_uni_h3"][str(ex)] = _summarize_group(uni_paths)

    return {
        "exec_steps_values": list(exec_values),
        "cem_reference": cem_ref,
        "methods": methods,
    }


def format_exec_steps_markdown(summary: dict[str, Any]) -> str:
    cem = summary["cem_reference"]
    lines = [
        "# Week 5 Closed-Loop Control Frequency Ablation (`exec_steps ∈ {1, 2, 5}`)",
        "",
        f"- **CEM Baseline (`PushT_CEM`):** SR `{cem['success_rate_mean']:.2f} ± {cem['success_rate_sd']:.2f}%`, Final Cov `{cem['final_cov_mean']:.2f}%` (Ep IQM `{cem['final_cov_iqm']:.2f}%`), Overshoot `{cem['overshoot_mean']:.2f}%`, Latency `{cem['latency_ms_mean']:.2f} ms/env-step`.",
        "",
        "| Method | `exec_steps` | SR Mean ± SD (%) | Final Cov Mean (Ep IQM) | Max Cov Mean | Overshoot Mean | Steps (Solved / Capped) | Latency (ms/step) | Env Return |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mkey, lbl in (("ac_is_h3", "PushT_AC (r_IS-dist, H=3)"), ("ac_uni_h3", "PushT_AC (uniform, H=3)")):
        for ex in summary["exec_steps_values"]:
            r = summary["methods"][mkey][str(ex)]
            lines.append(
                f"| {lbl} | {ex} | {r['success_rate_mean']:.2f} ± {r['success_rate_sd']:.2f}% "
                f"| {r['final_cov_mean']:.2f}% ({r['final_cov_iqm']:.2f}%) "
                f"| {r['max_cov_mean']:.2f}% | {r['overshoot_mean']:.2f}% "
                f"| {r['steps_solved_mean']:.2f} / {r['steps_capped_mean']:.2f} "
                f"| {r['latency_ms_mean']:.2f} ms | {r['env_return_mean']:.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize exec_steps ablation JSONs.")
    parser.add_argument("--results-root", default="results", help="Root results directory with week1/week3/week4")
    parser.add_argument("--exec-eval-dir", required=True, help="Directory containing exec{2,5} eval JSONs")
    parser.add_argument("--out-json", required=True, help="Output summary JSON path")
    parser.add_argument("--out-md", required=True, help="Output Markdown table path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = summarize_exec_steps_ablation(Path(args.results_root), Path(args.exec_eval_dir))
    md = format_exec_steps_markdown(summary)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
