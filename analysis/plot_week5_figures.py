#!/usr/bin/env python3
"""Publication-grade figure generator for Group G23 Week 5 (Causal-JEPA Push-T).

Generates 300-DPI PNG + vector PDF figures directly from week5_master_stats.json
(and optional exec_steps_ablation_summary.json):
  - fig1_rliable_main_comparison.{png,pdf}
  - fig2_pareto_latency_performance.{png,pdf}
  - fig3_coverage_and_reward_trajectories.{png,pdf}
  - fig4_training_curves_imagination_effect.{png,pdf}
  - fig5_failure_and_outlier_diagnostics.{png,pdf}
  - fig9_closed_loop_exec_steps_ablation.{png,pdf} (when --exec-steps-json given)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

METHOD_ORDER = ["cem", "ac_is_h3", "ac_uni_h3", "ac_is_h0", "ac_uni_h0"]

SHORT_LABELS: dict[str, str] = {
    "cem": "PushT_CEM (L2, Open-Loop)",
    "ac_is_h3": "PushT_AC (r_IS-dist, H=3)",
    "ac_uni_h3": "PushT_AC (uniform, H=3)",
    "ac_is_h0": "PushT_AC (r_IS-dist, H=0)",
    "ac_uni_h0": "PushT_AC (uniform, H=0)",
}

COMPACT_LABELS: dict[str, str] = {
    "cem": "CEM (L2)",
    "ac_is_h3": "AC r_IS (H=3)",
    "ac_uni_h3": "AC Unif (H=3)",
    "ac_is_h0": "AC r_IS (H=0)",
    "ac_uni_h0": "AC Unif (H=0)",
}

PALETTE: dict[str, str] = {
    "cem": "#0072B2",       # Okabe-Ito Blue
    "ac_is_h3": "#D55E00",  # Okabe-Ito Vermilion
    "ac_uni_h3": "#009E73", # Okabe-Ito Bluish Green / Teal
    "ac_is_h0": "#E69F00",  # Okabe-Ito Orange
    "ac_uni_h0": "#CC79A7", # Okabe-Ito Reddish Purple
}

LINESTYLES: dict[str, str] = {
    "cem": "-",
    "ac_is_h3": "-",
    "ac_uni_h3": "-",
    "ac_is_h0": "--",
    "ac_uni_h0": "--",
}

MARKERS: dict[str, str] = {
    "cem": "s",
    "ac_is_h3": "o",
    "ac_uni_h3": "^",
    "ac_is_h0": "D",
    "ac_uni_h0": "v",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_dir / f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(str(out_dir / f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig1_rliable_main(stats: dict[str, Any], out_dir: Path) -> None:
    """4-panel rliable-style comparison: SR, Final/Max Cov IQM, Steps, & P(X>Y)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    methods = list(reversed(METHOD_ORDER))  # Top-to-bottom: CEM first
    y_pos = np.arange(len(methods))

    # (a) Success Rate (%) — Seed Mean + 95% Seed CI + per-seed scatter
    ax = axes[0, 0]
    for idx, m in enumerate(methods):
        md = stats["methods"][m]
        sr = md["summary"]["metrics"]["success_rate"]
        mean = sr["mean"]
        lo, hi = sr["seed_mean_ci95"]
        c = PALETTE[m]
        ax.errorbar(
            mean,
            idx,
            xerr=[[max(0.0, mean - lo)], [max(0.0, hi - mean)]],
            fmt=MARKERS[m],
            color=c,
            ecolor=c,
            elinewidth=2.4,
            capsize=5,
            markersize=8,
            zorder=4,
        )
        per_seed_sr = [row["success_rate"] for row in md["summary"]["per_seed"]]
        rng = np.random.default_rng(100 + idx)
        jitter = rng.uniform(-0.14, 0.14, size=len(per_seed_sr))
        ax.scatter(per_seed_sr, np.full(len(per_seed_sr), idx) + jitter, color=c, alpha=0.55, s=26, zorder=3)
        ax.text(min(hi + 1.2, 95.0), idx + 0.16, f"{mean:.1f}%", color=c, fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([SHORT_LABELS[m] for m in methods])
    ax.set_xlim(32, 102)
    ax.set_xlabel("Success Rate (%) — Seed Mean & 95% Bootstrap CI")
    ax.set_title("(a) Success Rate (%)")

    # (b) Block Coverage (%): Final Coverage Ep IQM [95% CI] paired with Max Coverage Ep IQM
    ax = axes[0, 1]
    for idx, m in enumerate(methods):
        met = stats["methods"][m]["summary"]["metrics"]
        cf = met["coverage_final_pct"]
        cm = met["coverage_max_pct"]
        c = PALETTE[m]
        cf_iqm = cf["episode_iqm"]
        cf_lo, cf_hi = cf["episode_iqm_ci95"]
        cm_iqm = cm["episode_iqm"]
        ax.plot([cf_iqm, cm_iqm], [idx, idx], color=c, lw=1.8, alpha=0.45, zorder=2)
        ax.errorbar(
            cf_iqm,
            idx,
            xerr=[[max(0.0, cf_iqm - cf_lo)], [max(0.0, cf_hi - cf_iqm)]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=2.4,
            capsize=5,
            markersize=7.5,
            zorder=4,
            label="Final Cov Ep IQM ± 95% CI" if idx == len(methods) - 1 else None,
        )
        ax.scatter(
            [cm_iqm],
            [idx],
            marker="D",
            facecolors="white",
            edgecolors=c,
            linewidths=1.8,
            s=55,
            zorder=5,
            label="Max Cov Ep IQM (Overshoot Gap)" if idx == len(methods) - 1 else None,
        )
        ov = cm_iqm - cf_iqm
        ax.text(cm_iqm + 0.9, idx, f"Δ={ov:.1f}%", va="center", fontsize=8.5, color="#333333")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(["" for _ in methods])
    ax.set_xlim(34, 99)
    ax.set_xlabel("Block Coverage (%) — Stratified Episode IQM")
    ax.set_title("(b) Final vs. Max Coverage IQM (Overshoot Gap)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    # (c) Steps to Success: Solved Mean & Capped(50) Ep IQM
    ax = axes[1, 0]
    for idx, m in enumerate(methods):
        met = stats["methods"][m]["summary"]["metrics"]
        st_s = met["steps_to_success_solved"]
        st_c = met["steps_to_success_capped"]
        c = PALETTE[m]
        s_m = st_s["mean"]
        s_lo, s_hi = st_s["seed_mean_ci95"]
        c_iqm = st_c["episode_iqm"]
        c_lo, c_hi = st_c["episode_iqm_ci95"]
        ax.errorbar(
            s_m,
            idx + 0.13,
            xerr=[[max(0.0, s_m - s_lo)], [max(0.0, s_hi - s_m)]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=2.2,
            capsize=4,
            markersize=7,
            label="Solved-Only Mean ± 95% CI" if idx == len(methods) - 1 else None,
        )
        ax.errorbar(
            c_iqm,
            idx - 0.13,
            xerr=[[max(0.0, c_iqm - c_lo)], [max(0.0, c_hi - c_iqm)]],
            fmt="s",
            mfc="white",
            mec=c,
            ecolor=c,
            elinewidth=1.8,
            ls="--",
            capsize=4,
            markersize=6.5,
            label="All Capped(50) Ep IQM ± 95% CI" if idx == len(methods) - 1 else None,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([SHORT_LABELS[m] for m in methods])
    ax.set_xlim(9, 43)
    ax.set_xlabel("Environment Steps to Goal (Lower is Faster)")
    ax.set_title("(c) Steps to Success (Solved vs. Capped)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # (d) rliable Probability of Improvement P(X > Y)
    ax = axes[1, 1]
    pair_specs = [
        ("ac_uni_h3_vs_cem", "AC Unif (H=3) > CEM"),
        ("ac_is_h3_vs_cem", "AC r_IS (H=3) > CEM"),
        ("ac_is_h3_vs_ac_uni_h3", "AC r_IS (H=3) > AC Unif (H=3)"),
        ("ac_is_h3_vs_ac_is_h0", "AC r_IS (H=3) > AC r_IS (H=0)"),
        ("ac_uni_h3_vs_ac_uni_h0", "AC Unif (H=3) > AC Unif (H=0)"),
    ]
    py = np.arange(len(pair_specs))[::-1]
    ax.axvline(0.5, color="#444444", linestyle=":", linewidth=1.4, zorder=1)
    for row_i, (pkey, label) in zip(py, pair_specs):
        p = stats["pairwise"][pkey]
        p_cov = p["final_coverage_pct"]["prob_improvement"]
        p_sr = p["success_rate_pct"]["prob_improvement"]
        ax.errorbar(
            p_cov["prob"],
            row_i + 0.13,
            xerr=[[max(0.0, p_cov["prob"] - p_cov["ci95"][0])], [max(0.0, p_cov["ci95"][1] - p_cov["prob"])]],
            fmt="o",
            color="#009E73",
            ecolor="#009E73",
            elinewidth=2.2,
            capsize=4,
            markersize=7,
            label="Final Coverage P(X > Y)" if row_i == py[0] else None,
        )
        ax.errorbar(
            p_sr["prob"],
            row_i - 0.13,
            xerr=[[max(0.0, p_sr["prob"] - p_sr["ci95"][0])], [max(0.0, p_sr["ci95"][1] - p_sr["prob"])]],
            fmt="^",
            color="#0072B2",
            ecolor="#0072B2",
            elinewidth=2.0,
            capsize=4,
            markersize=7,
            label="Success Rate P(X > Y)" if row_i == py[0] else None,
        )
        ax.text(p_cov["prob"], row_i + 0.23, f"{p_cov['prob']:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#007052")
    ax.set_yticks(py)
    ax.set_yticklabels([lbl for _, lbl in pair_specs])
    ax.set_xlim(0.28, 0.90)
    ax.set_ylim(-0.6, len(pair_specs) - 0.35)
    ax.set_xlabel("Probability of Improvement P(X > Y) [95% Stratified CI]")
    ax.set_title("(d) rliable Probability of Improvement")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.suptitle("Group G23 Push-T Evaluation: rliable IQM, Steps, & Probability of Improvement (50 Paired Eps/Seed)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, out_dir, "fig1_rliable_main_comparison")


def plot_fig2_pareto_latency(stats: dict[str, Any], out_dir: Path) -> None:
    """2-panel Pareto frontier of performance vs log-scale inference latency."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    panels = [
        ("success_rate", "Success Rate (%)", "seed_mean_ci95", "(a) Success Rate vs. Inference Latency", (42, 86)),
        ("coverage_final_pct", "Final Block Coverage (%)", "seed_mean_ci95", "(b) Final Coverage vs. Inference Latency", (43, 84)),
    ]

    cem_lat = stats["methods"]["cem"]["summary"]["metrics"]["inference_per_env_step_ms"]["mean"]
    ac_uni_lat = stats["methods"]["ac_uni_h3"]["summary"]["metrics"]["inference_per_env_step_ms"]["mean"]

    for ax, (metric_key, ylabel, ci_key, title, ylim) in zip(axes, panels):
        pareto_pts = []
        for m in METHOD_ORDER:
            met = stats["methods"][m]["summary"]["metrics"]
            lat_m = met["inference_per_env_step_ms"]["mean"]
            lat_sd = met["inference_per_env_step_ms"]["sample_sd"]
            y_m = met[metric_key]["mean"]
            y_lo, y_hi = met[metric_key][ci_key]
            c = PALETTE[m]
            ax.errorbar(
                lat_m,
                y_m,
                xerr=lat_sd,
                yerr=[[max(0.0, y_m - y_lo)], [max(0.0, y_hi - y_m)]],
                fmt=MARKERS[m],
                color=c,
                ecolor=c,
                elinewidth=2.0,
                capsize=4,
                markersize=9,
                label=SHORT_LABELS[m],
                zorder=4,
            )
            pareto_pts.append((lat_m, y_m, m))

        # Highlight speedup arrow between CEM and AC_UNI_H3
        y_ac = stats["methods"]["ac_uni_h3"]["summary"]["metrics"][metric_key]["mean"]
        y_cem = stats["methods"]["cem"]["summary"]["metrics"][metric_key]["mean"]
        arrow_y = min(y_ac, y_cem) - 3.5 if metric_key == "success_rate" else y_cem - 4.0
        ax.annotate(
            "",
            xy=(ac_uni_lat * 1.15, arrow_y),
            xytext=(cem_lat * 0.85, arrow_y),
            arrowprops=dict(arrowstyle="->", color="#222222", lw=1.8),
        )
        speedup = cem_lat / max(ac_uni_lat, 1e-6)
        ax.text(
            np.sqrt(ac_uni_lat * cem_lat),
            arrow_y - 2.3,
            f"~{speedup:.0f}x faster/step\n(25 ms vs 94.9 s/decision)",
            ha="center",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
        )

        # Pareto frontier line across non-dominated methods (fastest AC_IS_H3 -> AC_UNI_H3 -> CEM if higher)
        pareto_pts.sort(key=lambda t: t[0])
        frontier = []
        best_y = -1e9
        for lx, ly, lm in pareto_pts:
            if ly > best_y:
                frontier.append((lx, ly))
                best_y = ly
        if len(frontier) >= 2:
            fx, fy = zip(*frontier)
            ax.plot(fx, fy, color="#555555", linestyle=":", linewidth=1.5, zorder=2, label="Pareto Frontier")

        ax.set_xscale("log")
        ax.set_xlim(3.5, 1900)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Inference Latency (ms / env-step, log scale, CUDA-synced T4)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, frameon=True)
    fig.suptitle("Speed-Performance Pareto Trade-Off: Closed-Loop PushT_AC vs. Open-Loop PushT_CEM")
    fig.tight_layout(rect=[0, 0, 1, 0.83])
    _save_fig(fig, out_dir, "fig2_pareto_latency_performance")


def plot_fig3_trajectories(stats: dict[str, Any], out_dir: Path) -> None:
    """2-panel temporal coverage curves and steps-to-success empirical CDF."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # (a) Coverage_pct(t) over steps t=1..50
    ax = axes[0]
    ax.axvline(25, color="#444444", linestyle=":", linewidth=1.5, zorder=1)
    ax.text(25.6, 44.5, "CEM replan\nboundary (t=25)", fontsize=8.5, color="#333333")
    for m in METHOD_ORDER:
        rc = stats["methods"][m]["rollout_curves"]
        steps = np.asarray(rc["steps"], dtype=float)
        mean_c = np.asarray(rc["coverage_pct"]["mean"], dtype=float)
        sd_c = np.asarray(rc["coverage_pct"]["sd"], dtype=float)
        c = PALETTE[m]
        ax.plot(steps, mean_c, color=c, linestyle=LINESTYLES[m], linewidth=2.3, label=SHORT_LABELS[m])
        ax.fill_between(steps, mean_c - sd_c, mean_c + sd_c, color=c, alpha=0.14)
    ax.set_xlim(1, 50)
    ax.set_ylim(40, 82)
    ax.set_xlabel("Evaluation Rollout Step t")
    ax.set_ylabel("Mean Block Coverage (%) ± 1 Seed SD")
    ax.set_title("(a) Temporal Block Coverage Stability")

    # (b) Empirical CDF of Steps to Success
    ax = axes[1]
    for m in METHOD_ORDER:
        sc = stats["methods"][m]["steps_cdf"]
        steps = np.asarray(sc["steps"], dtype=float)
        cdf = np.asarray(sc["cdf_pct_mean"], dtype=float)
        sd = np.asarray(sc["cdf_pct_sd"], dtype=float)
        c = PALETTE[m]
        ax.plot(steps, cdf, color=c, linestyle=LINESTYLES[m], linewidth=2.3, label=SHORT_LABELS[m])
        ax.fill_between(steps, np.clip(cdf - sd, 0, 100), np.clip(cdf + sd, 0, 100), color=c, alpha=0.12)
    ax.set_xlim(1, 50)
    ax.set_ylim(0, 90)
    ax.set_xlabel("Steps to Success Threshold t")
    ax.set_ylabel("Cumulative Episodes Solved (% ± 1 Seed SD)")
    ax.set_title("(b) Empirical CDF of Time-to-Success")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, frameon=True)
    fig.suptitle("Closed-Loop Reaction Speed & Post-Solution Hold vs. Open-Loop CEM Overshoot")
    fig.tight_layout(rect=[0, 0, 1, 0.83])
    _save_fig(fig, out_dir, "fig3_coverage_and_reward_trajectories")


def plot_fig4_training_curves(stats: dict[str, Any], out_dir: Path) -> None:
    """4-panel training dynamics comparing H=3 imagination vs H=0 offline."""
    ac_methods = ["ac_is_h3", "ac_uni_h3", "ac_is_h0", "ac_uni_h0"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))

    # (a) Validation Action MSE (exposes offline overfitting)
    ax = axes[0, 0]
    for m in ac_methods:
        td = stats["methods"][m]["training_dynamics"]
        vc = td["val_curves"]
        xs = np.asarray(vc["steps"], dtype=float) / 1000.0
        ym = np.asarray(vc["val/action_mse"]["mean"], dtype=float)
        ys = np.asarray(vc["val/action_mse"]["sd"], dtype=float)
        c = PALETTE[m]
        ax.plot(xs, ym, color=c, linestyle=LINESTYLES[m], lw=2.2, label=SHORT_LABELS[m])
        ax.fill_between(xs, ym - ys, ym + ys, color=c, alpha=0.13)
    ax.set_xlabel("Training Gradient Steps (×1,000)")
    ax.set_ylabel("Held-Out Val Action MSE")
    ax.set_title("(a) Offline Policy Overfitting Prevented by H=3 Imagination")

    # (b) Periodic Eval Success Rate (%) & Final Coverage (%)
    ax = axes[0, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    for m in ac_methods:
        ec = stats["methods"][m]["training_dynamics"]["periodic_eval_curves"]
        xs = np.asarray(ec["steps"], dtype=float) / 1000.0
        sr = np.asarray(ec["eval/success_rate"]["mean"], dtype=float)
        sr_sd = np.asarray(ec["eval/success_rate"]["sd"], dtype=float)
        cf = np.asarray(ec["eval/coverage_final"]["mean"], dtype=float)
        c = PALETTE[m]
        ax.errorbar(xs, sr, yerr=sr_sd, color=c, linestyle="-", marker=MARKERS[m], markersize=6.5, lw=2.0, capsize=3)
        ax2.plot(xs, cf, color=c, linestyle=":", marker="x", markersize=5.5, lw=1.6, alpha=0.8)
    ax.plot([], [], color="#222222", ls="-", lw=2.0, label="Solid: Periodic Eval SR (%)")
    ax.plot([], [], color="#222222", ls=":", lw=1.8, label="Dotted: Periodic Final Cov (%)")
    ax.set_xlabel("Training Gradient Steps (×1,000)")
    ax.set_ylabel("Periodic 12-Ep Eval Success Rate (%)")
    ax2.set_ylabel("Periodic Final Coverage (%)", color="#444444")
    ax.set_ylim(15, 96)
    ax2.set_ylim(25, 96)
    ax.set_title("(b) Online Periodic Evaluation Across Training")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # (c) Q_real mean & Critic Loss
    ax = axes[1, 0]
    ax_c = ax.twinx()
    ax_c.spines["top"].set_visible(False)
    for m in ac_methods:
        tc = stats["methods"][m]["training_dynamics"]["train_curves"]
        xs = np.asarray(tc["steps"], dtype=float) / 1000.0
        qm = np.asarray(tc["q_real_mean"]["mean"], dtype=float)
        cl = np.asarray(tc["critic_loss"]["mean"], dtype=float)
        c = PALETTE[m]
        ax.plot(xs, qm, color=c, linestyle="-", lw=2.0)
        ax_c.plot(xs, cl, color=c, linestyle=":", lw=1.7, alpha=0.85)
    ax.axvline(10.0, color="#666666", linestyle="--", lw=1.2)
    ax.text(11.8, -14.2, "Imag warmup\nends (10k)", fontsize=8.3, color="#444444")
    ax.plot([], [], color="#222222", ls="-", lw=2.0, label="Solid: Mean Q_real")
    ax.plot([], [], color="#222222", ls=":", lw=1.8, label="Dotted: Critic Huber Loss")
    ax.set_xlabel("Training Gradient Steps (×1,000)")
    ax.set_ylabel("Mean Critic Q_real")
    ax_c.set_ylabel("Total Critic Loss", color="#444444")
    ax.set_title("(c) Critic Value Convergence & Stability")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # (d) BC Loss & Action Saturation (%)
    ax = axes[1, 1]
    ax_s = ax.twinx()
    ax_s.spines["top"].set_visible(False)
    for m in ac_methods:
        tc = stats["methods"][m]["training_dynamics"]["train_curves"]
        xs = np.asarray(tc["steps"], dtype=float) / 1000.0
        bc = np.asarray(tc["bc_loss"]["mean"], dtype=float)
        sat = 100.0 * np.asarray(tc["action_sat_frac"]["mean"], dtype=float)
        c = PALETTE[m]
        ax.plot(xs, bc, color=c, linestyle="-", lw=2.0)
        ax_s.plot(xs, sat, color=c, linestyle=":", lw=1.7, alpha=0.85)
    ax.plot([], [], color="#222222", ls="-", lw=2.0, label="Solid: Masked HER BC Loss")
    ax.plot([], [], color="#222222", ls=":", lw=1.8, label="Dotted: Action Sat (%)")
    ax.set_xlabel("Training Gradient Steps (×1,000)")
    ax.set_ylabel("Actor BC Loss")
    ax_s.set_ylabel("Action Saturation (%)", color="#444444")
    ax_s.set_ylim(0, 6.0)
    ax.set_title("(d) Behavior Cloning Regularization & Bounded Actions")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=True)
    fig.suptitle("PushT_AC Training Dynamics: How C-JEPA Imagination (H=3) Prevents Offline Collapse")
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    _save_fig(fig, out_dir, "fig4_training_curves_imagination_effect")


def plot_fig5_failure_and_outliers(stats: dict[str, Any], out_dir: Path) -> None:
    """4-panel failure taxonomy, overshoot, env_return tails, and start_step slices."""
    fig = plt.figure(figsize=(14.8, 9.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    # (a) Paired McNemar Outcomes
    ax = fig.add_subplot(gs[0, 0])
    pair_specs = [
        ("ac_is_h3_vs_cem", "AC r_IS\nvs CEM\n(N=250)"),
        ("ac_uni_h3_vs_cem", "AC Unif\nvs CEM\n(N=250)"),
        ("ac_is_h3_vs_ac_uni_h3", "AC r_IS\nvs Unif\n(N=250)"),
        ("ac_is_h3_vs_ac_is_h0", "r_IS\nH=3 vs H=0\n(N=150)"),
        ("ac_uni_h3_vs_ac_uni_h0", "Unif\nH=3 vs H=0\n(N=150)"),
    ]
    x = np.arange(len(pair_specs))
    both_v, oa_v, ob_v, nei_v, pvals = [], [], [], [], []
    for pkey, _ in pair_specs:
        mc = stats["pairwise"][pkey]["mcnemar_success"]
        n = float(mc["n"])
        both_v.append(100.0 * mc["both"] / n)
        oa_v.append(100.0 * mc["only_a"] / n)
        ob_v.append(100.0 * mc["only_b"] / n)
        nei_v.append(100.0 * mc["neither"] / n)
        pvals.append(mc["p_value"])

    both_a = np.asarray(both_v)
    oa_a = np.asarray(oa_v)
    ob_a = np.asarray(ob_v)
    nei_a = np.asarray(nei_v)
    ax.bar(x, both_a, color="#2b8cbe", label="Both Solve")
    ax.bar(x, oa_a, bottom=both_a, color="#009E73", label="Only A Solves")
    ax.bar(x, ob_a, bottom=both_a + oa_a, color="#E69F00", label="Only B Solves")
    ax.bar(x, nei_a, bottom=both_a + oa_a + ob_a, color="#BBBBBB", label="Neither Solves")
    for xi, pv, oa_i, ob_i, b_i in zip(x, pvals, oa_a, ob_a, both_a):
        p_str = f"p={pv:.1e}" if pv < 1e-3 else f"p={pv:.2f}"
        ax.text(xi, 102.0, p_str, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        if oa_i >= 7.0:
            ax.text(xi, b_i + 0.5 * oa_i, f"{oa_i:.0f}%", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        if ob_i >= 7.0:
            ax.text(xi, b_i + oa_i + 0.5 * ob_i, f"{ob_i:.0f}%", ha="center", va="center", fontsize=8, color="black", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in pair_specs], fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Paired Episodes (%)")
    ax.set_title("(a) Paired Episode Outcomes & Exact McNemar Tests")
    ax.legend(loc="lower right", ncol=2, fontsize=8, frameon=True, framealpha=0.92)

    # (b) Overshoot (Max Cov - Final Cov) on Solved vs Failed
    ax = fig.add_subplot(gs[0, 1])
    xm = np.arange(len(METHOD_ORDER))
    w = 0.27
    ov_all = [stats["methods"][m]["overshoot"]["all"]["mean"] for m in METHOD_ORDER]
    ov_sol = [stats["methods"][m]["overshoot"]["solved"]["mean"] for m in METHOD_ORDER]
    ov_fail = [stats["methods"][m]["overshoot"]["failed"]["mean"] for m in METHOD_ORDER]
    ax.bar(xm - w, ov_all, width=w, color="#4C78A8", label="All Episodes")
    ax.bar(xm, ov_sol, width=w, color="#009E73", label="Solved Episodes")
    ax.bar(xm + w, ov_fail, width=w, color="#D55E00", label="Failed Episodes")
    for xi, a_v, s_v, f_v in zip(xm, ov_all, ov_sol, ov_fail):
        ax.text(xi - w, a_v + 0.7, f"{a_v:.1f}", ha="center", fontsize=8)
        ax.text(xi, s_v + 0.7, f"{s_v:.1f}", ha="center", fontsize=8)
        ax.text(xi + w, f_v + 0.7, f"{f_v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xm)
    ax.set_xticklabels([COMPACT_LABELS[m] for m in METHOD_ORDER], fontsize=8.5)
    ax.set_ylim(0, 48)
    ax.set_ylabel("Coverage Drop: Max − Final (%)")
    ax.set_title("(b) Post-Peak Overshoot Breakdown (Lower is Better)")
    ax.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True)

    # (c) Env Return Tail Distribution (showing catastrophic < -20k drift episodes)
    ax = fig.add_subplot(gs[1, 0])
    ym = np.arange(len(METHOD_ORDER))[::-1]
    ax.axvline(-20000.0, color="#B22222", linestyle="--", lw=1.6)
    ax.text(-20000.0, len(METHOD_ORDER) - 0.35, "Catastrophic (-20k)", color="#B22222", fontsize=8.5, fontweight="bold", ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#B22222", alpha=0.9))
    for row_i, m in zip(ym, METHOD_ORDER):
        md = stats["methods"][m]
        rets = np.asarray([v for row in md["raw"]["env_return_per_episode"] for v in row], dtype=float)
        c = PALETTE[m]
        rng = np.random.default_rng(200 + row_i)
        jitter = rng.uniform(-0.18, 0.18, size=len(rets))
        ax.scatter(rets, np.full(len(rets), row_i) + jitter, color=c, alpha=0.35, s=16, zorder=2)
        med = float(np.median(rets))
        ax.scatter([med], [row_i], color="black", marker="|", s=220, linewidths=2.5, zorder=4)
        n_cat = md["env_return_tail"]["catastrophic_count"]
        ax.text(-150000.0, row_i, f"cat={n_cat}/{len(rets)}", fontsize=8.5, fontweight="bold", color=c, va="center")
    ax.set_xscale("symlog", linthresh=2000.0)
    ax.set_xlim(-165000.0, -1900.0)
    ax.set_ylim(-0.6, len(METHOD_ORDER) - 0.05)
    ax.set_xticks([-60000, -40000, -20000, -10000, -5000, -2500])
    ax.set_xticklabels(["-60k", "-40k", "-20k", "-10k", "-5k", "-2.5k"])
    ax.set_yticks(ym)
    ax.set_yticklabels([COMPACT_LABELS[m] for m in METHOD_ORDER])
    ax.set_xlabel("Episode Environment Return (symlog scale; black bar = median)")
    ax.set_title("(c) Env Return Tail Risk & Catastrophic Drift Outliers")

    # (d) Start-Step (t0) Difficulty Slices & Catastrophic Counts
    ax = fig.add_subplot(gs[1, 1])
    buckets = ["early_lt35", "mid_35_64", "late_ge65"]
    bucket_labels = ["Early (t0 < 35)", "Mid (35 ≤ t0 < 65)", "Late (t0 ≥ 65)"]
    xb = np.arange(len(buckets))
    focus_methods = ["cem", "ac_is_h3", "ac_uni_h3"]
    wb = 0.25
    for mi, m in enumerate(focus_methods):
        sl = stats["methods"][m]["start_step_slices"]
        srs = [sl[b]["success_rate"] for b in buckets]
        cats = [sl[b]["catastrophic_count"] for b in buckets]
        offs = (mi - 1.0) * wb
        bars = ax.bar(xb + offs, srs, width=wb, color=PALETTE[m], label=COMPACT_LABELS[m])
        for bar, sr_v, cat_n in zip(bars, srs, cats):
            txt = f"{sr_v:.0f}%" if cat_n == 0 else f"{sr_v:.0f}%\n({cat_n} cat)"
            ax.text(bar.get_x() + bar.get_width() / 2.0, sr_v + 1.5, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold" if cat_n > 0 else "normal")
    ax.set_xticks(xb)
    ax.set_xticklabels(bucket_labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("(d) Performance & Catastrophic Outliers by Horizon Distance (t0)")
    ax.legend(loc="upper right", frameon=True)

    fig.suptitle("Group G23 Failure Mode Diagnostics: Paired Outcomes, Overshoot, Tail Drift, & t0 Slices")
    _save_fig(fig, out_dir, "fig5_failure_and_outlier_diagnostics")


def plot_fig9_exec_steps(exec_json_path: Path, out_dir: Path) -> None:
    """2-panel closed-loop action frequency ablation (exec_steps in {1, 2, 5})."""
    data = json.loads(exec_json_path.read_text(encoding="utf-8"))
    exec_vals = [int(x) for x in data["exec_steps_values"]]
    cem_ref = data["cem_reference"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    method_cfg = [
        ("ac_is_h3", "PushT_AC (r_IS-dist, H=3)", PALETTE["ac_is_h3"], "o"),
        ("ac_uni_h3", "PushT_AC (uniform, H=3)", PALETTE["ac_uni_h3"], "^"),
    ]

    # (a) Success Rate & Final Coverage vs exec_steps
    ax = axes[0]
    ax.axhline(cem_ref["success_rate_mean"], color=PALETTE["cem"], ls="--", lw=1.6, label=f"CEM SR ({cem_ref['success_rate_mean']:.1f}%)")
    ax.axhline(cem_ref["final_cov_mean"], color=PALETTE["cem"], ls=":", lw=1.6, label=f"CEM Final Cov ({cem_ref['final_cov_mean']:.1f}%)")
    for mkey, lbl, col, mk in method_cfg:
        recs = [data["methods"][mkey][str(e)] for e in exec_vals]
        sr_m = [r["success_rate_mean"] for r in recs]
        sr_sd = [r["success_rate_sd"] for r in recs]
        cf_m = [r["final_cov_mean"] for r in recs]
        ax.errorbar(exec_vals, sr_m, yerr=sr_sd, color=col, marker=mk, lw=2.2, capsize=4, label=f"{lbl} — SR (%)")
        ax.plot(exec_vals, cf_m, color=col, marker="s", ls="-.", lw=1.8, alpha=0.8, label=f"{lbl} — Final Cov (%)")
    ax.set_xticks(exec_vals)
    ax.set_xticklabels([f"exec_steps={e}\n({'Closed' if e == 1 else ('Semi' if e == 2 else 'Open-chunk')})" for e in exec_vals])
    ax.set_ylim(45, 90)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Accuracy Degradation as Action Chunk Opens")
    ax.legend(loc="lower left", fontsize=8.2, ncol=2, frameon=True)

    # (b) Overshoot & Latency vs exec_steps
    ax = axes[1]
    ax_lat = ax.twinx()
    ax_lat.spines["top"].set_visible(False)
    ax.axhline(cem_ref["overshoot_mean"], color=PALETTE["cem"], ls="--", lw=1.6, label=f"CEM Overshoot ({cem_ref['overshoot_mean']:.1f}%)")
    for mkey, lbl, col, mk in method_cfg:
        recs = [data["methods"][mkey][str(e)] for e in exec_vals]
        ov_m = [r["overshoot_mean"] for r in recs]
        lat_m = [r["latency_ms_mean"] for r in recs]
        ax.plot(exec_vals, ov_m, color=col, marker=mk, lw=2.2, label=f"{lbl} — Overshoot (%)")
        ax_lat.plot(exec_vals, lat_m, color=col, marker="D", ls=":", lw=1.8, alpha=0.85, label=f"{lbl} — ms/env-step")
    ax.set_xticks(exec_vals)
    ax.set_xticklabels([f"exec_steps={e}" for e in exec_vals])
    ax.set_ylim(8.0, 23.5)
    ax_lat.set_ylim(1.0, 7.8)
    ax.set_ylabel("Overshoot: Max − Final Coverage (%)")
    ax_lat.set_ylabel("Inference Latency (ms / env-step)")
    ax.set_title("(b) Replanning Frequency vs. Overshoot & Latency")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_lat.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle("Closed-Loop Control Frequency Ablation: Effect of exec_steps ∈ {1, 2, 5} (5 Seeds × 50 Paired Eps)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_fig(fig, out_dir, "fig9_closed_loop_exec_steps_ablation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Group G23 Week 5 publication figures.")
    parser.add_argument("--stats-json", default="results/week5/week5_master_stats.json", help="Path to week5_master_stats.json")
    parser.add_argument("--output-dir", default="results/week5/figures", help="Directory for output PNG & PDF figures")
    parser.add_argument("--exec-steps-json", default=None, help="Optional exec_steps ablation summary JSON for fig9")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_matplotlib()
    stats = json.loads(Path(args.stats_json).read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir)

    plot_fig1_rliable_main(stats, out_dir)
    plot_fig2_pareto_latency(stats, out_dir)
    plot_fig3_trajectories(stats, out_dir)
    plot_fig4_training_curves(stats, out_dir)
    plot_fig5_failure_and_outliers(stats, out_dir)
    if args.exec_steps_json and Path(args.exec_steps_json).is_file():
        plot_fig9_exec_steps(Path(args.exec_steps_json), out_dir)

    written = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    print(f"[OK] Generated {len(written)} figure files in {out_dir}: {written}")


if __name__ == "__main__":
    main()
