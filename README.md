# Actor-Critic Policy Learning with Latent Rewards in Causal-JEPA (`PushT_AC`)

> **Sapienza University of Rome — Reinforcement Learning (2026–2027), Group G23**  
> Built on **Causal-JEPA (C-JEPA)** ([`arXiv:2602.11389`](https://arxiv.org/abs/2602.11389), [`galilai-group/cjepa`](https://github.com/galilai-group/cjepa))

This repository implements **`PushT_AC`**, a closed-loop **Set-Attention Actor-Critic** policy trained entirely in the object-centric latent space of a frozen pre-trained **Causal-JEPA + VideoSAUR** world model on **Push-T** (`swm/PushT-v1`), and benchmarks it against the paper's goal-conditioned Cross-Entropy Method planner (**`PushT_CEM`**).

---

## Key Highlights

- **151x–154x Faster Inference:** `PushT_AC` achieves **`6.18–6.29 ms/env-step`** (`exec_steps=1`) vs. **`952.60 ms/env-step`** for `PushT_CEM` while matching success rate (`73.60%` / `74.80%` vs. `75.60%` across 5 paired seeds x 50 episodes = 250 episodes) and improving final block coverage (`71.99%` / `74.90%` vs. `67.15%`).
- **GPU-Accelerated Hungarian Slot Matching:** Batched `ac/hungarian_gpu.py` matches VideoSAUR object slots on GPU in **`1.69 ms`** vs. `977.53 ms` CPU SciPy (**578.8x speedup**).
- **C-JEPA Short-Horizon Imagination (`H=3`):** Adding 3-step latent imagination rollouts (`ac/imagination.py`) over offline TD3+BC (`H=0`) improves success rate by **`+23.33%` to `+26.67%`** (paired exact McNemar `p <= 5.06e-5`) and prevents policy overfitting.
- **Interaction-Sensitive vs. Uniform Latent Distance Reward:** Evaluates $r_{\text{IS-dist}}(z_t, a_t, z_{t+1}; z_g) = -\sum_{s=1}^S w_s(z_t, a_t)\|z_{t+1,s} - z_{g,s}\|_2^2$ using `attention_probing()` weights $w_s$ against a uniform $w_s = 1/S$ baseline, including temporal $w_s(t)$ and rollout error diagnostics.

---

## Repository Structure

```text
.
├── ac/                 # Core RL: Set-Attention Actor-Critic, TD3+BC, imagination, GPU Hungarian, HER buffer
├── analysis/           # Multi-seed aggregation, paired statistical tests (McNemar, rliable IQM), figure scripts
├── cjepa/              # Submodule: galilai-group/cjepa (frozen world model & CEM baseline)
├── diagnostics/        # Checkpoint audit, latent reward correlation, unified 5-metric eval harness, rollout videos
├── results/            # Archived multi-seed JSONs, summary tables, publication figures (fig1..fig9), & rollout videos
├── scripts/            # Training/eval CLIs, slot staging, Kaggle 2xT4 runners & notebook builders
└── tests/              # Unit tests (CUDA fp16, Hungarian equivalence, anti-leak, evaluation & analysis)
```

---

## Quick Setup

Clone with the `cjepa` submodule:

```bash
git clone --recurse-submodules https://github.com/namikemen/cjepa-ac.git
cd cjepa-ac
```

Install dependencies (see `scripts/kaggle_setup_cjepa.sh` for the exact pinned commits used on Kaggle 2xT4: `stable-pretraining@92b5841`, `stable-worldmodel@221ac82`, `nerv@v0.1.0`, `transformers==4.49.0`).

Run unit tests:

```bash
pytest -q tests/
```

---

## Main Results (Push-T, 5 Paired Seeds x 50 Episodes = 250 Episodes)

| Method | Imagination | Success Rate (%) | Final Coverage (%) | Solved Steps | Latency (`ms/step`) |
|---|---|---|---|---|---|
| `PushT_CEM` (Baseline) | Planning (`H=9`) | `75.60 ± 3.29` | `67.15 ± 3.80` | `22.28 ± 0.56` | `952.60 ± 43.67` |
| `PushT_AC (r_IS-dist)` | `H=3` | `73.60 ± 11.52` | `71.99` | `15.93` | `6.18` |
| `PushT_AC (uniform)` | `H=3` | `74.80 ± 7.01` | `74.90` | `16.94` | `6.29` |
| `PushT_AC (r_IS-dist)` *(3 seeds)* | `H=0` (Offline) | `54.67 ± 13.61` | `52.48` | — | `6.42` |
| `PushT_AC (uniform)` *(3 seeds)* | `H=0` (Offline) | `50.00 ± 9.17` | `51.12` | — | `6.81` |

Detailed JSON outputs, statistical reports, and figures (`fig1`–`fig9`) are archived in `results/week1/` through `results/week5/`.

---

## Reproducing Experiments on Kaggle 2xT4

Self-contained Kaggle notebooks and runners are provided in `scripts/`:
- **Stage VideoSAUR Slots (CPU):** `scripts/kaggle_kernel_stage_slots/cjepa-g23-stage-slots.ipynb`
- **Week 1 (`PushT_CEM` Baseline):** `scripts/kaggle_kernel_week1/cjepa-g23-week-1.ipynb`
- **Week 2 (Latent Reward & GPU Hungarian Diagnostics):** `scripts/kaggle_kernel_week2/cjepa-g23-week-2.ipynb`
- **Week 3 (`PushT_AC` Seed 0):** `scripts/kaggle_kernel_week3/cjepa-g23-week-3.ipynb`
- **Week 4 (5-Seed Core & Ablations):** `scripts/kaggle_kernel_week4_core/` & `scripts/kaggle_kernel_week4_ablations/`
- **Week 5 (Deep Diagnostics & `exec_steps` Ablation):** `scripts/kaggle_kernel_week5/cjepa-g23-week-5-diagnostics.ipynb`
- **Regenerate Figures Locally:**
  ```bash
  python3 analysis/week5_analysis.py
  python3 analysis/plot_week5_figures.py
  ```
