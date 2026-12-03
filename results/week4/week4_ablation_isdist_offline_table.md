# Week 4 Ablation 2a — PushT_AC (is_dist offline H=0)

- **Seeds:** 3 | **Total Episodes:** 150 | **Total Solved:** 82/150 | **Available Video Episodes:** N/A | **Unique Episode IDs:** 46 | **Unique `(ep, start)` Pairs:** 149

## (a) Per-Seed Results

| Seed | Episodes | Success Rate | Final Cov (%) | Max Cov (%) | Steps (Solved / Capped) | Latency (ms/step) | Decision (ms) | Env Return | Wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 25/50 | 50.00% | 43.32% | 78.44% | 12.48 / 31.24 | 6.30 | 25.2 | -11780.68 | 135.9 |
| 1 | 35/50 | 70.00% | 72.74% | 80.42% | 16.89 / 26.82 | 7.12 | 28.5 | -7081.15 | 155.4 |
| 2 | 22/50 | 44.00% | 41.37% | 71.48% | 10.77 / 32.74 | 5.86 | 23.4 | -8901.49 | 132.5 |

## (b) Aggregate Summary (`rliable`-style IQM & 95% Bootstrap CI)

| Metric | Mean ± SD (Seeds) | Seed IQM | 95% Seed-Mean CI | Episode IQM | 95% Stratified Ep-IQM CI |
|---|---:|---:|---:|---:|---:|
| Success Rate (%) | 54.67 ± 13.61 | 54.67 | [44.00, 70.00] | 59.21 | [38.16, 89.47] |
| Final Coverage (%) | 52.48 ± 17.58 | 52.48 | [41.37, 72.74] | 54.88 | [38.47, 76.15] |
| Max Coverage (%) | 76.78 ± 4.69 | 76.78 | [71.48, 80.42] | 81.20 | [77.06, 82.56] |
| Steps to Success (Solved) | 13.38 ± 3.15 | 13.38 | [10.77, 16.89] | — | — |
| Steps to Success (Capped) | 30.27 ± 3.08 | 30.27 | [26.82, 32.74] | 31.53 | [24.38, 36.36] |
| Inference Latency (ms/env-step) | 6.42 ± 0.64 | 6.42 | [5.86, 7.12] | — | — |
| Decision Latency (ms/decision) | 25.7 ± 2.6 | 25.7 | [23.4, 28.5] | — | — |
| Env Return | -9254.44 ± 2369.56 | -9254.44 | [-11780.68, -7081.15] | -8376.58 | [-11502.15, -6978.18] |
| Latent Return | -149.59 ± 23.35 | -149.59 | [-165.97, -122.85] | -130.54 | [-148.24, -115.79] |
| Wall Time / Seed (s) | 141.3 ± 12.4 | 141.3 | [132.5, 155.4] | — | — |
