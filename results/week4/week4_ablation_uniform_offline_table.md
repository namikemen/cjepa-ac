# Week 4 Ablation 2b — PushT_AC (uniform_dist offline H=0)

- **Seeds:** 3 | **Total Episodes:** 150 | **Total Solved:** 75/150 | **Available Video Episodes:** N/A | **Unique Episode IDs:** 46 | **Unique `(ep, start)` Pairs:** 149

## (a) Per-Seed Results

| Seed | Episodes | Success Rate | Final Cov (%) | Max Cov (%) | Steps (Solved / Capped) | Latency (ms/step) | Decision (ms) | Env Return | Wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 30/50 | 60.00% | 53.42% | 81.56% | 13.40 / 28.04 | 6.97 | 27.9 | -10574.83 | 149.0 |
| 1 | 21/50 | 42.00% | 53.63% | 78.50% | 13.48 / 34.66 | 6.67 | 26.7 | -9144.42 | 139.2 |
| 2 | 24/50 | 48.00% | 46.31% | 74.27% | 12.21 / 31.86 | 6.80 | 27.2 | -8897.12 | 140.4 |

## (b) Aggregate Summary (`rliable`-style IQM & 95% Bootstrap CI)

| Metric | Mean ± SD (Seeds) | Seed IQM | 95% Seed-Mean CI | Episode IQM | 95% Stratified Ep-IQM CI |
|---|---:|---:|---:|---:|---:|
| Success Rate (%) | 50.00 ± 9.17 | 50.00 | [42.00, 60.00] | 50.00 | [34.21, 69.74] |
| Final Coverage (%) | 51.12 ± 4.17 | 51.12 | [46.31, 53.63] | 53.25 | [47.01, 56.52] |
| Max Coverage (%) | 78.11 ± 3.66 | 78.11 | [74.27, 81.56] | 82.15 | [79.54, 84.80] |
| Steps to Success (Solved) | 13.03 ± 0.71 | 13.03 | [12.21, 13.48] | — | — |
| Steps to Success (Capped) | 31.52 ± 3.32 | 31.52 | [28.04, 34.66] | 33.42 | [26.72, 39.13] |
| Inference Latency (ms/env-step) | 6.81 ± 0.15 | 6.81 | [6.67, 6.97] | — | — |
| Decision Latency (ms/decision) | 27.3 ± 0.6 | 27.3 | [26.7, 27.9] | — | — |
| Env Return | -9538.79 ± 905.72 | -9538.79 | [-10574.83, -8897.12] | -8790.06 | [-9635.19, -8269.99] |
| Latent Return | -165.64 ± 16.71 | -165.64 | [-182.33, -148.91] | -134.43 | [-145.20, -125.83] |
| Wall Time / Seed (s) | 142.9 ± 5.3 | 142.9 | [139.2, 149.0] | — | — |
