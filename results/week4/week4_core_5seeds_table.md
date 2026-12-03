# Week 4 Core — PushT_AC (is_dist + imag H=3, 5 seeds x 50 paired eps)

- **Seeds:** 5 | **Total Episodes:** 250 | **Total Solved:** 184/250 | **Available Video Episodes:** N/A | **Unique Episode IDs:** 48 | **Unique `(ep, start)` Pairs:** 243

## (a) Per-Seed Results

| Seed | Episodes | Success Rate | Final Cov (%) | Max Cov (%) | Steps (Solved / Capped) | Latency (ms/step) | Decision (ms) | Env Return | Wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 35/50 | 70.00% | 69.25% | 80.35% | 15.80 / 26.06 | 5.79 | 23.2 | -10261.99 | 122.3 |
| 1 | 37/50 | 74.00% | 81.81% | 89.51% | 15.97 / 24.82 | 6.61 | 26.4 | -7365.10 | 146.3 |
| 2 | 45/50 | 90.00% | 77.59% | 86.38% | 16.40 / 19.76 | 6.17 | 24.7 | -6877.86 | 137.6 |
| 3 | 38/50 | 76.00% | 66.67% | 82.98% | 15.21 / 23.56 | 6.19 | 24.8 | -7813.10 | 134.6 |
| 4 | 29/50 | 58.00% | 64.65% | 76.86% | 16.28 / 30.44 | 6.13 | 24.5 | -14448.76 | 134.9 |

## (b) Aggregate Summary (`rliable`-style IQM & 95% Bootstrap CI)

| Metric | Mean ± SD (Seeds) | Seed IQM | 95% Seed-Mean CI | Episode IQM | 95% Stratified Ep-IQM CI |
|---|---:|---:|---:|---:|---:|
| Success Rate (%) | 73.60 ± 11.52 | 73.33 | [64.40, 82.80] | 96.83 | [78.57, 100.00] |
| Final Coverage (%) | 71.99 ± 7.37 | 71.17 | [66.38, 77.94] | 78.36 | [72.30, 84.09] |
| Max Coverage (%) | 83.22 ± 4.96 | 83.24 | [79.46, 86.98] | 88.27 | [85.17, 90.68] |
| Steps to Success (Solved) | 15.93 ± 0.47 | 16.02 | [15.56, 16.26] | — | — |
| Steps to Success (Capped) | 24.93 ± 3.88 | 24.81 | [22.03, 28.19] | 20.69 | [17.67, 26.90] |
| Inference Latency (ms/env-step) | 6.18 ± 0.29 | 6.16 | [5.95, 6.43] | — | — |
| Decision Latency (ms/decision) | 24.7 ± 1.2 | 24.7 | [23.8, 25.7] | — | — |
| Env Return | -9353.36 ± 3132.19 | -8480.07 | [-12097.22, -7259.80] | -7376.04 | [-8152.92, -6805.26] |
| Latent Return | -132.42 ± 18.75 | -131.72 | [-146.89, -117.94] | -108.94 | [-115.92, -105.08] |
| Wall Time / Seed (s) | 135.1 ± 8.6 | 135.7 | [127.9, 141.7] | — | — |
