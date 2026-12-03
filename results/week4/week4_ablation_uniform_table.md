# Week 4 Ablation 1 — PushT_AC (uniform_dist + imag H=3)

- **Seeds:** 5 | **Total Episodes:** 250 | **Total Solved:** 187/250 | **Available Video Episodes:** N/A | **Unique Episode IDs:** 48 | **Unique `(ep, start)` Pairs:** 243

## (a) Per-Seed Results

| Seed | Episodes | Success Rate | Final Cov (%) | Max Cov (%) | Steps (Solved / Capped) | Latency (ms/step) | Decision (ms) | Env Return | Wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 42/50 | 84.00% | 77.71% | 84.76% | 14.14 / 19.88 | 6.35 | 25.4 | -7975.25 | 136.0 |
| 1 | 38/50 | 76.00% | 75.17% | 87.93% | 21.47 / 28.32 | 6.51 | 26.0 | -7286.67 | 134.5 |
| 2 | 35/50 | 70.00% | 69.88% | 76.97% | 15.60 / 25.92 | 5.91 | 23.6 | -8438.18 | 127.0 |
| 3 | 39/50 | 78.00% | 74.97% | 85.07% | 17.72 / 24.82 | 6.90 | 27.6 | -7140.67 | 151.2 |
| 4 | 33/50 | 66.00% | 76.76% | 83.97% | 15.79 / 27.42 | 5.79 | 23.2 | -8092.14 | 129.3 |

## (b) Aggregate Summary (`rliable`-style IQM & 95% Bootstrap CI)

| Metric | Mean ± SD (Seeds) | Seed IQM | 95% Seed-Mean CI | Episode IQM | 95% Stratified Ep-IQM CI |
|---|---:|---:|---:|---:|---:|
| Success Rate (%) | 74.80 ± 7.01 | 74.67 | [69.20, 80.00] | 99.21 | [88.10, 100.00] |
| Final Coverage (%) | 74.90 ± 3.03 | 75.63 | [72.31, 76.82] | 79.22 | [77.30, 81.22] |
| Max Coverage (%) | 83.74 ± 4.07 | 84.60 | [80.14, 86.56] | 88.02 | [85.44, 88.96] |
| Steps to Success (Solved) | 16.94 ± 2.83 | 16.37 | [15.05, 19.26] | — | — |
| Steps to Success (Capped) | 25.27 ± 3.30 | 26.05 | [22.56, 27.48] | 21.20 | [16.97, 24.78] |
| Inference Latency (ms/env-step) | 6.29 ± 0.45 | 6.26 | [5.95, 6.63] | — | — |
| Decision Latency (ms/decision) | 25.2 ± 1.8 | 25.0 | [23.8, 26.5] | — | — |
| Env Return | -7786.58 ± 552.41 | -7784.68 | [-8207.17, -7360.16] | -6911.57 | [-7338.09, -6490.55] |
| Latent Return | -117.63 ± 7.50 | -117.19 | [-123.22, -112.04] | -101.27 | [-103.79, -99.02] |
| Wall Time / Seed (s) | 135.6 ± 9.5 | 133.3 | [129.4, 143.5] | — | — |
