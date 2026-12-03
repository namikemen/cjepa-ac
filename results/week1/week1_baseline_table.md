# Gate W1 Baseline — PushT_CEM (5 seeds x 50 episodes, Kaggle 2xT4)

- **Seeds:** 5 | **Total Episodes:** 250 | **Total Solved:** 189/250 | **Available Video Episodes:** 49 | **Unique Episode IDs:** 48 | **Unique `(ep, start)` Pairs:** 243

## (a) Per-Seed Results

| Seed | Episodes | Success Rate | Final Cov (%) | Max Cov (%) | Steps (Solved / Capped) | Latency (ms/step) | Decision (ms) | Env Return | Wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 37/50 | 74.00% | 65.45% | 81.79% | 21.35 / 28.80 | 966.16 | 96182.2 | -7003.85 | 2616.5 |
| 1 | 40/50 | 80.00% | 72.41% | 83.21% | 22.68 / 28.14 | 986.56 | 98229.9 | -6908.42 | 2669.7 |
| 2 | 39/50 | 78.00% | 68.03% | 82.48% | 22.38 / 28.46 | 954.31 | 95000.3 | -6443.02 | 2586.5 |
| 3 | 36/50 | 72.00% | 62.05% | 81.48% | 22.25 / 30.02 | 978.35 | 97407.2 | -6731.97 | 2652.9 |
| 4 | 37/50 | 74.00% | 67.82% | 77.10% | 22.73 / 29.82 | 877.61 | 87472.0 | -6781.36 | 2378.0 |

## (b) Aggregate Summary (`rliable`-style IQM & 95% Bootstrap CI)

| Metric | Mean ± SD (Seeds) | Seed IQM | 95% Seed-Mean CI | Episode IQM | 95% Stratified Ep-IQM CI |
|---|---:|---:|---:|---:|---:|
| Success Rate (%) | 75.60 ± 3.29 | 75.33 | [73.20, 78.00] | 100.00 | [96.03, 100.00] |
| Final Coverage (%) | 67.15 ± 3.80 | 67.10 | [64.12, 70.14] | 74.46 | [71.66, 76.79] |
| Max Coverage (%) | 81.21 ± 2.39 | 81.92 | [79.05, 82.64] | 84.92 | [83.62, 86.20] |
| Steps to Success (Solved) | 22.28 ± 0.56 | 22.44 | [21.80, 22.64] | — | — |
| Steps to Success (Capped) | 29.05 ± 0.83 | 29.03 | [28.40, 29.70] | 23.90 | [23.27, 25.49] |
| Inference Latency (ms/env-step) | 952.60 ± 43.67 | 966.27 | [913.10, 979.20] | — | — |
| Decision Latency (ms/decision) | 94858.3 ± 4306.8 | 96196.6 | [90964.7, 97491.3] | — | — |
| Env Return | -6773.73 ± 213.47 | -6807.25 | [-6930.39, -6603.77] | -6478.94 | [-6721.94, -6238.57] |
| Wall Time / Seed (s) | 2580.7 ± 117.8 | 2618.7 | [2474.7, 2652.4] | — | — |
