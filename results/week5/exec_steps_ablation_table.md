# Week 5 Closed-Loop Control Frequency Ablation (`exec_steps ∈ {1, 2, 5}`)

- **CEM Baseline (`PushT_CEM`):** SR `75.60 ± 3.29%`, Final Cov `67.15%` (Ep IQM `74.46%`), Overshoot `14.06%`, Latency `952.60 ms/env-step`.

| Method | `exec_steps` | SR Mean ± SD (%) | Final Cov Mean (Ep IQM) | Max Cov Mean | Overshoot Mean | Steps (Solved / Capped) | Latency (ms/step) | Env Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PushT_AC (r_IS-dist, H=3) | 1 | 73.60 ± 11.52% | 71.99% (78.36%) | 83.22% | 11.22% | 15.93 / 24.93 | 6.18 ms | -9353.4 |
| PushT_AC (r_IS-dist, H=3) | 2 | 79.20 ± 10.64% | 69.98% (77.40%) | 83.37% | 13.39% | 16.50 / 23.42 | 3.47 ms | -8182.4 |
| PushT_AC (r_IS-dist, H=3) | 5 | 78.80 ± 4.60% | 63.37% (69.83%) | 81.16% | 17.78% | 16.77 / 23.82 | 1.64 ms | -8200.1 |
| PushT_AC (uniform, H=3) | 1 | 74.80 ± 7.01% | 74.90% (79.22%) | 83.74% | 8.84% | 16.94 / 25.27 | 6.29 ms | -7786.6 |
| PushT_AC (uniform, H=3) | 2 | 80.40 ± 7.40% | 70.53% (76.08%) | 82.97% | 12.44% | 16.41 / 22.99 | 3.45 ms | -7841.2 |
| PushT_AC (uniform, H=3) | 5 | 84.00 ± 5.48% | 64.39% (71.48%) | 80.95% | 16.56% | 16.87 / 22.20 | 1.66 ms | -7908.4 |
