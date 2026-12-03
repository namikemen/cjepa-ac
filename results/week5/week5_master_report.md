# Week 5 Quantitative Diagnostics & Statistical Report — Group G23 (Causal-JEPA Push-T)

- **Integrity:** `paired_exact=True`, `all_numbers_finite=True`, bootstrap `n=5000`

## 1. Main Comparison & Ablation Summary (`rliable` IQM + 95% Bootstrap CI)

| Method | Seeds (Eps) | SR Mean ± SD (Seed IQM) | Final Cov % (Ep IQM [95% CI]) | Max Cov % (Ep IQM) | Overshoot % (All / Solved) | Steps (Solved / Capped) | Latency (ms/step) & Speedup | Env Return Mean (Med) | Lat Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PushT_CEM (L2, Open-Loop)** | 5 (250) | 75.60 ± 3.29% (75.33%) | 67.15% (74.46% [71.66, 76.79]) | 81.21% (84.92%) | 14.06% / 7.53% | 22.28 / 29.05 | 952.60 ms (1.0x) | -6773.7 (-6334.5) | N/A |
| **PushT_AC (r_IS-dist, H=3)** | 5 (250) | 73.60 ± 11.52% (73.33%) | 71.99% (78.36% [72.30, 84.50]) | 83.22% (88.27%) | 11.22% / 10.66% | 15.93 / 24.93 | 6.18 ms (154.2x) | -9353.4 (-7346.3) | -132.42 |
| **PushT_AC (uniform, H=3)** | 5 (250) | 74.80 ± 7.01% (74.67%) | 74.90% (79.22% [77.06, 81.24]) | 83.74% (88.02%) | 8.84% / 8.58% | 16.94 / 25.27 | 6.29 ms (151.4x) | -7786.6 (-7105.0) | -117.63 |
| **PushT_AC (r_IS-dist, Offline H=0)** | 3 (150) | 54.67 ± 13.61% (54.67%) | 52.48% (54.88% [38.47, 76.15]) | 76.78% (81.20%) | 24.30% / 15.25% | 13.38 / 30.27 | 6.42 ms (148.3x) | -9254.4 (-7964.7) | -149.59 |
| **PushT_AC (uniform, Offline H=0)** | 3 (150) | 50.00 ± 9.17% (50.00%) | 51.12% (53.25% [47.01, 56.52]) | 78.11% (82.15%) | 26.99% / 15.67% | 13.03 / 31.52 | 6.81 ms (139.8x) | -9538.8 (-8280.2) | -165.64 |

## 2. Paired Hypothesis Tests & `rliable` Probability of Improvement $P(X > Y)$

| Pair (A vs B) | N (Seeds) | McNemar Both / Only A / Only B / Neither (Exact p) | Δ SR % [95% CI] ($P(A>B)$) | Δ Final Cov % [95% CI] ($P(A>B)$) | Δ Overshoot % | Δ Steps (Capped) |
|---|---:|---|---:|---:|---:|---:|
| `ac_is_h3` vs `cem` | 250 (5) | 138/46/51/15 ($p=0.6849$) | -2.00% [-10.00, +6.80] (0.490) | +4.84% [+0.74, +8.51] (0.556) | -2.84% | -4.12 |
| `ac_uni_h3` vs `cem` | 250 (5) | 144/43/45/18 ($p=0.9152$) | -0.80% [-7.20, +6.40] (0.496) | +7.75% [+3.63, +11.86] (0.573) | -5.22% | -3.78 |
| `ac_is_h3` vs `ac_uni_h3` | 250 (5) | 155/29/32/34 ($p=0.7982$) | -1.20% [-9.20, +10.00] (0.494) | -2.90% [-9.89, +4.26] (0.489) | +2.38% | -0.34 |
| `ac_is_h3` vs `ac_is_h0` | 150 (3) | 63/54/19/14 ($p=5.062e-05$) | +23.33% [+4.00, +46.00] (0.617) | +23.74% [+9.07, +36.22] (0.727) | -15.10% | -6.72 |
| `ac_uni_h3` vs `ac_uni_h0` | 150 (3) | 61/54/14/21 ($p=1.11e-06$) | +26.67% [+22.00, +34.00] (0.633) | +23.14% [+21.54, +24.29] (0.712) | -18.03% | -6.81 |
| `ac_is_h0` vs `ac_uni_h0` | 150 (3) | 56/26/19/49 ($p=0.3713$) | +4.67% [-10.00, +28.00] (0.523) | +1.36% [-10.10, +19.11] (0.511) | -2.69% | -1.25 |

## 3. Three-Way Paired Venn (250 Episodes) & Failure Taxonomy

- **3-Way Outcomes (`CEM`, `AC_IS_H3`, `AC_UNI_H3`):** All 3 solve = **118**, CEM+IS only = 20, CEM+UNI only = 26, CEM only = 25, IS+UNI only = 37, IS only = 9, UNI only = 6, None solve = **9**.

| Method | Total Failed | Catastrophic Drift (`envR < -20k`) | Near-Miss / Overshoot (`max>=75%` or `ov>=15%`) | Partial Progress (`max>=50%`) | Stalled (`max<50%`) |
|---|---:|---:|---:|---:|---:|
| `cem` | 61/250 | 0 | 37 | 6 | 18 |
| `ac_is_h3` | 66/250 | 9 | 33 | 13 | 11 |
| `ac_uni_h3` | 63/250 | 3 | 34 | 12 | 14 |
| `ac_is_h0` | 68/150 | 0 | 52 | 6 | 10 |
| `ac_uni_h0` | 75/150 | 4 | 57 | 7 | 7 |

## 4. Start-Step (`t0`) Slices, Offline Overfitting & Online Latent Reward Correlation

| Method | `early (t0 < 35)` SR / Cat | `mid (35..64)` SR / Cat | `late (t0 >= 65)` SR / Cat | Online `rho(lat, cov_fin)` | Min Val MSE @ Step | End Val MSE @ 100k | Overfit Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cem` | 91.4% / 0 | 66.7% / 0 | 65.5% / 0 | N/A | N/A | N/A | N/A |
| `ac_is_h3` | 78.5% / 2 | 72.5% / 5 | 67.3% / 6 | 0.5441 | 0.2791 | 0.2950 | +0.0160 |
| `ac_uni_h3` | 77.4% / 0 | 74.5% / 2 | 70.9% / 2 | 0.5374 | 0.2723 | 0.2860 | +0.0137 |
| `ac_is_h0` | 71.7% / 0 | 40.7% / 0 | 48.4% / 0 | 0.7402 | 0.3973 | 0.6012 | +0.2039 |
| `ac_uni_h0` | 56.7% / 1 | 40.7% / 1 | 54.8% / 2 | 0.8157 | 0.3837 | 0.5169 | +0.1332 |

## 5. Honest Scientific Synthesis & Curated Qualitative Candidates

- **Imagination is the dominant driver (`+23.33%` to `+26.67%` paired SR on `s0..s2`):** C-JEPA short-horizon rollouts (`H=3`) lift TD3+BC from `50.00%–54.67%` SR (`s0..s2`) to `73.60%–74.80%` SR (`s0..s4`, exact McNemar `p=5.06e-05` and `p=1.11e-06`) and suppress offline validation MSE overfitting (`Δ=+0.2039` / `+0.1332` offline vs `+0.0160` / `+0.0137` with imagination).
- **Closed-loop `PushT_AC` vs. Open-loop `PushT_CEM`:** Closed-loop AC matches CEM on SR statistically (`74.80%` / `73.60%` vs `75.60%`, McNemar `p=0.9152` / `0.6849`) while running **151.4x–154.2x faster** (`6.18–6.29 ms` vs `952.60 ms/env-step`), solving ~`5–6` steps earlier, and improving Final Block Coverage (`74.90%` / `71.99%` vs `67.15%`, $P(X>Y)=0.573$ for `uniform_dist` vs CEM) by curbing open-loop post-solution overshoot (`8.84%` / `11.22%` vs `14.06%`).
- **Honest negative finding (`is_dist` vs `uniform_dist`):** Under `H=3`, `uniform_dist` edges out `is_dist` on SR (`74.80 ± 7.01%` vs `73.60 ± 11.52%`) and markedly reduces tail drift (`4` vs `13` episodes with `env_return < -20,000`, with Seed 4 late-`t0` accounting for `6` in `is_dist`). Because `w_s` focuses reward weight on the dynamic pusher slot (`~0.31`) while down-weighting the T-block/background, imagined rollouts under an evolving policy can under-penalize T-block drift relative to uniform goal-slot coverage.

### Curated Qualitative Rollout Candidates

- **`ac_win_cem_overshoot`** (`s0 idx=25, ep=12, t0=50`): Both AC solve cleanly (Final >= 86%) while CEM overshoots (Max 82.6% -> Final 4.7%).
- **`cem_win_ac_fail`** (`s0 idx=17, ep=1, t0=6`): CEM solves cleanly (88.3% Final) while both closed-loop AC models stall (<38% Final).
- **`uniform_win_is_catastrophic`** (`s0 idx=21, ep=26, t0=36`): AC uniform solves (73.6% in 9 steps) while AC r_IS-dist drifts catastrophically (envR=-41,068).
- **`all_solve_speed_advantage`** (`s0 idx=29, ep=44, t0=25`): All 3 solve, with AC solving 3.8-4.6x fewer steps (5-6 vs 23) and ~167x lower latency.
- **`seed4_is_catastrophic`** (`s4 idx=45, ep=32, t0=71`): Seed-4 AC r_IS-dist late-t0 failure (envR=-29,571) vs CEM & AC uniform solving.
