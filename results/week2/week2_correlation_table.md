# Week 2 Gate W2 Diagnostics — Push-T Latent Reward & Offline Buffer

- **Device:** `cuda` | **Checkpoint:** `pusht_videosaur_1_epoch_30` | **Val Episodes Evaluated:** 21 (`449` transitions)
- **GPU vs CPU Hungarian (`B=300, 5x reorder + cost`):** CPU=977.53 ms vs GPU=1.689 ms (**578.8x speedup**, max diff cost=`2.38e-07`, reorder=`0.00e+00`)

## (a) Reward Correlation Against Push-T Ground-Truth `coverage_pct`

| Variant | Mode / Weighting | Target | Within-Ep Spearman ρ [95% CI] | Within-Ep Pearson r [95% CI] | Pooled ρ | Pooled r (Pose) | Weight Entropy / Max |
|---|---|---|---:|---:|---:|---:|---:|
| `uniform_dist` | uniform_dist (1/S) | `coverage_pct` | 0.6885 [0.5682, 0.7918] | 0.7430 [0.6628, 0.8074] | 0.6806 | 0.6762 | H=1.386 / max=0.250 |
| `is_dist_last_ap` | is_dist (last, action_proprio, future_to_aux, p=1.0) | `coverage_pct` | 0.6474 [0.5176, 0.7560] | 0.6990 [0.6070, 0.7724] | 0.6020 | 0.6338 | H=1.334 / max=0.387 |
| `is_dist_all_ap` | is_dist (mean_all, action_proprio, future_to_aux, p=1.0) | `coverage_pct` | 0.6622 [0.5353, 0.7672] | 0.7026 [0.6156, 0.7723] | 0.6116 | 0.6425 | H=1.349 / max=0.370 |
| `is_dist_last_action` | is_dist (last, action_only, future_to_aux, p=1.0) | `coverage_pct` | 0.6511 [0.5208, 0.7584] | 0.6909 [0.5984, 0.7643] | 0.5815 | 0.6163 | H=1.319 / max=0.401 |
| `is_dist_all_both` | is_dist (mean_all, action_proprio, both, p=1.0) | `coverage_pct` | 0.6770 [0.5549, 0.7805] | 0.7198 [0.6355, 0.7881] | 0.6399 | 0.6610 | H=1.378 / max=0.302 |
| `is_dist_sharp2` | is_dist (mean_all, action_proprio, future_to_aux, p=2.0) | `coverage_pct` | 0.6297 [0.5018, 0.7355] | 0.6680 [0.5768, 0.7404] | 0.5516 | 0.6074 | H=1.228 / max=0.508 |
| `unaligned_uniform` | uniform_dist (unaligned) | `coverage_pct` | 0.6885 [0.5682, 0.7918] | 0.7430 [0.6628, 0.8074] | 0.6806 | 0.6762 | H=1.386 / max=0.250 |
| `is_dist_potential` | is_dist (mean_all, action_proprio, future_to_aux, p=1.0) | `delta_coverage_pct` | 0.1263 [0.0384, 0.2079] | 0.1470 [0.0762, 0.2145] | 0.1318 | 0.0392 | H=1.349 / max=0.370 |

## (b) Staged Offline Latent Replay Buffer (`mmap=True`, `B=256`)

- **`train`:** 18685 episodes, 2056461 valid transitions | throughput `0.1 batches/s` | HER `done` rate `0.048`
- **`val`:** 21 episodes, 2199 valid transitions | throughput `86.3 batches/s` | HER `done` rate `0.049`
