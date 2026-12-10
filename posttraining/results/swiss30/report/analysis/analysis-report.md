# Swiss Roll results after 24 cycles

All 934 runs finished. There are 840 trained primary runs, four evaluations of the frozen checkpoint and 90 equal-update runs. The reference target is the tilted endpoint marginal of pretrain cycle 8.

| Method | Right shift (%) | Inner end (%) | Outer end (%) | Grid lines (%) |
|---|---:|---:|---:|---:|
| Pretrained | 64.14 | 1.90 | 0.59 | 35.45 |
| Naive AM | 82.86 ± 1.27 | 8.03 ± 1.36 | 3.32 ± 0.69 | 35.19 ± 0.62 |
| Naive cLV | 83.28 ± 0.24 | 14.93 ± 0.86 | 5.98 ± 0.93 | 35.15 ± 0.43 |
| Naive cTB | 82.89 ± 0.42 | 13.32 ± 1.04 | 4.69 ± 0.93 | 35.24 ± 0.54 |
| DRaFT-K | 67.63 ± 0.16 | 7.57 ± 0.85 | 2.08 ± 0.36 | 35.17 ± 0.39 |
| TSBM | 89.03 ± 1.27 | 8.05 ± 1.72 | 4.93 ± 1.32 | 35.65 ± 0.85 |
| D2E-cLV | 88.90 ± 0.62 | 16.22 ± 1.19 | 7.70 ± 1.04 | 34.69 ± 0.76 |
| D2E-cTB | 88.82 ± 0.72 | 14.28 ± 1.68 | 6.34 ± 1.41 | 35.17 ± 0.88 |
| Weighted target | 90.23 | 26.04 | 13.21 | 60.75 |

TSBM and both D2E methods place about 89% of the mass on the right. D2E-cLV has the smallest mean sliced Wasserstein-1 at both ends of the spiral. All methods underweight the rewarded regions at the ends. All produce close to the pretrained grid-line hit rate.

At 3,600 optimizer updates, the three alternating methods attain mean sliced Wasserstein-1 between 0.04449 and 0.04584. All three adjusted pairwise p-values equal 1. The measurements use a common bank and evaluation noise across training seeds.
