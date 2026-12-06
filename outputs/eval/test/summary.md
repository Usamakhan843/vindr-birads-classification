# Evaluation on the test set

4,000 images (384 positive, 9.6 %) from 1,000 patients. Ranges are 95 % intervals from 2,000 bootstrap samples drawn by patient.

Baselines (convnext_tiny_frozen, swinv2_tiny_frozen): the same networks with their ImageNet weights frozen and only a new last layer trained (`scripts/frozen_baseline.py`). They are not part of the ensemble.

## Fixed on validation, before this set was scored

| Model | Calibration a | Calibration b | Primary threshold (sensitivity ≥ 0.90 on validation) | Youden threshold |
|---|---|---|---|---|
| convnext_tiny_frozen | 0.944 | -1.169 | 0.0417 | 0.0937 |
| swinv2_tiny_frozen | 0.890 | -1.226 | 0.0495 | 0.0807 |
| convnext_tiny | 0.598 | -1.278 | 0.0342 | 0.0918 |
| swinv2_tiny | 0.595 | -1.272 | 0.0415 | 0.0790 |
| ensemble | n/a | n/a | 0.0405 | 0.1388 |

## Ranking and calibration

| Model | ROC-AUC | PR-AUC | Brier before → after | ECE before → after |
|---|---|---|---|---|
| convnext_tiny_frozen | 0.727 (0.690–0.763) | 0.323 (0.264–0.393) | 0.0945 → 0.0767 | 0.116 → 0.009 |
| swinv2_tiny_frozen | 0.724 (0.686–0.762) | 0.336 (0.277–0.401) | 0.0946 → 0.0762 | 0.119 → 0.007 |
| convnext_tiny | 0.789 (0.752–0.826) | 0.493 (0.433–0.555) | 0.0800 → 0.0653 | 0.060 → 0.008 |
| swinv2_tiny | 0.804 (0.769–0.840) | 0.504 (0.442–0.566) | 0.0735 → 0.0645 | 0.043 → 0.006 |
| ensemble | 0.809 (0.774–0.844) | 0.521 (0.460–0.583) | 0.0633 | 0.008 |

## At the primary threshold (sensitivity ≥ 0.90 on validation)

| Model | Sensitivity | Specificity | Precision | F1 | NPV | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| convnext_tiny_frozen | 0.906 (0.870–0.941) | 0.280 (0.261–0.299) | 0.118 (0.103–0.133) | 0.209 (0.185–0.233) | 0.966 (0.951–0.979) | 348 | 2,603 | 36 | 1,013 |
| swinv2_tiny_frozen | 0.852 (0.806–0.895) | 0.332 (0.313–0.353) | 0.119 (0.104–0.135) | 0.209 (0.185–0.233) | 0.955 (0.940–0.969) | 327 | 2,416 | 57 | 1,200 |
| convnext_tiny | 0.909 (0.866–0.946) | 0.330 (0.307–0.353) | 0.126 (0.110–0.142) | 0.221 (0.196–0.246) | 0.972 (0.958–0.984) | 349 | 2,421 | 35 | 1,195 |
| swinv2_tiny | 0.893 (0.850–0.934) | 0.348 (0.325–0.371) | 0.127 (0.111–0.144) | 0.222 (0.197–0.248) | 0.968 (0.955–0.981) | 343 | 2,359 | 41 | 1,257 |
| ensemble | 0.911 (0.871–0.947) | 0.345 (0.322–0.368) | 0.129 (0.113–0.145) | 0.226 (0.200–0.251) | 0.973 (0.960–0.985) | 350 | 2,370 | 34 | 1,246 |

## At the Youden threshold

| Model | Sensitivity | Specificity | Precision | F1 | NPV | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| convnext_tiny_frozen | 0.615 | 0.701 | 0.179 | 0.277 | 0.945 | 236 | 1,081 | 148 | 2,535 |
| swinv2_tiny_frozen | 0.698 | 0.620 | 0.163 | 0.265 | 0.951 | 268 | 1,374 | 116 | 2,242 |
| convnext_tiny | 0.641 | 0.806 | 0.259 | 0.369 | 0.955 | 246 | 702 | 138 | 2,914 |
| swinv2_tiny | 0.682 | 0.790 | 0.257 | 0.373 | 0.959 | 262 | 758 | 122 | 2,858 |
| ensemble | 0.562 | 0.910 | 0.399 | 0.467 | 0.951 | 216 | 325 | 168 | 3,291 |

## Differences in ROC-AUC (paired bootstrap by patient)

| Comparison | Difference | 95 % interval | p (bootstrap) |
|---|---|---|---|
| convnext_tiny − swinv2_tiny | -0.016 | -0.038 to +0.005 | 0.146 |
| convnext_tiny − ensemble | -0.020 | -0.032 to -0.009 | < 0.001 |
| swinv2_tiny − ensemble | -0.004 | -0.016 to +0.008 | 0.490 |
| convnext_tiny − convnext_tiny_frozen | +0.062 | +0.028 to +0.096 | < 0.001 |
| swinv2_tiny − swinv2_tiny_frozen | +0.081 | +0.050 to +0.114 | < 0.001 |

## Other units (ROC-AUC; score = highest of the views)

| Model | Image | Breast | Patient |
|---|---|---|---|
| convnext_tiny_frozen | 0.727 | 0.740 | 0.709 |
| swinv2_tiny_frozen | 0.724 | 0.754 | 0.745 |
| convnext_tiny | 0.789 | 0.806 | 0.791 |
| swinv2_tiny | 0.804 | 0.829 | 0.816 |
| ensemble | 0.809 | 0.827 | 0.811 |

## Subgroups (ROC-AUC; sensitivity / specificity at the primary threshold)

| Group | Images | Positive | convnext_tiny_frozen | swinv2_tiny_frozen | convnext_tiny | swinv2_tiny | ensemble |
|---|---|---|---|---|---|---|---|
| All images | 4,000 | 384 | 0.727; 0.91 / 0.28 | 0.724; 0.85 / 0.33 | 0.789; 0.91 / 0.33 | 0.804; 0.89 / 0.35 | 0.809; 0.91 / 0.34 |
| View CC | 2,000 | 192 | 0.726; 0.92 / 0.28 | 0.739; 0.87 / 0.33 | 0.775; 0.93 / 0.27 | 0.790; 0.91 / 0.29 | 0.795; 0.92 / 0.28 |
| View MLO | 2,000 | 192 | 0.726; 0.90 / 0.28 | 0.709; 0.83 / 0.33 | 0.802; 0.89 / 0.39 | 0.819; 0.88 / 0.41 | 0.823; 0.91 / 0.41 |
| Scans 3580 px high | 160 | 54 | 0.871; 1.00 / 0.08 | 0.826; 1.00 / 0.13 | 0.888; 0.98 / 0.07 | 0.899; 0.98 / 0.07 | 0.897; 0.98 / 0.05 |
| Other scans | 3,840 | 330 | 0.698; 0.89 / 0.29 | 0.695; 0.83 / 0.34 | 0.769; 0.90 / 0.34 | 0.786; 0.88 / 0.36 | 0.791; 0.90 / 0.35 |
| Density A | 20 | 0 | n/a; n/a / 0.45 | n/a; n/a / 0.45 | n/a; n/a / 0.45 | n/a; n/a / 0.50 | n/a; n/a / 0.75 |
| Density B | 380 | 36 | 0.753; 0.86 / 0.42 | 0.798; 0.81 / 0.42 | 0.858; 0.86 / 0.58 | 0.932; 0.94 / 0.56 | 0.913; 0.92 / 0.58 |
| Density C | 3,060 | 308 | 0.737; 0.93 / 0.26 | 0.727; 0.88 / 0.30 | 0.798; 0.94 / 0.31 | 0.806; 0.91 / 0.33 | 0.816; 0.94 / 0.33 |
| Density D | 540 | 40 | 0.614; 0.80 / 0.31 | 0.591; 0.65 / 0.42 | 0.626; 0.75 / 0.27 | 0.649; 0.70 / 0.28 | 0.630; 0.70 / 0.26 |
| With scar or skin marker | 152 | 22 | 0.797; 1.00 / 0.26 | 0.849; 1.00 / 0.30 | 0.895; 0.91 / 0.45 | 0.850; 1.00 / 0.32 | 0.887; 0.95 / 0.35 |
| Without scar or skin marker | 3,848 | 362 | 0.721; 0.90 / 0.28 | 0.715; 0.84 / 0.33 | 0.782; 0.91 / 0.33 | 0.801; 0.89 / 0.35 | 0.804; 0.91 / 0.34 |
| Positive views with a marked finding | 3,973 | 357 | 0.736; 0.91 / 0.28 | 0.735; 0.86 / 0.33 | 0.805; 0.91 / 0.33 | 0.820; 0.91 / 0.35 | 0.825; 0.92 / 0.34 |

## Share of images called positive, by BI-RADS category (primary threshold)

| BI-RADS | Images | convnext_tiny_frozen | swinv2_tiny_frozen | convnext_tiny | swinv2_tiny | ensemble |
|---|---|---|---|---|---|---|
| 1 | 2,682 | 69.7 % | 64.4 % | 64.1 % | 62.1 % | 62.3 % |
| 2 | 934 | 78.6 % | 73.8 % | 75.2 % | 74.2 % | 74.9 % |
| 3 | 186 | 85.5 % | 75.3 % | 88.2 % | 84.9 % | 86.0 % |
| 4 | 152 | 94.1 % | 92.8 % | 91.4 % | 91.4 % | 94.7 % |
| 5 | 46 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
