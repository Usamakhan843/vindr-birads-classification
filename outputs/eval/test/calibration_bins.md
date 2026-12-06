# Images per probability bin, 4,000 images in `outputs/eval/test`

Written by `scripts/calibration_bins.py` from the calibrated probabilities in `scores.csv`. 10 bins of equal width, the same as for the expected calibration error. A bin holds the probabilities from its lower edge up to, but not including, its upper edge (the last bin includes 1.0).

## Images

| Probability | convnext_tiny_frozen | swinv2_tiny_frozen | convnext_tiny | swinv2_tiny | ensemble |
|---|---|---|---|---|---|
| 0.0-0.1 | 2,795 | 2,809 | 3,134 | 3,293 | 3,173 |
| 0.1-0.2 | 878 | 903 | 447 | 374 | 469 |
| 0.2-0.3 | 214 | 171 | 165 | 108 | 142 |
| 0.3-0.4 | 64 | 67 | 91 | 59 | 56 |
| 0.4-0.5 | 15 | 13 | 38 | 31 | 35 |
| 0.5-0.6 | 10 | 6 | 39 | 27 | 41 |
| 0.6-0.7 | 3 | 12 | 22 | 25 | 18 |
| 0.7-0.8 | 12 | 6 | 15 | 21 | 17 |
| 0.8-0.9 | 5 | 8 | 21 | 19 | 15 |
| 0.9-1.0 | 4 | 5 | 28 | 43 | 34 |
| 0.5 or more | 34 | 37 | 125 | 135 | 125 |
| total | 4,000 | 4,000 | 4,000 | 4,000 | 4,000 |

## Positive images

| Probability | convnext_tiny_frozen | swinv2_tiny_frozen | convnext_tiny | swinv2_tiny | ensemble |
|---|---|---|---|---|---|
| 0.0-0.1 | 156 | 152 | 145 | 156 | 139 |
| 0.1-0.2 | 110 | 116 | 52 | 56 | 63 |
| 0.2-0.3 | 51 | 51 | 41 | 31 | 36 |
| 0.3-0.4 | 28 | 26 | 31 | 21 | 25 |
| 0.4-0.5 | 9 | 8 | 17 | 16 | 22 |
| 0.5-0.6 | 9 | 5 | 22 | 16 | 23 |
| 0.6-0.7 | 2 | 10 | 13 | 15 | 12 |
| 0.7-0.8 | 12 | 5 | 14 | 14 | 15 |
| 0.8-0.9 | 4 | 6 | 21 | 16 | 15 |
| 0.9-1.0 | 3 | 5 | 28 | 43 | 34 |
| 0.5 or more | 30 | 31 | 98 | 104 | 99 |
