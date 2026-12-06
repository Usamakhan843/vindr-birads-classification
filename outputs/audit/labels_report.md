# Label audit

- Images: 20000; patients (= exams): 5000; breasts: 10000
- Images per patient: {4: 5000}
- Views per breast: {2: 10000}
- Breasts whose two views disagree on BI-RADS: 0
- BI-RADS 0 images: 0
- Patients in both official splits: 0
- Positive images with no annotated finding on that view: 162 of 1918 (the finding is visible on the other view of the same breast)

## BI-RADS distribution

| birads | images | share_% |
|---|---|---|
| 1 | 13406 | 67.0 |
| 2 | 4676 | 23.4 |
| 3 | 930 | 4.6 |
| 4 | 762 | 3.8 |
| 5 | 226 | 1.1 |

## Target by official split

| split_official | 0.0 | 1.0 | All |
|---|---|---|---|
| test | 3616 | 384 | 4000 |
| training | 14466 | 1534 | 16000 |
| All | 18082 | 1918 | 20000 |

## Density

| density | images | positives | positive_rate |
|---|---|---|---|
| A | 100 | 12 | 12.0 |
| B | 1908 | 178 | 9.3 |
| C | 15292 | 1580 | 10.3 |
| D | 2700 | 148 | 5.5 |

## Original image size (acquisition proxy)

| size_group | images | positives | positive_rate |
|---|---|---|---|
| 2812x2012 | 3796 | 262 | 6.9 |
| 3518x2800 | 15244 | 1414 | 9.3 |
| 3580xW (variable width) | 960 | 242 | 25.2 |

## View

| view | images | positives | positive_rate |
|---|---|---|---|
| CC | 10001 | 959 | 9.6 |
| MLO | 9999 | 959 | 9.6 |

## Laterality

| laterality | images | positives | positive_rate |
|---|---|---|---|
| L | 10000 | 998 | 10.0 |
| R | 10000 | 920 | 9.2 |

## Artefact flags

| artefact | images | positive_rate_% |
|---|---|---|
| clip | 18 | 11.1 |
| scar | 410 | 18.5 |
| skin_marker | 374 | 11.8 |
| mole | 6 | 0.0 |
| none | 19346 | 9.4 |

## Finding boxes (used only to check the heat maps)

- Boxes with coordinates in the PNG frame: 2254 on 1768 images
- Boxes with no area (bottom edge above the top edge): 12 on 9 images; left out of the heat-map check
- Boxes that look cut at the bottom (height ratio below 0.9): 25 on 23 images; kept in the check
