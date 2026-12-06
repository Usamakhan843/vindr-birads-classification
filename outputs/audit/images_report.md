# Image audit

- Images in label table checked: 20000
- Missing files: 0
- Unreadable files: 0
- Modes: {'L': 20000}
- Sizes (w x h): {'912x1520': 20000}
- Not 912x1520: 0
- Exact duplicate files: 358
- Near-duplicate groups (same 16x16 hash): 1120, of which span >1 patient (possible leakage): 1120

## Breast side in the image by laterality tag

breast_side   left  right
laterality               
L            10000      0
R                0  10000

Images where the pixel rule and the laterality tag disagree: 0. The pipeline flips by the pixel rule (the brighter side holds the breast); the tag is the independent check.
Images with a grey, not black, background (edge level above 20): 63. A rule with a fixed grey level fails on these.

## Intensity by acquisition group (8-bit)

                            mean    max  zero_frac  tissue_frac  sat_frac
size_group                                                               
2812x2012                105.188  252.0      0.264        0.735       0.0
3518x2800                 99.570  207.0      0.290        0.709       0.0
3580xW (variable width)  150.107  252.0      0.000        0.742       0.0

## Saturated-pixel fraction by artefact flag (median)

any_artefact
0    0.0
1    0.0