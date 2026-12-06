"""From image-level scores to breast- and patient-level scores.

This is about WHAT we classify. The model always scores single images.
- image level   : one score per image (primary analysis, as the task asks)
- breast level  : combine the CC and MLO scores of the same breast
- patient level : combine the two breasts of the same patient (= one exam in VinDr)

Labels follow the same rule: VinDr gives BI-RADS per breast, so the breast label is
the label of its views, and the patient label is positive if either breast is positive.
"""
from __future__ import annotations

import pandas as pd


def aggregate(scores: pd.DataFrame, level: str, how: str = "max") -> pd.DataFrame:
    """scores needs columns: patient_id, breast_id, label, score.

    level: "breast" or "patient". how: "max" (a finding on either view counts) or "mean".
    """
    key = {"breast": "breast_id", "patient": "patient_id"}[level]
    out = scores.groupby(key).agg(label=("label", "max"), score=("score", how), n_images=("score", "size"))
    return out.reset_index()
