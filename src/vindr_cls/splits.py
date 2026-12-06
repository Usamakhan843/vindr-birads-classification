"""Patient-level splitting: every image of a patient goes to the same set.

This is about WHERE images go (train / val / test), to prevent leakage.
It says nothing about the unit we classify (see aggregate.py for that).

Design:
- test  = the official VinDr-Mammo test split (1,000 patients), never touched until the end;
- train / val = the official training patients, split 80 / 20 BY PATIENT, stratified by
  the patient's label (any positive breast) and acquisition group (3580-px group or not),
  so both sets keep the same class balance and scanner mix.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def patient_table(img: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: label = 1 if any image (breast) is positive."""
    pt = img.groupby("patient_id").agg(
        label=("label", "max"),
        acq3580=("orig_h", lambda s: int((s == 3580).any())),
        split_official=("split_official", "first"),
    )
    pt["stratum"] = pt["label"].astype(int).astype(str) + "_" + pt["acq3580"].astype(str)
    return pt


def make_splits(img: pd.DataFrame, val_frac: float = 0.2, seed: int = 42,
                linked: pd.Series | None = None) -> pd.DataFrame:
    """Return the image table with a 'set' column in {train, val, test}.

    linked (optional): patient_id -> group name, from cleaning.linked_groups. After the usual
    split, every group whose IDs landed in different sets is moved whole into the set that
    holds most of its images (train on a tie). Only those IDs move; all other patients keep
    the set the default split gives them. Without it: the split the trained models used.
    """
    img = img[img["label"].notna()].copy()          # excludes BI-RADS 0 if any
    pt = patient_table(img)
    dev = pt[pt.split_official == "training"]
    tr_ids, va_ids = train_test_split(
        dev.index.to_numpy(dtype=object), test_size=val_frac,
        stratify=dev["stratum"].to_numpy(dtype=object), random_state=seed,
    )
    set_of = pd.Series("test", index=pt.index)
    set_of[tr_ids] = "train"
    set_of[va_ids] = "val"
    img["set"] = img["patient_id"].map(set_of)
    if linked is not None:
        grouped = img[img["patient_id"].isin(linked.index)].assign(group=lambda d: d["patient_id"].map(linked))
        for _, g in grouped.groupby("group"):
            if g["set"].nunique() > 1:
                assert (g["split_official"] == "training").all(), "a linked group spans the official test set; clean the copies first"
                n = g["set"].value_counts()
                target = "train" if n.get("train", 0) == n.max() else n.idxmax()
                img.loc[img["patient_id"].isin(g["patient_id"].unique()), "set"] = target
    return img


def check_no_leakage(img: pd.DataFrame) -> None:
    """Fail loudly if any patient, breast or identical file appears in more than one set."""
    keys = ("patient_id", "breast_id") + (("md5",) if "md5" in img.columns else ())
    for key in keys:
        n_sets = img.groupby(key)["set"].nunique()
        bad = n_sets[n_sets > 1]
        if len(bad):
            raise AssertionError(f"{len(bad)} {key} values appear in more than one set, e.g. {bad.index[:3].tolist()}")
