"""Build the image-level label table from the VinDr-Mammo annotation CSV.

The CSV (Mammo-FM release of the VinDr-Mammo metadata) has one row per finding,
so an image with several findings appears several times. BI-RADS is assessed per
breast and copied to both views (CC and MLO) of that breast.

Target used in this project (as specified in the task):
    negative = BI-RADS 1-2  -> label 0
    positive = BI-RADS 3-5  -> label 1
    BI-RADS 0               -> excluded (label NaN); VinDr-Mammo contains none
"""
from __future__ import annotations

import pandas as pd

ARTEFACT_COLS = {
    "CLIP_V1_bin": "clip",
    "SCAR_V1_bin": "scar",
    "MARK_V1_bin": "skin_marker",
    "MOLE_V1_bin": "mole",
}


def birads_to_label(birads: int) -> float:
    """Map a BI-RADS category to the binary target (NaN = excluded)."""
    if birads in (1, 2):
        return 0.0
    if birads in (3, 4, 5):
        return 1.0
    return float("nan")  # BI-RADS 0 or unknown


def build_image_table(csv_path: str) -> pd.DataFrame:
    """Return one row per image with labels, grouping keys and audit fields."""
    rows = pd.read_csv(csv_path, low_memory=False)

    # A view "has a box" if any of its rows is a real finding.
    rows["has_box"] = ~rows["finding_categories"].astype(str).str.contains("No Finding")
    has_box = rows.groupby("image_id")["has_box"].any()

    img = rows.drop_duplicates("image_id").copy()
    img["birads"] = img["breast_birads"].str.extract(r"(\d)").astype(int)[0]
    img["label"] = img["birads"].map(birads_to_label)
    img["density"] = img["breast_density"].str.replace("DENSITY ", "", regex=False)
    img["breast_id"] = img["patient_id"] + "_" + img["laterality"]
    img["view_has_box"] = img["image_id"].map(has_box)
    img["orig_h"] = img["height"].astype(int)
    img["orig_w"] = img["width"].astype(int)
    # Original matrix size is the only acquisition proxy in the CSV (no vendor tag).
    img["size_group"] = img.apply(
        lambda r: f"{r.orig_h}x{r.orig_w}" if r.orig_h != 3580 else "3580xW (variable width)", axis=1
    )
    for src, dst in ARTEFACT_COLS.items():
        img[dst] = img[src].fillna(0).astype(int) if src in img else 0
    img["any_artefact"] = img[list(ARTEFACT_COLS.values())].max(axis=1)
    img["split_official"] = img["split"]
    # Image path inside the Kaggle release: images_png/<patient_id>/<image_id> (image_id already ends in .png)
    img["rel_path"] = "images_png/" + img["patient_id"] + "/" + img["image_id"]

    keep = [
        "patient_id", "image_id", "rel_path", "laterality", "view", "breast_id",
        "birads", "label", "density", "view_has_box", "orig_h", "orig_w", "size_group",
        *ARTEFACT_COLS.values(), "any_artefact", "split_official",
    ]
    return img[keep].reset_index(drop=True)
