"""Remove exact-copy images: the same exam stored under two patient IDs.

The image audit (scripts/audit_images.py) hashes every file. 358 files have the
same content as another file that belongs to a DIFFERENT patient ID: 179 pictures
stored twice, in 46 pairs of patients. A patient-level split cannot see this,
because the IDs differ, so a copy can sit in training and in test at once.

Rules:
1. The official test set is never changed, so results stay comparable with
   published work on the same test set.
2. A training patient who shares any picture with a test patient is removed
   (otherwise the model is tested on pictures it trained on).
3. A picture stored twice inside the training patients is kept once.

Rule 3 removes the second copy of each shared picture, not the second ID. The other views
of that exam stay under both IDs, and the split treats the two IDs as two patients. If
they land in different sets, the same breast is in both. linked_groups() and
linked_across_sets() find such cases. make_splits.py reports them, and its option
--group_linked moves each such group whole into one set. It is off by default, because the
default split is the one the models were trained on.
"""
from __future__ import annotations

import pandas as pd

REASON_TEST = "copy_of_test_exam"
REASON_TWICE = "second_copy_in_training"


def attach_md5(img: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Add the file hash from the image audit table (outputs/audit/image_stats.csv)."""
    out = img.merge(stats[["image_id", "md5"]], on="image_id", how="left", validate="one_to_one")
    missing = int(out["md5"].isna().sum())
    if missing:
        raise ValueError(f"{missing} images have no md5; run scripts/audit_images.py on the full image folder first")
    return out


def remove_copies(img: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply rules 1-3. Returns (kept, removed); 'removed' has a 'reason' column."""
    is_test = img["split_official"] == "test"
    dev = img[~is_test]
    test_md5 = set(img.loc[is_test, "md5"])

    leak_patients = set(dev.loc[dev["md5"].isin(test_md5), "patient_id"])
    r1 = dev[dev["patient_id"].isin(leak_patients)].assign(reason=REASON_TEST)

    rest = dev[~dev["patient_id"].isin(leak_patients)].sort_values(["patient_id", "image_id"])
    r2 = rest[rest.duplicated("md5", keep="first")].assign(reason=REASON_TWICE)

    removed = pd.concat([r1, r2])
    kept = img[~img["image_id"].isin(removed["image_id"])].copy()
    return kept, removed


def linked_groups(img: pd.DataFrame) -> pd.Series:
    """Patient IDs joined by at least one identical picture, as connected groups.

    Uses the md5 column of the table BEFORE any removal. Returns a Series patient_id -> group
    name (the first ID of the group in sorted order), only for IDs in a group of two or more.
    """
    parent: dict[str, str] = {}

    def root(a: str) -> str:
        while parent.get(a, a) != a:
            a = parent[a]
        return a

    for _, ids in img.groupby("md5")["patient_id"]:
        ids = sorted(set(ids))
        for other in ids[1:]:
            ra, rb = root(ids[0]), root(other)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    members = sorted(set(parent) | set(parent.values()))
    return pd.Series({p: root(p) for p in members}, name="linked_group", dtype=object)


def linked_across_sets(split_img: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Linked groups whose IDs, after cleaning and splitting, sit in more than one set.

    One row per kept ID of such a group: group, patient_id, set, images kept.
    """
    kept = split_img[split_img["patient_id"].isin(groups.index)]
    per_id = kept.groupby("patient_id").agg(set=("set", "first"), images=("image_id", "size")).reset_index()
    per_id["group"] = per_id["patient_id"].map(groups)
    crossing = per_id.groupby("group")["set"].transform("nunique") > 1
    return per_id[crossing][["group", "patient_id", "set", "images"]].sort_values(["group", "set", "patient_id"]).reset_index(drop=True)


def copy_summary(img: pd.DataFrame) -> pd.DataFrame:
    """One row per copied picture (a pair of identical files), before any removal."""
    d = img[img.groupby("md5")["image_id"].transform("size") > 1]
    rows = []
    for md5, g in d.groupby("md5"):
        rows.append({
            "md5": md5,
            "where": " + ".join(sorted(g["split_official"])),
            "patients": g["patient_id"].nunique(),
            "same_birads": g["birads"].nunique() == 1,
            "same_label": g["label"].nunique() == 1,
        })
    return pd.DataFrame(rows)
