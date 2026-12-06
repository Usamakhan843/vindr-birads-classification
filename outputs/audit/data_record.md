# Data record: counts before and after cleaning

Written by `scripts/make_splits.py` (seed 42). Do not edit by hand; rerun the script.

## Label file

| Rows (one per finding) | Images | Images on more than one row | Repeated rows dropped |
|---|---|---|---|
| 20,486 | 20,000 | 338 | 486 |

## Before and after cleaning

| Set | Images before | Positive | Negative | Positive share | Images after | Positive | Negative | Positive share | Removed |
|---|---|---|---|---|---|---|---|---|---|
| All images | 20,000 | 1,918 | 18,082 | 9.6 % | 19,825 | 1,854 | 17,971 | 9.4 % | 175 |
| Official training set | 16,000 | 1,534 | 14,466 | 9.6 % | 15,825 | 1,470 | 14,355 | 9.3 % | 175 |
| Official test set | 4,000 | 384 | 3,616 | 9.6 % | 4,000 | 384 | 3,616 | 9.6 % | 0 |

## Sets used for training and evaluation (after cleaning)

| Set | Patients | Images | Positive | Negative | Positive share |
|---|---|---|---|---|---|
| train | 3,166 | 12,659 | 1,173 | 11,486 | 9.3 % |
| val | 792 | 3,166 | 297 | 2,869 | 9.4 % |
| test | 1,000 | 4,000 | 384 | 3,616 | 9.6 % |

## Images removed

| Reason | Patients touched | Images | Positive | Negative |
|---|---|---|---|---|
| copy_of_test_exam | 19 | 76 | 28 | 48 |
| second_copy_in_training | 26 | 99 | 36 | 63 |
| total | 45 | 175 | 64 | 111 |

## Copied pictures found before removal (pairs of identical files)

| Where the two copies sit | Pictures | Same BI-RADS on both | Same binary label on both | Opposite binary label |
|---|---|---|---|---|
| test + test | 4 | 0 | 2 | 2 |
| test + training | 76 | 50 | 70 | 6 |
| training + training | 99 | 69 | 93 | 6 |
| total | 179 | 119 | 165 | 14 |

## Patient IDs linked by an identical picture

Two IDs that share a picture are the same exam. Removing a copied picture does not remove the other views of that exam, so the IDs of one group should sit in one set. This split treats them as separate patients (the default, which the trained models used); `--group_linked` would move each such group whole into one set.

| Where the kept IDs of a group sit | Groups |
|---|---|
| one ID kept | 42 |
| same set (train) | 2 |
| train + val | 1 |
| same set (test) | 1 |
| total | 46 |

Groups whose IDs sit in different sets (the same exam is in both sets): 1 (2 IDs; images kept: 4 in train, 2 in val). Their patient IDs are written to `outputs/audit/linked_ids.csv`, which is not shared because it lists IDs.
