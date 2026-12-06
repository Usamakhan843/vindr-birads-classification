"""Clean the image table, create the patient-level train / val / test split and verify it.

Cleaning (see src/vindr_cls/cleaning.py): exact-copy images are removed from the
official training patients; the official test set is never changed.

Writes:
    data/processed/splits.csv          one row per image with its set
    data/processed/removed_images.csv  every removed image with the reason
    outputs/audit/data_record.md       counts before and after cleaning (no IDs)
    outputs/audit/linked_ids.csv       patient IDs of linked groups that sit in different sets

Linked IDs: two patient IDs that share an identical picture are the same exam (see
cleaning.py). The record lists every such group whose kept IDs ended up in different sets.
--group_linked moves each such group whole into one set (the set holding most of its images);
no other patient changes set. It is off by default, because the trained models used the
split without it.

Usage:
    python scripts/make_splits.py --seed 42
    python scripts/make_splits.py --seed 42 --group_linked   # linked IDs in one set (not the split the models used)
    python scripts/make_splits.py --keep_copies     # no removal of copies (not used for the report)
"""
import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from vindr_cls.cleaning import attach_md5, copy_summary, linked_across_sets, linked_groups, remove_copies  # noqa: E402
from vindr_cls.splits import check_no_leakage, make_splits  # noqa: E402


def counts(df: pd.DataFrame) -> dict:
    pos = int((df["label"] == 1).sum())
    return {"patients": df["patient_id"].nunique(), "images": len(df), "positive": pos, "negative": len(df) - pos}


def md_table(header: list[str], rows: list[list]) -> str:
    def cell(v):
        return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def pct(c: dict) -> str:
    return f"{100 * c['positive'] / c['images']:.1f} %"


def write_record(path, before, after, removed, copies, label_rows, seed, links=None, group_linked=False,
                 linked_out="outputs/audit/linked_ids.csv") -> None:
    out = ["# Data record: counts before and after cleaning", "",
           f"Written by `scripts/make_splits.py` (seed {seed}). Do not edit by hand; rerun the script.", ""]

    if label_rows is not None:
        n_rows, n_images, n_repeated = label_rows
        out += ["## Label file", "",
                md_table(["Rows (one per finding)", "Images", "Images on more than one row", "Repeated rows dropped"],
                         [[n_rows, n_images, n_repeated, n_rows - n_images]]), ""]

    out += ["## Before and after cleaning", ""]
    rows = []
    for name, mask in (("All images", lambda d: d["image_id"].notna()),
                       ("Official training set", lambda d: d["split_official"] == "training"),
                       ("Official test set", lambda d: d["split_official"] == "test")):
        b, a = counts(before[mask(before)]), counts(after[mask(after)])
        rows.append([name, b["images"], b["positive"], b["negative"], pct(b),
                     a["images"], a["positive"], a["negative"], pct(a), b["images"] - a["images"]])
    out += [md_table(["Set", "Images before", "Positive", "Negative", "Positive share",
                      "Images after", "Positive", "Negative", "Positive share", "Removed"], rows), ""]

    out += ["## Sets used for training and evaluation (after cleaning)", ""]
    rows = []
    for name in ("train", "val", "test"):
        c = counts(after[after["set"] == name])
        rows.append([name, c["patients"], c["images"], c["positive"], c["negative"], pct(c)])
    out += [md_table(["Set", "Patients", "Images", "Positive", "Negative", "Positive share"], rows), ""]

    out += ["## Images removed", ""]
    rows = []
    for reason, g in removed.groupby("reason"):
        c = counts(g)
        rows.append([reason, c["patients"], c["images"], c["positive"], c["negative"]])
    c = counts(removed)
    rows.append(["total", c["patients"], c["images"], c["positive"], c["negative"]])
    out += [md_table(["Reason", "Patients touched", "Images", "Positive", "Negative"], rows), ""]

    out += ["## Copied pictures found before removal (pairs of identical files)", ""]
    rows = []
    for where, g in copies.groupby("where"):
        rows.append([where, len(g), int(g["same_birads"].sum()), int(g["same_label"].sum()),
                     int((~g["same_label"]).sum())])
    rows.append(["total", len(copies), int(copies["same_birads"].sum()), int(copies["same_label"].sum()),
                 int((~copies["same_label"]).sum())])
    out += [md_table(["Where the two copies sit", "Pictures", "Same BI-RADS on both", "Same binary label on both",
                      "Opposite binary label"], rows), ""]

    if links is not None:
        out += ["## Patient IDs linked by an identical picture", "",
                "Two IDs that share a picture are the same exam. Removing a copied picture does not remove the other "
                "views of that exam, so the IDs of one group should sit in one set. "
                + ("Here each group was kept in one set (`--group_linked`)." if group_linked else
                   "This split treats them as separate patients (the default, which the trained models used); "
                   "`--group_linked` would move each such group whole into one set."), ""]
        kept_ids = set(after["patient_id"])
        rows = []
        for g, ids in links.groupby(links):
            kept = sorted(p for p in ids.index if p in kept_ids)
            sets = sorted(after.loc[after["patient_id"].isin(kept), "set"].unique())
            where = "no ID kept" if not kept else ("one ID kept" if len(kept) == 1 else " + ".join(sets) if len(sets) > 1 else f"same set ({sets[0]})")
            rows.append(where)
        tally = pd.Series(rows).value_counts()
        out += [md_table(["Where the kept IDs of a group sit", "Groups"], [[k, int(v)] for k, v in tally.items()]
                         + [["total", int(tally.sum())]]), ""]
        cross = linked_across_sets(after, links)
        if len(cross):
            per_set = cross.groupby("set")["images"].sum()
            out += [f"Groups whose IDs sit in different sets (the same exam is in both sets): {cross['group'].nunique()} "
                    f"({len(cross)} IDs; images kept: "
                    + ", ".join(f"{int(n)} in {s}" for s, n in per_set.items())
                    + f"). Their patient IDs are written to `{linked_out}`, which is not shared because it lists IDs.", ""]
        else:
            out += ["No group has IDs in different sets.", ""]
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/processed/image_table.csv")
    ap.add_argument("--stats", default="outputs/audit/image_stats.csv", help="image audit table with the md5 of every file")
    ap.add_argument("--labels", default="data/labels/vindr_detection_v1_folds.csv", help="raw label file, only for the row counts")
    ap.add_argument("--out", default="data/processed/splits.csv")
    ap.add_argument("--removed_out", default="data/processed/removed_images.csv")
    ap.add_argument("--record_out", default="outputs/audit/data_record.md")
    ap.add_argument("--linked_out", default="outputs/audit/linked_ids.csv",
                    help="patient IDs of linked groups that sit in different sets (lists IDs: not shared)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--keep_copies", action="store_true", help="skip the removal of exact-copy images")
    ap.add_argument("--group_linked", action="store_true",
                    help="keep patient IDs that share an identical picture in one set (moves those IDs only; off for the trained models)")
    args = ap.parse_args()

    table = pd.read_csv(args.table)
    table = table[table["label"].notna()].copy()          # excludes BI-RADS 0 if any

    if args.keep_copies:
        img = make_splits(table, args.val_frac, args.seed)
    else:
        before = attach_md5(table, pd.read_csv(args.stats, usecols=["image_id", "md5"]))
        links = linked_groups(before)
        kept, removed = remove_copies(before)
        img = make_splits(kept, args.val_frac, args.seed, linked=links if args.group_linked else None)
        removed[["patient_id", "image_id", "split_official", "birads", "label", "md5", "reason"]].to_csv(args.removed_out, index=False)

        label_rows = None
        if pathlib.Path(args.labels).exists():
            raw = pd.read_csv(args.labels, usecols=["image_id"])
            per_image = raw.groupby("image_id").size()
            label_rows = (len(raw), len(per_image), int((per_image > 1).sum()))
        write_record(args.record_out, before, img, removed, copy_summary(before), label_rows, args.seed,
                     links=links, group_linked=args.group_linked, linked_out=args.linked_out)
        cross = linked_across_sets(img, links)
        cross.assign(group=cross["group"].str[:8])[["group", "patient_id", "set", "images"]].to_csv(args.linked_out, index=False)
        print(f"Removed {len(removed)} exact-copy images from the training patients "
              f"({int((removed['label'] == 1).sum())} positive). Wrote {args.removed_out} and {args.record_out}\n")

    check_no_leakage(img)
    img.to_csv(args.out, index=False)
    if not args.keep_copies:
        cross = linked_across_sets(img, links)
        if len(cross):
            print(f"WARNING: {cross['group'].nunique()} group(s) of patient IDs linked by an identical picture sit in "
                  f"different sets ({len(cross)} IDs, {int(cross['images'].sum())} images); see {args.record_out}. "
                  "Use --group_linked to keep them together.\n")

    summary = img.groupby("set").agg(
        patients=("patient_id", "nunique"), images=("image_id", "size"),
        positives=("label", "sum"), positive_rate=("label", "mean"),
        acq3580_share=("orig_h", lambda s: (s == 3580).mean()),
    )
    summary["positives"] = summary["positives"].astype(int)
    summary[["positive_rate", "acq3580_share"]] = (100 * summary[["positive_rate", "acq3580_share"]]).round(1)
    print(summary.loc[["train", "val", "test"]].to_string())
    print("\ndensity share by set (%):")
    print((100 * pd.crosstab(img["set"], img["density"], normalize="index")).round(1).loc[["train", "val", "test"]].to_string())
    print(f"\nNo patient ID, breast or identical file in more than one set. Wrote {args.out}")


if __name__ == "__main__":
    main()
