"""Audit the label CSV: counts, class balance, splits, density, acquisition groups, artefacts.

Writes:
    outputs/audit/labels_report.md   tables in Markdown
    outputs/audit/*.png              figures
    data/processed/image_table.csv   one row per image (input to the rest of the pipeline)

Usage:
    python scripts/audit_labels.py --csv data/labels/vindr_detection_v1_folds.csv
"""
import argparse
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from vindr_cls.labels import ARTEFACT_COLS, build_image_table  # noqa: E402


def md(df: pd.DataFrame) -> str:
    """Small Markdown table writer (avoids the optional 'tabulate' dependency)."""
    df = df.reset_index()
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def rate_table(img: pd.DataFrame, col: str) -> pd.DataFrame:
    t = img.groupby(col)["label"].agg(images="count", positives="sum", positive_rate="mean")
    t["positives"] = t["positives"].astype(int)
    t["positive_rate"] = (100 * t["positive_rate"]).round(1)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/labels/vindr_detection_v1_folds.csv")
    ap.add_argument("--out", default="outputs/audit")
    ap.add_argument("--table", default="data/processed/image_table.csv")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.table).parent.mkdir(parents=True, exist_ok=True)

    img = build_image_table(args.csv)
    img.to_csv(args.table, index=False)

    L = []
    L.append("# Label audit\n")
    L.append(f"- Images: {len(img)}; patients (= exams): {img.patient_id.nunique()}; breasts: {img.breast_id.nunique()}")
    L.append(f"- Images per patient: {img.groupby('patient_id').size().value_counts().to_dict()}")
    L.append(f"- Views per breast: {img.groupby('breast_id').size().value_counts().to_dict()}")
    incons = (img.groupby("breast_id").birads.nunique() > 1).sum()
    L.append(f"- Breasts whose two views disagree on BI-RADS: {incons}")
    L.append(f"- BI-RADS 0 images: {(img.birads == 0).sum()}")
    both = (img.groupby("patient_id").split_official.nunique() > 1).sum()
    L.append(f"- Patients in both official splits: {both}")
    pos_no_box = int(((img.label == 1) & ~img.view_has_box).sum())
    L.append(f"- Positive images with no annotated finding on that view: {pos_no_box} of {int(img.label.sum())} "
             "(the finding is visible on the other view of the same breast)\n")

    L.append("## BI-RADS distribution\n")
    b = img.birads.value_counts().sort_index().rename("images").to_frame()
    b["share_%"] = (100 * b.images / len(img)).round(1)
    L.append(md(b) + "\n")
    L.append("## Target by official split\n")
    L.append(md(pd.crosstab(img.split_official, img.label, margins=True)) + "\n")
    for col, title in [("density", "Density"), ("size_group", "Original image size (acquisition proxy)"),
                       ("view", "View"), ("laterality", "Laterality")]:
        L.append(f"## {title}\n")
        L.append(md(rate_table(img, col)) + "\n")
    L.append("## Artefact flags\n")
    rows = []
    for a in ARTEFACT_COLS.values():
        sub = img[img[a] == 1]
        rows.append({"artefact": a, "images": len(sub), "positive_rate_%": round(100 * sub.label.mean(), 1) if len(sub) else None})
    rows.append({"artefact": "none", "images": int((img.any_artefact == 0).sum()),
                 "positive_rate_%": round(100 * img[img.any_artefact == 0].label.mean(), 1)})
    L.append(md(pd.DataFrame(rows).set_index("artefact")) + "\n")

    # Finding boxes: never a model input, used only to check the heat maps afterwards.
    bx = pd.read_csv(args.csv, usecols=["image_id", "height", "ymin", "ymax", "resized_xmin", "resized_ymin",
                                        "resized_xmax", "resized_ymax"]).dropna(subset=["resized_xmin"])
    no_area = (bx.resized_xmax <= bx.resized_xmin) | (bx.resized_ymax <= bx.resized_ymin)
    # Height of the box in the PNG against its height after a plain resize of the full image.
    # The PNGs were cropped to the breast before resizing, so this ratio should be 1 or more.
    ratio = (bx.resized_ymax - bx.resized_ymin) / ((bx.ymax - bx.ymin) * 1520 / bx.height)
    short = ~no_area & (ratio < 0.9)
    L.append("## Finding boxes (used only to check the heat maps)\n")
    L.append(f"- Boxes with coordinates in the PNG frame: {len(bx)} on {bx.image_id.nunique()} images")
    L.append(f"- Boxes with no area (bottom edge above the top edge): {int(no_area.sum())} on "
             f"{bx[no_area].image_id.nunique()} images; left out of the heat-map check")
    L.append(f"- Boxes that look cut at the bottom (height ratio below 0.9): {int(short.sum())} on "
             f"{bx[short].image_id.nunique()} images; kept in the check\n")
    (out / "labels_report.md").write_text("\n".join(L), encoding="utf-8")

    # Figures
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    b.images.plot.bar(ax=ax[0], color="#1F5F99"); ax[0].set_title("BI-RADS (images)"); ax[0].set_xlabel("")
    rate_table(img, "density").positive_rate.plot.bar(ax=ax[1], color="#D9822B"); ax[1].set_title("Positive rate by density (%)"); ax[1].set_xlabel("")
    rate_table(img, "size_group").positive_rate.plot.bar(ax=ax[2], color="#5A6472"); ax[2].set_title("Positive rate by original size (%)"); ax[2].set_xlabel("")
    for a in ax:
        a.tick_params(axis="x", labelrotation=30)
    fig.tight_layout(); fig.savefig(out / "labels_overview.png", dpi=150)
    print("\n".join(L))
    print(f"\nwrote {out/'labels_report.md'}, {out/'labels_overview.png'}, {args.table}")


if __name__ == "__main__":
    main()
